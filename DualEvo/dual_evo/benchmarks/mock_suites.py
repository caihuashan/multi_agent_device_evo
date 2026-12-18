"""Context-managed deterministic mock benchmark suites for AppWorld, DBBench, and SWE-Gym E2E verification."""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from dual_evo.benchmarks.appworld import AppWorldBridgeServer, AppWorldEvaluator, build_appworld_tasks
from dual_evo.benchmarks.concurrent_eval import TaskEvaluator
from dual_evo.benchmarks.dbbench import DBBenchBridgeServer, DBBenchEvaluator, build_dbbench_tasks
from dual_evo.benchmarks.swe_gym import SWEGymEvaluator, build_swegym_tasks
from dual_evo.lily_client import LilyClient
from dual_evo.types import TaskSpec


def _pick_id_for_bucket(prefix: str, target_bucket: int, suffix: str = "") -> str:
    for idx in range(1, 5000):
        cand = f"{prefix}{idx}{suffix}"
        b = int(hashlib.sha256(cand.encode("utf-8")).hexdigest()[:8], 16) % 3
        if b == target_bucket:
            return cand
    raise RuntimeError(f"Could not find task_id for bucket {target_bucket}")


@dataclass
class MockDomainSuite:
    domain: str
    evaluator: TaskEvaluator
    d_pareto: list[TaskSpec]
    d_stream: list[TaskSpec]
    val_tasks: list[TaskSpec]
    test_tasks: list[TaskSpec]


@contextmanager
def open_mock_domain_suite(
    *,
    domain: str,
    client: LilyClient,
    work_dir: Path,
    executor_model: str,
    pareto_size: int = 2,
    max_concurrency: int = 2,
) -> Iterator[MockDomainSuite]:
    """Spin up an isolated mock bridge + balanced `(d_pareto, d_stream, val, test)` task splits."""
    work_dir.mkdir(parents=True, exist_ok=True)
    seed_dir = work_dir / "workspace_seeds"

    if domain == "appworld":
        bridge = AppWorldBridgeServer(mock=True)
        bridge.start()
        try:
            # Group-disjoint pareto vs stream IDs covering buckets 0 (pagination), 1 (Spotify pagination), 2 (Todoist submit)
            pareto_ids = [
                _pick_id_for_bucket("awp0_", 0),
                _pick_id_for_bucket("awp2_", 2),
            ][: max(1, pareto_size)]
            stream_ids = [
                _pick_id_for_bucket("awsA_", 2, "_clean"),  # passes H_base -> seeds 3-tier skills & sibling contrast
                _pick_id_for_bucket("awsA_", 0),            # same scenario group `awsA` -> sibling_contrast -> fail_to_pass!
                _pick_id_for_bucket("awsB_", 1),            # Spotify pagination -> fail_to_pass!
                _pick_id_for_bucket("awsC_", 2),            # Todoist premature stop -> fail_to_pass!
            ]
            val_ids = [_pick_id_for_bucket("awval_", 0)]
            test_ids = [_pick_id_for_bucket("awtest_", 1)]

            d_pareto = build_appworld_tasks(pareto_ids, split="train", workspace_seed_dir=seed_dir / "pareto")
            d_stream = build_appworld_tasks(stream_ids, split="train", workspace_seed_dir=seed_dir / "stream")
            # Ensure awsA_* share the exact same group_key `awsA` while remaining group-disjoint from d_pareto
            for t in d_stream:
                if t.task_id.startswith("awsA_"):
                    t.group_key = "awsA"
            val_tasks = build_appworld_tasks(val_ids, split="dev", workspace_seed_dir=seed_dir / "val")
            test_tasks = build_appworld_tasks(test_ids, split="test", workspace_seed_dir=seed_dir / "test")

            ev = AppWorldEvaluator(
                client=client,
                bridge=bridge,
                executor_model=executor_model,
                collect_trajectories=True,
                max_concurrency=max_concurrency,
            )
            yield MockDomainSuite(
                domain="appworld",
                evaluator=ev,
                d_pareto=d_pareto,
                d_stream=d_stream,
                val_tasks=val_tasks,
                test_tasks=test_tasks,
            )
        finally:
            bridge.close()
        return

    if domain == "dbbench":
        bridge = DBBenchBridgeServer(mock=True)
        bridge.start()
        try:
            pareto_ids = [
                _pick_id_for_bucket("db_out_new.jsonl:10", 0),
                _pick_id_for_bucket("db_out_new.jsonl:20", 1),
            ][: max(1, pareto_size)]
            stream_ids = [
                _pick_id_for_bucket("db_out_new.jsonl:30", 2),  # clean pass under H_base -> seeds 3-tier skills
                _pick_id_for_bucket("db_out_new.jsonl:31", 0),  # APAC settled filter -> fail_to_pass!
                _pick_id_for_bucket("db_out_new.jsonl:40", 1),  # uncommitted SQL -> fail_to_pass!
                _pick_id_for_bucket("db_out_new.jsonl:50", 2),  # pass_to_pass!
            ]
            val_ids = [_pick_id_for_bucket("db_val.jsonl:1", 0)]
            test_ids = [_pick_id_for_bucket("db_test.jsonl:1", 1)]

            d_pareto = build_dbbench_tasks(pareto_ids, split="train", workspace_seed_dir=seed_dir / "pareto")
            d_stream = build_dbbench_tasks(stream_ids, split="train", workspace_seed_dir=seed_dir / "stream")
            d_stream[0].group_key = "db_grp_shared"
            d_stream[1].group_key = "db_grp_shared"
            val_tasks = build_dbbench_tasks(val_ids, split="dev", workspace_seed_dir=seed_dir / "val")
            test_tasks = build_dbbench_tasks(test_ids, split="test", workspace_seed_dir=seed_dir / "test")

            ev = DBBenchEvaluator(
                client=client,
                bridge=bridge,
                executor_model=executor_model,
                collect_trajectories=True,
                max_concurrency=max_concurrency,
            )
            yield MockDomainSuite(
                domain="dbbench",
                evaluator=ev,
                d_pareto=d_pareto,
                d_stream=d_stream,
                val_tasks=val_tasks,
                test_tasks=test_tasks,
            )
        finally:
            bridge.close()
        return

    # swe_gym
    pareto_ids = [
        _pick_id_for_bucket("orgp__repop-", 0),
        _pick_id_for_bucket("orgp2__repop2-", 1),
    ][: max(1, pareto_size)]
    stream_ids = [
        _pick_id_for_bucket("orgs__repos-", 2),               # retry_policy.py -> clean pass under H_base!
        _pick_id_for_bucket("orgs__repos-", 0),               # series_ops.py -> same repo group -> fail_to_pass!
        _pick_id_for_bucket("orgs2__repos2-", 1),             # config_merge.py -> fail_to_pass!
        _pick_id_for_bucket("orgs3__repos3-", 2, "_unverified"),
    ]
    val_ids = [_pick_id_for_bucket("orgv__repov-", 0)]
    test_ids = [_pick_id_for_bucket("orgt__repot-", 1)]

    d_pareto, reg_p = build_swegym_tasks(pareto_ids, split="train", workspace_seed_dir=seed_dir / "pareto", mock=True)
    d_stream, reg_s = build_swegym_tasks(stream_ids, split="train", workspace_seed_dir=seed_dir / "stream", mock=True)
    val_tasks, reg_v = build_swegym_tasks(val_ids, split="dev", workspace_seed_dir=seed_dir / "val", mock=True)
    test_tasks, reg_t = build_swegym_tasks(test_ids, split="test", workspace_seed_dir=seed_dir / "test", mock=True)

    registry = {**reg_p, **reg_s, **reg_v, **reg_t}
    ev = SWEGymEvaluator(
        client=client,
        instance_registry=registry,
        patches_dir=work_dir / "patches",
        executor_model=executor_model,
        collect_trajectories=True,
        max_concurrency=max_concurrency,
    )
    yield MockDomainSuite(
        domain="swe_gym",
        evaluator=ev,
        d_pareto=d_pareto,
        d_stream=d_stream,
        val_tasks=val_tasks,
        test_tasks=test_tasks,
    )
