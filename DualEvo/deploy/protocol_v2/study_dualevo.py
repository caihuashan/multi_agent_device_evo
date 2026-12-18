"""Two-phase protocol orchestrator (`H_base`, `C0`, `C1`, `C0+C1`, `C0xC1_compose` + `merge`/`routed_pool` + offline KB export) for DualEvo."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dual_evo.benchmarks import (
    SimulatedMultiBenchmarkAgentServer,
    open_mock_domain_suite,
    partition_appworld_splits,
    partition_dbbench_splits,
    partition_swe_gym_splits,
)
from dual_evo.cli import (
    _build_lily_provider_config,
    _default_lily_repo,
    _parse_router_models,
    open_real_domain_suite,
)
from dual_evo.copilot_proxy import FIXED_PROPOSAL_MODEL
from dual_evo.distiller import distill_from_trajectory_dir
from dual_evo.engine import DualEvoConfig, DualEvoEngine
from dual_evo.lily_client import LilyClient, LilyServerProcess
from dual_evo.merge import compose_c0_c1_bundles
from dual_evo.proposer import OpenAICompatibleClusterProposer, RuleBasedClusterProposer
from dual_evo.router_pool import RankWeightedRouter, build_dualevo_router
from dual_evo.types import BundleDraft, ConsolidationMode


def verify_real_splits(benchmark_root: Path) -> dict[str, Any]:
    """Verify group-disjoint $D_{\\text{pareto}} \\sqcup D_{\\text{stream}}$ splits across all 3 real benchmark directories."""
    aw = partition_appworld_splits(benchmark_root / "AppWorld", pareto_size=60)
    swe = partition_swe_gym_splits(benchmark_root / "SWE-Gym", pareto_size=48, group_isolation="auto")
    dbb = partition_dbbench_splits(benchmark_root / "DBBench", pareto_size=96)
    return {
        "appworld": aw.to_metadata_dict(),
        "swe_gym": swe.to_metadata_dict(),
        "dbbench": dbb.to_metadata_dict(),
    }


def _execute_ablation_suite(
    *,
    domain: str,
    client: LilyClient,
    suite: Any,
    seed_draft: BundleDraft,
    proposer: Any,
    output_dir: Path,
    rounds: int,
    concurrency: int,
    consolidation_mode: str = "merge",
    max_pool_size: int = 6,
    runs_per_task: int = 1,
    router: RankWeightedRouter | None = None,
    router_info: dict[str, Any] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    results: dict[str, Any] = {
        "domain": domain,
        "consolidation_mode": consolidation_mode,
        **(extra_meta or {}),
        "pareto_ids": [t.task_id for t in suite.d_pareto],
        "stream_ids": [t.task_id for t in suite.d_stream],
        "variants": {},
    }
    c0_entry = None
    c1_entry = None

    cons_modes: list[ConsolidationMode] = (
        ["merge", "routed_pool"] if consolidation_mode == "both" else [consolidation_mode]  # type: ignore[list-item]
    )

    for cm in cons_modes:
        cm_suffix = "" if len(cons_modes) == 1 else f"_{cm}"
        for mode in ("H_base", "C0", "C1", "C0+C1"):
            if mode == "H_base" and "H_base" in results["variants"]:
                continue
            variant_key = "H_base" if mode == "H_base" else f"{mode}{cm_suffix}"
            eng = DualEvoEngine(
                client=client,
                evaluator=suite.evaluator,
                output_dir=output_dir / variant_key,
                proposer=proposer,
                router=router if cm == "routed_pool" else None,
                router_info=router_info if cm == "routed_pool" else None,
            )
            rep = eng.run(
                config=DualEvoConfig(
                    domain=domain,
                    layer_mode=mode,  # type: ignore[arg-type]
                    consolidation_mode=cm,
                    rounds=0 if mode == "H_base" else rounds,
                    max_pool_size=max_pool_size,
                    runs_per_task=runs_per_task,
                    stream_concurrency=concurrency,
                    pareto_concurrency=concurrency,
                ),
                seed_draft=seed_draft,
                d_pareto=suite.d_pareto,
                d_stream=suite.d_stream,
                val_tasks=suite.val_tasks,
                test_tasks=suite.test_tasks,
            )
            results["variants"][variant_key] = rep.to_dict()
            if cm == "merge":
                if mode == "C0":
                    c0_entry = rep.final_mounted_entry
                elif mode == "C1":
                    c1_entry = rep.final_mounted_entry

    if c0_entry is not None and c1_entry is not None:
        comp_digest, _ = compose_c0_c1_bundles(
            client,
            c0_entry=c0_entry,
            c1_entry=c1_entry,
            label=f"{domain}_c0_x_c1",
        )
        comp_val, _ = suite.evaluator.evaluate_bundle(
            suite.val_tasks,
            bundle_digest=comp_digest,
            label=f"{domain}_c0_x_c1_val",
            layer_mode="C0+C1",
            runs_per_task=runs_per_task,
        )
        comp_test, _ = suite.evaluator.evaluate_bundle(
            suite.test_tasks,
            bundle_digest=comp_digest,
            label=f"{domain}_c0_x_c1_test",
            layer_mode="C0+C1",
            runs_per_task=runs_per_task,
        )
        results["variants"]["C0xC1_compose"] = {
            "bundle_digest": comp_digest,
            "val": comp_val.to_dict(),
            "test": comp_test.to_dict(),
        }
    return results


def run_mock_ablation_matrix(
    *,
    domain: str,
    lily_repo: Path,
    output_dir: Path,
    rounds: int = 2,
    consolidation_mode: str = "merge",
    max_pool_size: int = 6,
    runs_per_task: int = 1,
    use_copilot_proposer: bool = False,
    proposer_base_url: str | None = None,
    proposer_api_key: str | None = None,
    router_models: list[str] | None = None,
    router_base_url: str | None = None,
    router_api_key: str | None = None,
    router_voters: int = 4,
    rule_based_router: bool = True,
) -> dict[str, Any]:
    """Run DualEvo ablation matrix on a mock domain under real `lily serve`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    proposer = (
        OpenAICompatibleClusterProposer(
            base_url=proposer_base_url,
            api_key=proposer_api_key,
            model=FIXED_PROPOSAL_MODEL,
        )
        if use_copilot_proposer
        else RuleBasedClusterProposer()
    )
    router = None
    router_info = None
    if consolidation_mode in {"routed_pool", "both"}:
        router, router_info = build_dualevo_router(
            rule_based_only=rule_based_router and not router_base_url and not router_models,
            router_models=router_models,
            router_base_url=router_base_url,
            router_api_key=router_api_key,
            desired_voters=router_voters,
        )

    with tempfile.TemporaryDirectory(prefix=f"study_dualevo_{domain}_") as tmp:
        tmp_path = Path(tmp)
        with SimulatedMultiBenchmarkAgentServer() as sim_llm:
            with LilyServerProcess(
                lily_repo,
                lily_home=tmp_path / "lily_home",
                config=sim_llm.lily_config(),
            ) as client:
                seed_draft = BundleDraft(model_hint=sim_llm.lily_model_ref)
                with open_mock_domain_suite(
                    domain=domain,
                    client=client,
                    work_dir=tmp_path / f"{domain}_work",
                    executor_model=sim_llm.lily_model_ref,
                    pareto_size=2,
                    max_concurrency=2,
                ) as suite:
                    results = _execute_ablation_suite(
                        domain=domain,
                        client=client,
                        suite=suite,
                        seed_draft=seed_draft,
                        proposer=proposer,
                        output_dir=output_dir,
                        rounds=rounds,
                        concurrency=2,
                        consolidation_mode=consolidation_mode,
                        max_pool_size=max_pool_size,
                        runs_per_task=runs_per_task,
                        router=router,
                        router_info=router_info,
                        extra_meta={
                            "proposer_model": FIXED_PROPOSAL_MODEL if use_copilot_proposer else "rule_based_mock",
                            "executor_model": sim_llm.lily_model_ref,
                        },
                    )

    for sub_name in ("C0+C1", "C0+C1_merge", "C0+C1_routed_pool"):
        c0c1_traj_dir = output_dir / sub_name / "trajectories"
        if c0c1_traj_dir.is_dir():
            results[f"posthoc_c2_c3_distillation_{sub_name}"] = distill_from_trajectory_dir(
                c0c1_traj_dir,
                output_dir / sub_name / "posthoc_kb",
            )

    out_file = output_dir / f"study_{domain}_summary.json"
    out_file.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return results


def run_real_ablation_matrix(
    *,
    domain: str,
    benchmark_root: Path,
    executor_model: str,
    executor_base_url: str | None = None,
    executor_api_key: str | None = None,
    lily_url: str | None = None,
    lily_repo: Path = _default_lily_repo(),
    output_dir: Path,
    rounds: int = 2,
    consolidation_mode: str = "merge",
    max_pool_size: int = 6,
    runs_per_task: int = 1,
    concurrency: int = 4,
    pareto_size: int = 0,
    proposer_base_url: str | None = None,
    proposer_api_key: str | None = None,
    router_models: list[str] | None = None,
    router_base_url: str | None = None,
    router_api_key: str | None = None,
    router_voters: int = 4,
    rule_based_router: bool = False,
    repo_checkouts_root: Path | None = None,
    swegym_backend: str = "local",
) -> dict[str, Any]:
    """Run real DualEvo study with hardcoded `gpt-6.2-sol` proposer on `copilot-api` & runtime `executor_model`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    proposer = OpenAICompatibleClusterProposer(
        base_url=proposer_base_url,
        api_key=proposer_api_key,
        model=FIXED_PROPOSAL_MODEL,
    )
    router = None
    router_info = None
    if consolidation_mode in {"routed_pool", "both"}:
        router, router_info = build_dualevo_router(
            rule_based_only=rule_based_router,
            router_models=router_models,
            router_base_url=router_base_url,
            router_api_key=router_api_key,
            desired_voters=router_voters,
        )

    with ExitStack() as stack:
        tmp_path = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=f"study_dualevo_real_{domain}_")))
        if lily_url:
            client = LilyClient(lily_url)
        else:
            lily_proc = LilyServerProcess(
                lily_repo,
                lily_home=tmp_path / "lily_home",
                config=_build_lily_provider_config(executor_model, executor_base_url, executor_api_key),
            )
            client = lily_proc.start()
            stack.callback(lily_proc.stop)

        suite = stack.enter_context(
            open_real_domain_suite(
                domain=domain,
                data_root=benchmark_root,
                client=client,
                work_dir=tmp_path / f"{domain}_work",
                executor_model=executor_model,
                pareto_size=pareto_size,
                max_concurrency=concurrency,
                repo_checkouts_root=repo_checkouts_root,
                swegym_backend=swegym_backend,
            )
        )
        results = _execute_ablation_suite(
            domain=domain,
            client=client,
            suite=suite,
            seed_draft=BundleDraft(model_hint=executor_model),
            proposer=proposer,
            output_dir=output_dir,
            rounds=rounds,
            concurrency=concurrency,
            consolidation_mode=consolidation_mode,
            max_pool_size=max_pool_size,
            runs_per_task=runs_per_task,
            router=router,
            router_info=router_info,
            extra_meta={
                "proposer_model": FIXED_PROPOSAL_MODEL,
                "proposer_base_url": proposer.base_url,
                "router_info": router_info,
                "executor_model": executor_model,
            },
        )

    for sub_name in ("C0+C1", "C0+C1_merge", "C0+C1_routed_pool"):
        c0c1_traj_dir = output_dir / sub_name / "trajectories"
        if c0c1_traj_dir.is_dir():
            results[f"posthoc_c2_c3_distillation_{sub_name}"] = distill_from_trajectory_dir(
                c0c1_traj_dir,
                output_dir / sub_name / "posthoc_kb",
            )

    out_file = output_dir / f"study_{domain}_summary.json"
    out_file.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DualEvo Protocol v2 Study Runner")
    ap.add_argument("--verify-splits-only", action="store_true")
    ap.add_argument("--benchmark-root", type=Path, default=Path.home() / "Documents" / "harness_benchmark")
    ap.add_argument("--domain", choices=["appworld", "dbbench", "swe_gym"], default=None)
    ap.add_argument("--mock-domain", choices=["appworld", "dbbench", "swe_gym"], default=None)
    ap.add_argument("--mock", action="store_true", help="Run against deterministic mock domain backend")
    ap.add_argument(
        "--consolidation-mode",
        choices=["merge", "routed_pool", "both"],
        default="merge",
        help="Run `merge`, `routed_pool`, or `both` side-by-side in the study runner",
    )
    ap.add_argument("--max-pool-size", type=int, default=6)
    ap.add_argument("--runs-per-task", type=int, default=1)
    ap.add_argument(
        "--executor-model",
        type=str,
        default=None,
        help="Runtime-specified ExecutorModel id passed to Lily sessions (required for real runs)",
    )
    ap.add_argument("--executor-base-url", type=str, default=None)
    ap.add_argument("--executor-api-key", type=str, default=None)
    ap.add_argument("--proposer-base-url", type=str, default=None)
    ap.add_argument("--proposer-api-key", type=str, default=None)
    ap.add_argument("--use-copilot-proposer", action="store_true")
    ap.add_argument("--router-model", type=str, default=None)
    ap.add_argument("--router-base-url", type=str, default=None)
    ap.add_argument("--router-api-key", type=str, default=None)
    ap.add_argument("--router-voters", type=int, default=4)
    ap.add_argument("--rule-based-router", action="store_true")
    ap.add_argument("--lily-url", type=str, default=None)
    ap.add_argument("--lily-repo", type=Path, default=_default_lily_repo())
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--pareto-size", type=int, default=0)
    ap.add_argument("--repo-checkouts-root", type=Path, default=None)
    ap.add_argument("--swegym-backend", choices=["local", "docker"], default="local")
    ap.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "study_run")
    args = ap.parse_args(argv)

    if args.verify_splits_only:
        info = verify_real_splits(args.benchmark_root)
        print(json.dumps(info, indent=2))
        return 0

    is_mock = args.mock or (args.mock_domain is not None and not args.executor_model)
    target_domain = args.domain or args.mock_domain or "appworld"

    if is_mock:
        res = run_mock_ablation_matrix(
            domain=target_domain,
            lily_repo=args.lily_repo,
            output_dir=args.output_dir,
            rounds=args.rounds,
            consolidation_mode=args.consolidation_mode,
            max_pool_size=args.max_pool_size,
            runs_per_task=args.runs_per_task,
            use_copilot_proposer=args.use_copilot_proposer,
            proposer_base_url=args.proposer_base_url,
            proposer_api_key=args.proposer_api_key,
            router_models=_parse_router_models(args.router_model),
            router_base_url=args.router_base_url,
            router_api_key=args.router_api_key,
            router_voters=args.router_voters,
            rule_based_router=args.rule_based_router or not args.router_base_url,
        )
    else:
        if not args.executor_model:
            raise SystemExit(
                "ERROR: `--executor-model` is required at runtime for real DualEvo runs (pass `--mock` for offline mock verification)."
            )
        res = run_real_ablation_matrix(
            domain=target_domain,
            benchmark_root=args.benchmark_root,
            executor_model=args.executor_model,
            executor_base_url=args.executor_base_url,
            executor_api_key=args.executor_api_key,
            lily_url=args.lily_url,
            lily_repo=args.lily_repo,
            output_dir=args.output_dir,
            rounds=args.rounds,
            consolidation_mode=args.consolidation_mode,
            max_pool_size=args.max_pool_size,
            runs_per_task=args.runs_per_task,
            concurrency=args.concurrency,
            pareto_size=args.pareto_size,
            proposer_base_url=args.proposer_base_url,
            proposer_api_key=args.proposer_api_key,
            router_models=_parse_router_models(args.router_model),
            router_base_url=args.router_base_url,
            router_api_key=args.router_api_key,
            router_voters=args.router_voters,
            rule_based_router=args.rule_based_router,
            repo_checkouts_root=args.repo_checkouts_root,
            swegym_backend=args.swegym_backend,
        )

    print(json.dumps({k: v.get("final_test") or v.get("test") for k, v in res["variants"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
