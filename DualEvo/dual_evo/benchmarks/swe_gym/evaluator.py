"""SWEGymEvaluator: isolated repository bugfix execution, patch export, and post-run hidden test verification."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from dual_evo.benchmarks.concurrent_eval import (
    TaskEvaluator,
    build_session_labels,
    extract_workflow_phase,
    record_eval_annotations,
    resolve_task_search_policy,
)
from dual_evo.benchmarks.splitters import infer_group_key
from dual_evo.benchmarks.swe_gym.mock_backend import (
    MockSWEGymWorkspace,
    build_mock_swegym_workspace,
)
from dual_evo.lily_client import LilyClient
from dual_evo.types import BundleResolverFn, RoutingDecision, TaskEvalResult, TaskSpec


@dataclass(frozen=True)
class SWEGymInstanceRecord:
    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    test_patch: str
    fail_to_pass: list[str]
    pass_to_pass: list[str]
    image_name: str = ""


def _parse_str_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str) and raw.strip():
        try:
            loaded = json.loads(raw)
            if isinstance(loaded, list):
                return [str(x) for x in loaded]
        except Exception:
            pass
        return [x.strip() for x in raw.splitlines() if x.strip()]
    return []


def load_swegym_records(
    swegym_root: Path,
    wanted_ids: set[str] | None = None,
) -> dict[str, SWEGymInstanceRecord]:
    """Load SWE-Gym task records from `data/swe-gym.parquet` or `data/swe-gym.jsonl`."""
    jsonl_path = swegym_root / "data" / "swe-gym.jsonl"
    parquet_path = swegym_root / "data" / "swe-gym.parquet"
    records: dict[str, SWEGymInstanceRecord] = {}

    if jsonl_path.is_file():
        with jsonl_path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                row = json.loads(line)
                iid = str(row["instance_id"])
                if wanted_ids is not None and iid not in wanted_ids:
                    continue
                records[iid] = SWEGymInstanceRecord(
                    instance_id=iid,
                    repo=str(row.get("repo", "")),
                    base_commit=str(row.get("base_commit", "")),
                    problem_statement=str(row.get("problem_statement", "")),
                    test_patch=str(row.get("test_patch", "")),
                    fail_to_pass=_parse_str_list(row.get("FAIL_TO_PASS")),
                    pass_to_pass=_parse_str_list(row.get("PASS_TO_PASS")),
                    image_name=str(row.get("image_name", "")),
                )
        return records

    if parquet_path.is_file():
        try:
            import pyarrow.parquet as pq  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                f"Found {parquet_path} but `pyarrow` is not installed. Install `pip install 'dual-evo[swegym]'` "
                "or convert `swe-gym.parquet` to `data/swe-gym.jsonl`."
            ) from exc

        table = pq.read_table(parquet_path)
        for row in table.to_pylist():
            iid = str(row["instance_id"])
            if wanted_ids is not None and iid not in wanted_ids:
                continue
            records[iid] = SWEGymInstanceRecord(
                instance_id=iid,
                repo=str(row.get("repo", "")),
                base_commit=str(row.get("base_commit", "")),
                problem_statement=str(row.get("problem_statement", "")),
                test_patch=str(row.get("test_patch", "")),
                fail_to_pass=_parse_str_list(row.get("FAIL_TO_PASS")),
                pass_to_pass=_parse_str_list(row.get("PASS_TO_PASS")),
                image_name=str(row.get("image_name", "")),
            )
        return records

    raise FileNotFoundError(
        f"Neither {parquet_path} nor {jsonl_path} exists. Download `SWE-Gym/SWE-Gym` to `{swegym_root / 'data'}` "
        "or pass `--mock` for local testing."
    )


def format_swegym_prompt(instance_id: str, repo: str, problem_statement: str) -> str:
    return (
        f"SWE-Gym Repository Issue (`{instance_id}`, repo=`{repo}`)\n\n"
        f"Problem Statement:\n{problem_statement}\n\n"
        "Instructions:\n"
        "1. Inspect the repository layout, locate the relevant module(s) and existing unit tests.\n"
        "2. Reproduce the bug with a focused test or command before editing production code.\n"
        "3. Implement a minimal, clean fix directly in the repository working tree (do NOT create git commits; "
        "leave your changes tracked in `git diff`).\n"
        "4. Run the test suite via `bash` and confirm `git diff` contains only clean, intended changes.\n"
    )


def build_swegym_tasks(
    task_ids: list[str],
    *,
    split: Literal["train", "dev", "test"],
    workspace_seed_dir: Path,
    mock: bool = False,
    swegym_root: Path | None = None,
    repo_checkouts_root: Path | None = None,
    backend: Literal["local", "docker"] = "local",
    max_turns: int = 24,
    timeout_ms: int = 180_000,
) -> tuple[list[TaskSpec], dict[str, MockSWEGymWorkspace | SWEGymInstanceRecord]]:
    """Build `TaskSpec` items for SWE-Gym (either deterministic mock git repos or real SWE-Gym instances)."""
    workspace_seed_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[TaskSpec] = []
    registry: dict[str, MockSWEGymWorkspace | SWEGymInstanceRecord] = {}

    if mock:
        mock_root = workspace_seed_dir / "swegym_mock_repos"
        mock_root.mkdir(parents=True, exist_ok=True)
        for tid in task_ids:
            mws = build_mock_swegym_workspace(tid, mock_root)
            registry[tid] = mws
            tasks.append(
                TaskSpec(
                    task_id=tid,
                    prompt=format_swegym_prompt(tid, mws.repo, mws.problem_statement),
                    workspace_dir=mws.workspace_dir,
                    verify_cmd=mws.verify_cmd,
                    split=split,
                    domain="swe_gym",
                    group_key=infer_group_key("swe_gym", tid),
                    max_turns=max_turns,
                    timeout_ms=timeout_ms,
                    backend="local",
                )
            )
        return tasks, registry

    if swegym_root is None:
        raise ValueError("`swegym_root` is required when `mock=False`.")
    real_records = load_swegym_records(swegym_root, wanted_ids=set(task_ids))
    for tid in task_ids:
        rec = real_records[tid]
        registry[tid] = rec
        # Support either pre-checked-out worktrees under `repo_checkouts_root/<instance_id>` or docker images
        ws_dir = (
            (repo_checkouts_root / tid)
            if repo_checkouts_root is not None
            else (workspace_seed_dir / "empty_swegym_seed")
        )
        ws_dir.mkdir(parents=True, exist_ok=True)
        default_img = rec.image_name or f"xingyaoww/sweb.eval.x86_64.{tid.lower().replace('__', '_s_')}"
        pytest_targets = " ".join(rec.fail_to_pass + rec.pass_to_pass)
        verify_cmd = f"pytest -q {pytest_targets}" if pytest_targets else "pytest -q"
        tasks.append(
            TaskSpec(
                task_id=tid,
                prompt=format_swegym_prompt(tid, rec.repo, rec.problem_statement),
                workspace_dir=ws_dir,
                verify_cmd=verify_cmd,
                split=split,
                domain="swe_gym",
                group_key=infer_group_key("swe_gym", tid),
                max_turns=max_turns,
                timeout_ms=timeout_ms,
                backend=backend,
                image=default_img if backend == "docker" else None,
            )
        )
    return tasks, registry


class SWEGymEvaluator(TaskEvaluator):
    """Evaluates SWE-Gym runs by exporting `<instance_id>.patch` and running held-out `FAIL_TO_PASS` + `PASS_TO_PASS`."""

    def __init__(
        self,
        client: LilyClient,
        instance_registry: dict[str, MockSWEGymWorkspace | SWEGymInstanceRecord],
        *,
        patches_dir: Path | None = None,
        executor_model: str | None = None,
        collect_trajectories: bool = True,
        max_concurrency: int = 1,
        search_policy: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            client,
            executor_model=executor_model,
            collect_trajectories=collect_trajectories,
            max_concurrency=max_concurrency,
            search_policy=search_policy,
        )
        self.instance_registry = instance_registry
        self.patches_dir = patches_dir
        if self.patches_dir is not None:
            self.patches_dir.mkdir(parents=True, exist_ok=True)

    def evaluate_single_task(
        self,
        task: TaskSpec,
        *,
        bundle_digest: str | None,
        bundle_resolver: BundleResolverFn | None = None,
    ) -> tuple[TaskEvalResult, dict[str, Any] | None]:
        t0 = time.monotonic()
        live_prompt = task.prompt
        eff_bundle_digest = bundle_digest
        routing_decision: RoutingDecision | None = None
        sess_info: dict[str, Any] | None = None
        session_id = ""
        run_id: str | None = None
        traj: dict[str, Any] | None = None
        err_msg: str | None = None

        input_tokens = 0
        output_tokens = 0
        total_tokens = 0
        turns = 0
        tool_calls = 0
        wf_rejections = 0
        outcome: dict[str, Any] = {}
        final_wf_state: str | None = None

        passed = False
        exit_code = -1
        verify_stdout = ""
        verify_stderr = ""
        patch_text = ""

        try:
            if bundle_resolver is not None:
                eff_bundle_digest, routing_decision = bundle_resolver(task, live_prompt)

            eff_search = resolve_task_search_policy(task, self.search_policy, domain_override="swe_gym")
            labels = build_session_labels(task, domain_override="swe_gym")

            sess_info = self.client.create_session(
                mode="batch",
                backend=task.backend,
                source_workspace=task.workspace_dir,
                image=task.image,
                bundle=eff_bundle_digest,
                model=self.executor_model,
                max_turns=task.max_turns,
                timeout_ms=task.timeout_ms,
                search=eff_search,
                labels=labels,
            )
            session_id = str(sess_info["sessionId"])
            final_wf_state = extract_workflow_phase(sess_info, None, None)

            try:
                run_id = self.client.prompt_session(
                    session_id,
                    task.prompt,
                    max_turns=task.max_turns,
                    timeout_ms=task.timeout_ms,
                    labels=labels,
                    search=eff_search,
                )
                run_info = self.client.wait_for_run(
                    run_id,
                    timeout_sec=max(45.0, task.timeout_ms / 1000.0 + 30.0),
                )
                outcome = run_info.get("outcome") or {}
                usage = outcome.get("usage") or {}
                input_tokens = int(usage.get("input", 0))
                output_tokens = int(usage.get("output", 0))
                total_tokens = int(usage.get("totalTokens", input_tokens + output_tokens))
                turns = int(outcome.get("turns", 0))
                tool_calls = int(outcome.get("toolCalls", 0))
                wf_rejections = int(outcome.get("workflowRejections", 0))
                if outcome.get("status") not in (None, "ok", "completed"):
                    err_msg = str(outcome.get("error") or outcome.get("reason") or outcome.get("status"))
            except Exception as exc:
                err_msg = str(exc)

            # 1. Capture git patch BEFORE injecting any held-out verification tests
            diff_exec = self.client.exec_in_session(session_id, "git diff HEAD", timeout_ms=30_000)
            patch_text = str(diff_exec.get("stdout", ""))
            if self.patches_dir is not None:
                short_b = eff_bundle_digest[:12] if eff_bundle_digest else "seed"
                out_sub = self.patches_dir / short_b
                out_sub.mkdir(parents=True, exist_ok=True)
                (out_sub / f"{task.task_id}.patch").write_text(patch_text, encoding="utf-8")

            # 2. Post-run capability-isolated injection of held-out `FAIL_TO_PASS` + `PASS_TO_PASS` tests
            meta = self.instance_registry.get(task.task_id)
            if isinstance(meta, MockSWEGymWorkspace):
                self.client.write_session_file(
                    session_id,
                    meta.hidden_test_relpath,
                    meta.hidden_test_source,
                )
            elif isinstance(meta, SWEGymInstanceRecord) and meta.test_patch.strip():
                self.client.write_session_file(session_id, "_swegym_eval_test.patch", meta.test_patch)
                self.client.exec_in_session(
                    session_id,
                    "git apply _swegym_eval_test.patch && rm -f _swegym_eval_test.patch",
                    timeout_ms=30_000,
                )

            v_res = self.client.exec_in_session(session_id, task.verify_cmd, timeout_ms=90_000)
            exit_code = int(v_res.get("exitCode", -1))
            verify_stdout = str(v_res.get("stdout", ""))
            verify_stderr = str(v_res.get("stderr", ""))
            passed = exit_code == 0

            if run_id:
                record_eval_annotations(
                    self.client,
                    run_id,
                    {
                        "domain": "swe_gym",
                        "taskId": task.task_id,
                        "groupKey": task.group_key,
                        "passed": passed,
                        "score": 1.0 if passed else 0.0,
                        "verifyExitCode": exit_code,
                        "patchBytes": len(patch_text.encode("utf-8")),
                    },
                )
                if self.collect_trajectories:
                    try:
                        traj = self.client.get_trajectory(run_id, include_raw=True)
                    except Exception:
                        traj = None
            final_wf_state = extract_workflow_phase(sess_info, outcome, traj)
        finally:
            if session_id:
                try:
                    self.client.delete_session(session_id)
                except Exception:
                    pass

        elapsed_ms = int((time.monotonic() - t0) * 1000)
        return (
            TaskEvalResult(
                task_id=task.task_id,
                run_id=run_id,
                session_id=session_id,
                bundle_digest=eff_bundle_digest,
                passed=passed,
                score=1.0 if passed else 0.0,
                verify_exit_code=exit_code,
                verify_stdout=verify_stdout,
                verify_stderr=verify_stderr,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                turns=turns,
                tool_calls=tool_calls,
                workflow_rejections=wf_rejections,
                final_workflow_state=final_wf_state,
                elapsed_ms=elapsed_ms,
                error=err_msg,
                group_key=task.group_key,
                domain="swe_gym",
                hydrated_prompt=live_prompt,
                routing_decision=routing_decision,
            ),
            traj,
        )
