"""Concurrent TaskEvaluator over isolated Lily batch sessions (`max_concurrency` worker pool)."""

from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from dual_evo.lily_client import LilyClient
from dual_evo.types import (
    BundleEvalSummary,
    BundleResolverFn,
    LayerMode,
    RoutingDecision,
    TaskEvalResult,
    TaskSpec,
)

_SCORE_RE = re.compile(r"SCORE\s*=\s*([0-9]*\.?[0-9]+)")
_WORKFLOW_PHASE_TAG_RE = re.compile(r'<workflow\s+phase="([^"]+)">')


def extract_workflow_phase(
    sess_info: dict[str, Any] | None,
    outcome: dict[str, Any] | None,
    traj: dict[str, Any] | None,
) -> str | None:
    """Extract workflow phase across `lily.workflow/v2` (`binding.workflowState.snapshot.phase`, `traj.tools`) & legacy."""
    if isinstance(outcome, dict) and isinstance(outcome.get("finalWorkflowState"), str):
        return outcome["finalWorkflowState"]
    if isinstance(traj, dict):
        tools = traj.get("tools")
        if isinstance(tools, list):
            for t in reversed(tools):
                if isinstance(t, dict) and isinstance(t.get("workflowPhase"), str):
                    return t["workflowPhase"]
        calls = traj.get("calls")
        if isinstance(calls, list):
            for c in reversed(calls):
                if not isinstance(c, dict):
                    continue
                inp = c.get("input") or c.get("context") or {}
                sys_p = inp.get("systemPrompt") if isinstance(inp, dict) else None
                if isinstance(sys_p, str):
                    m = _WORKFLOW_PHASE_TAG_RE.search(sys_p)
                    if m:
                        return m.group(1)
    if isinstance(sess_info, dict):
        ws = sess_info.get("workflowState")
        if isinstance(ws, str):
            return ws
        if isinstance(ws, dict):
            snap = ws.get("snapshot")
            if isinstance(snap, dict) and isinstance(snap.get("phase"), str):
                return snap["phase"]
        binding = sess_info.get("binding")
        if isinstance(binding, dict):
            bws = binding.get("workflowState")
            if isinstance(bws, dict):
                snap = bws.get("snapshot")
                if isinstance(snap, dict) and isinstance(snap.get("phase"), str):
                    return snap["phase"]
    return None


def compute_verify_score(exit_code: int, stdout: str, stderr: str) -> tuple[bool, float]:
    passed = exit_code == 0
    combined = f"{stdout}\n{stderr}"
    m = _SCORE_RE.search(combined)
    if m:
        raw = float(m.group(1))
        return passed, max(0.0, min(1.0, raw))
    return passed, (1.0 if passed else 0.0)


def resolve_task_search_policy(
    task: TaskSpec,
    default_policy: dict[str, Any] | None = None,
    *,
    domain_override: str | None = None,
) -> dict[str, Any] | None:
    """Resolve per-task `SearchPolicy` while enforcing leak-free `excludeTaskIds=[task.task_id]`."""
    raw_policy = task.search_policy if task.search_policy is not None else default_policy
    if raw_policy is None:
        return None
    policy = dict(raw_policy)
    if policy.get("enabled") is False:
        return policy
    policy["enabled"] = True
    excluded = [str(tid) for tid in (policy.get("excludeTaskIds") or []) if tid]
    if task.task_id and task.task_id not in excluded:
        excluded.append(task.task_id)
    policy["excludeTaskIds"] = excluded
    eff_domain = domain_override or task.domain
    if eff_domain and not policy.get("domain"):
        policy["domain"] = eff_domain
    return policy


def build_session_labels(task: TaskSpec, *, domain_override: str | None = None) -> dict[str, str]:
    labels = {
        "domain": domain_override or task.domain,
        "task_id": task.task_id,
        "split": task.split,
    }
    if task.group_key:
        labels["group_key"] = task.group_key
    if isinstance(task.metadata, dict):
        if task.metadata.get("round") is not None:
            labels["round"] = str(task.metadata["round"])
        if task.metadata.get("trial") is not None:
            labels["trial"] = str(task.metadata["trial"])
    return labels


def record_eval_annotations(
    client: LilyClient,
    run_id: str,
    dualevo_payload: dict[str, Any],
) -> None:
    """Persist both `dualevo_eval` and canonical `eval` annotations on the Lily run store."""
    try:
        client.put_run_annotation(run_id, "dualevo_eval", dualevo_payload)
    except Exception:
        pass
    try:
        client.put_run_annotation(
            run_id,
            "eval",
            {
                "passed": bool(dualevo_payload.get("passed", False)),
                "score": float(dualevo_payload.get("score", 0.0)),
                "domain": dualevo_payload.get("domain"),
                "taskId": dualevo_payload.get("taskId"),
                "groupKey": dualevo_payload.get("groupKey"),
            },
        )
    except Exception:
        pass


def load_tasks_jsonl(jsonl_path: Path, *, split: str | None = None) -> list[TaskSpec]:
    base_dir = jsonl_path.parent
    tasks: list[TaskSpec] = []
    for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        item = json.loads(line)
        item_split = item.get("split", "dev")
        if split is not None and item_split != split:
            continue
        ws_raw = Path(item["workspace_dir"])
        ws = ws_raw if ws_raw.is_absolute() else (base_dir / ws_raw).resolve()
        tasks.append(
            TaskSpec(
                task_id=str(item["task_id"]),
                prompt=str(item["prompt"]),
                workspace_dir=ws,
                verify_cmd=str(item["verify_cmd"]),
                split=item_split,
                domain=str(item.get("domain", "coding")),
                group_key=str(item.get("group_key", "")),
                max_turns=int(item.get("max_turns", 16)),
                timeout_ms=int(item.get("timeout_ms", 60_000)),
                backend=item.get("backend", "local"),
                image=item.get("image"),
                hidden_files=dict(item.get("hidden_files") or {}),
                metadata=dict(item.get("metadata") or {}),
            )
        )
    return tasks


class TrialTrajectories(dict):
    """Task representatives for existing consumers plus each captured trial for archival."""

    def __init__(self):
        super().__init__()
        self.trials = {}

    def record(self, task_id, trial, passed, trajectory):
        if trajectory is None:
            return
        self.trials[task_id, trial] = trajectory
        if trial == 0 or passed or task_id not in self:
            self[task_id] = trajectory


class TaskEvaluator:
    """Runs Lily `ExecutorModel` across isolated batch workspaces with deterministic concurrent sweeps."""

    def __init__(
        self,
        client: LilyClient,
        *,
        executor_model: str | None = None,
        collect_trajectories: bool = True,
        max_concurrency: int = 1,
        search_policy: dict[str, Any] | None = None,
    ) -> None:
        self.client = client
        self.executor_model = executor_model
        self.collect_trajectories = collect_trajectories
        self.max_concurrency = max(1, int(max_concurrency))
        self.search_policy = dict(search_policy) if search_policy is not None else None

    def evaluate_bundle(
        self,
        tasks: list[TaskSpec],
        *,
        bundle_digest: str | None,
        label: str,
        layer_mode: LayerMode,
        concurrency: int | None = None,
        bundle_resolver: BundleResolverFn | None = None,
        runs_per_task: int = 1,
        on_task_complete: Callable[[TaskSpec, int, TaskEvalResult, dict[str, Any] | None], None] | None = None,
    ) -> tuple[BundleEvalSummary, dict[str, dict[str, Any]]]:
        workers = max(1, int(concurrency if concurrency is not None else self.max_concurrency))
        k_trials = max(1, int(runs_per_task))
        if not tasks:
            return (
                BundleEvalSummary(
                    bundle_digest=bundle_digest,
                    label=label,
                    layer_mode=layer_mode,
                    results=[],
                    runs_per_task=k_trials,
                ),
                {},
            )

        cached_resolver: BundleResolverFn | None = bundle_resolver
        if bundle_resolver is not None and k_trials > 1:
            route_cache: dict[str, tuple[str | None, RoutingDecision | None]] = {}
            task_locks: dict[str, threading.Lock] = {}
            map_lock = threading.Lock()

            def _cached(task: TaskSpec, hydrated_prompt: str) -> tuple[str | None, RoutingDecision | None]:
                with map_lock:
                    if task.task_id in route_cache:
                        return route_cache[task.task_id]
                    t_lock = task_locks.setdefault(task.task_id, threading.Lock())
                with t_lock:
                    with map_lock:
                        if task.task_id in route_cache:
                            return route_cache[task.task_id]
                    resolved = bundle_resolver(task, hydrated_prompt)
                    with map_lock:
                        route_cache[task.task_id] = resolved
                    return resolved

            cached_resolver = _cached

        expanded_jobs: list[tuple[int, TaskSpec, int]] = []
        job_idx = 0
        for task in tasks:
            for trial_idx in range(k_trials):
                expanded_jobs.append((job_idx, task, trial_idx))
                job_idx += 1

        def _invoke_single(task: TaskSpec, trial_idx: int) -> tuple[TaskEvalResult, dict[str, Any] | None]:
            res, traj = self.evaluate_single_task(
                task,
                bundle_digest=bundle_digest,
                bundle_resolver=cached_resolver,
            )
            res.trial_index = trial_idx
            return res, traj

        if workers == 1 or len(expanded_jobs) == 1:
            results: list[TaskEvalResult] = []
            trajectories = TrialTrajectories()
            for _, task, trial_idx in expanded_jobs:
                res, traj = _invoke_single(task, trial_idx)
                results.append(res)
                trajectories.record(task.task_id, trial_idx, res.passed, traj)
                if on_task_complete is not None:
                    on_task_complete(task, trial_idx, res, traj)
            return (
                BundleEvalSummary(
                    bundle_digest=bundle_digest,
                    label=label,
                    layer_mode=layer_mode,
                    results=results,
                    runs_per_task=k_trials,
                ),
                trajectories,
            )

        ordered_results: list[TaskEvalResult | None] = [None] * len(expanded_jobs)
        trajectories = TrialTrajectories()
        traj_lock = threading.Lock()
        with ThreadPoolExecutor(max_workers=min(workers, len(expanded_jobs))) as pool:
            fut_to_meta = {
                pool.submit(_invoke_single, task, trial_idx): (idx, task, trial_idx)
                for idx, task, trial_idx in expanded_jobs
            }
            for fut in as_completed(fut_to_meta):
                idx, task, trial_idx = fut_to_meta[fut]
                res, traj = fut.result()
                ordered_results[idx] = res
                if traj is not None:
                    with traj_lock:
                        trajectories.record(task.task_id, trial_idx, res.passed, traj)
                if on_task_complete is not None:
                    on_task_complete(task, trial_idx, res, traj)

        final_results = [r for r in ordered_results if r is not None]
        return (
            BundleEvalSummary(
                bundle_digest=bundle_digest,
                label=label,
                layer_mode=layer_mode,
                results=final_results,
                runs_per_task=k_trials,
            ),
            trajectories,
        )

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
        if bundle_resolver is not None:
            eff_bundle_digest, routing_decision = bundle_resolver(task, live_prompt)

        eff_search = resolve_task_search_policy(task, self.search_policy)
        labels = build_session_labels(task)

        sess = self.client.create_session(
            mode="batch",
            backend=task.backend,
            source_workspace=task.workspace_dir,
            image=task.image,
            bundle=eff_bundle_digest,
            model=self.executor_model,
            max_turns=task.max_turns,
            timeout_ms=task.timeout_ms,
            labels=labels,
            search=eff_search,
        )
        session_id = str(sess["sessionId"])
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
        final_wf_state: str | None = extract_workflow_phase(sess, None, None)
        passed = False
        score = 0.0
        v_exit = 1
        v_stdout = ""
        v_stderr = ""

        try:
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
                    timeout_sec=max(30.0, task.timeout_ms / 1000.0 + 30.0),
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

            if task.hidden_files:
                self.client.put_session_files(session_id, task.hidden_files)

            v_res = self.client.exec_in_session(session_id, task.verify_cmd, timeout_ms=task.timeout_ms)
            v_exit = int(v_res.get("exitCode", 1))
            v_stdout = str(v_res.get("stdout", ""))
            v_stderr = str(v_res.get("stderr", ""))
            passed, score = compute_verify_score(v_exit, v_stdout, v_stderr)

            if run_id:
                record_eval_annotations(
                    self.client,
                    run_id,
                    {
                        "domain": task.domain,
                        "taskId": task.task_id,
                        "groupKey": task.group_key,
                        "passed": passed,
                        "score": score,
                        "verifyExitCode": v_exit,
                    },
                )
                if self.collect_trajectories:
                    try:
                        traj = self.client.get_trajectory(run_id, include_raw=True)
                    except Exception:
                        traj = None
            final_wf_state = extract_workflow_phase(sess, outcome, traj)
        finally:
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
                score=score,
                verify_exit_code=v_exit,
                verify_stdout=v_stdout[-2000:],
                verify_stderr=v_stderr[-2000:],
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
                domain=task.domain,
                hydrated_prompt=live_prompt,
                routing_decision=routing_decision,
            ),
            traj,
        )
