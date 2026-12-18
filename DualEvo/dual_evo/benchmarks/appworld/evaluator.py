"""AppWorldEvaluator: runs Lily batch sessions wired to `AppWorldBridgeServer` or `AppWorldBridgePool`."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from dual_evo.benchmarks.appworld.bridge import (
    AppWorldBridgePool,
    AppWorldBridgeServer,
    OpenedAppWorldSession,
    render_aw_client_script,
)
from dual_evo.benchmarks.concurrent_eval import (
    TaskEvaluator,
    build_session_labels,
    extract_workflow_phase,
    record_eval_annotations,
    resolve_task_search_policy,
)
from dual_evo.lily_client import LilyClient
from dual_evo.types import BundleResolverFn, RoutingDecision, TaskEvalResult, TaskSpec


def format_appworld_task_prompt(opened: OpenedAppWorldSession) -> str:
    header_lines = [f"AppWorld Task (`{opened.task_id}`)"]
    if opened.datetime_str:
        header_lines.append(f"Current World Date/Time: {opened.datetime_str}")
    if opened.supervisor:
        fn = opened.supervisor.get("first_name", "")
        ln = opened.supervisor.get("last_name", "")
        full_name = f"{fn} {ln}".strip()
        sup_parts = []
        if full_name:
            sup_parts.append(f"name={full_name!r}")
        if opened.supervisor.get("email"):
            sup_parts.append(f"email={opened.supervisor['email']!r}")
        if opened.supervisor.get("phone_number"):
            sup_parts.append(f"phone={opened.supervisor['phone_number']!r}")
        if sup_parts:
            header_lines.append(f"Supervisor: {', '.join(sup_parts)}")
    header_block = "\n".join(header_lines)
    return (
        f"{header_block}\n\n"
        f"Supervisor Instruction:\n{opened.instruction}\n\n"
        "Environment Interface:\n"
        "- Execute Python inside the stateful AppWorld REPL via bash using `aw.py` in your current directory:\n"
        "  `python3 aw.py \"print(apis.api_docs.show_app_descriptions())\"`\n"
        "  or multi-line Python via stdin:\n"
        "  `python3 aw.py - <<'PY'\n"
        "  ...\n"
        "  PY`\n"
        "- The REPL exposes the stateful `apis` namespace (`apis.api_docs`, `apis.supervisor`, and app APIs).\n"
        f"- Step budget: at most {opened.max_interactions} `aw.py` REPL executions.\n"
        "- When finished, submit inside the REPL via `apis.supervisor.complete_task(...)`.\n"
    )


def build_appworld_tasks(
    task_ids: list[str],
    *,
    split: Literal["train", "dev", "test"],
    workspace_seed_dir: Path,
    max_turns: int = 22,
    timeout_ms: int = 120_000,
) -> list[TaskSpec]:
    workspace_seed_dir.mkdir(parents=True, exist_ok=True)
    readme = workspace_seed_dir / "APPWORLD_WORKSPACE.txt"
    if not readme.exists():
        readme.write_text(
            "This workspace contains `aw.py`, a stateful Python REPL client connected to the active AppWorld task.\n",
            encoding="utf-8",
        )
    return [
        TaskSpec(
            task_id=tid,
            prompt=f"[AppWorld task {tid} — hydrated dynamically at session open]",
            workspace_dir=workspace_seed_dir,
            verify_cmd="true",
            split=split,
            domain="appworld",
            group_key=tid.split("_", 1)[0],
            max_turns=max_turns,
            timeout_ms=timeout_ms,
            backend="local",
        )
        for tid in task_ids
    ]


class AppWorldEvaluator(TaskEvaluator):
    """Concurrent TaskEvaluator pairing each Lily batch workspace with an isolated AppWorld session."""

    def __init__(
        self,
        client: LilyClient,
        bridge: AppWorldBridgeServer | AppWorldBridgePool,
        *,
        executor_model: str | None = None,
        collect_trajectories: bool = True,
        max_concurrency: int = 1,
        experiment_prefix: str = "dualevo",
        search_policy: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            client,
            executor_model=executor_model,
            collect_trajectories=collect_trajectories,
            max_concurrency=max_concurrency,
            search_policy=search_policy,
        )
        self.bridge = bridge
        self.experiment_prefix = experiment_prefix

    def evaluate_single_task(
        self,
        task: TaskSpec,
        *,
        bundle_digest: str | None,
        bundle_resolver: BundleResolverFn | None = None,
    ) -> tuple[TaskEvalResult, dict[str, Any] | None]:
        t0 = time.monotonic()
        short_bundle = bundle_digest[:12] if bundle_digest else "hbase"
        exp_name = f"{self.experiment_prefix}_{short_bundle}_{uuid4().hex}"

        opened = self.bridge.open_world(task_id=task.task_id, experiment_name=exp_name)
        live_prompt = format_appworld_task_prompt(opened)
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
        score = 0.0
        eval_payload: dict[str, Any] = {}

        try:
            if bundle_resolver is not None:
                eff_bundle_digest, routing_decision = bundle_resolver(task, live_prompt)

            eff_search = resolve_task_search_policy(task, self.search_policy, domain_override="appworld")
            labels = build_session_labels(task, domain_override="appworld")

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

            self.client.write_session_file(
                session_id,
                "aw.py",
                render_aw_client_script(opened.repl_url),
            )

            try:
                run_id = self.client.prompt_session(
                    session_id,
                    live_prompt,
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

            eval_payload = self.bridge.evaluate_and_close(opened.session_token)
            passed = bool(eval_payload.get("success", False))
            pass_pct = float(eval_payload.get("pass_percentage", 100.0 if passed else 0.0))
            score = round(max(0.0, min(1.0, pass_pct / 100.0)), 4)

            if run_id:
                record_eval_annotations(
                    self.client,
                    run_id,
                    {
                        "domain": "appworld",
                        "taskId": task.task_id,
                        "groupKey": task.group_key,
                        "passed": passed,
                        "score": score,
                        "passPercentage": pass_pct,
                        "taskCompleted": bool(eval_payload.get("task_completed", False)),
                        "replSteps": int(eval_payload.get("steps", 0)),
                    },
                )
                if self.collect_trajectories:
                    try:
                        traj = self.client.get_trajectory(run_id, include_raw=True)
                    except Exception:
                        traj = None
            final_wf_state = extract_workflow_phase(sess_info, outcome, traj)
        finally:
            if not eval_payload:
                try:
                    self.bridge.evaluate_and_close(opened.session_token)
                except Exception:
                    pass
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
                score=score,
                verify_exit_code=0 if passed else 1,
                verify_stdout=json.dumps(eval_payload, ensure_ascii=False),
                verify_stderr="" if not err_msg else err_msg,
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
                domain="appworld",
                hydrated_prompt=live_prompt,
                routing_decision=routing_decision,
            ),
            traj,
        )
