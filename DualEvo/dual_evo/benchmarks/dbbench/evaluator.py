"""DBBenchEvaluator: runs Lily batch sessions wired to `DBBenchBridgeServer` via `db.py`."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Literal

from dual_evo.benchmarks.concurrent_eval import (
    TaskEvaluator,
    build_session_labels,
    extract_workflow_phase,
    record_eval_annotations,
    resolve_task_search_policy,
)
from dual_evo.benchmarks.dbbench.bridge import (
    DBBenchBridgeServer,
    OpenedDBBenchSession,
    render_db_client_script,
)
from dual_evo.benchmarks.splitters import infer_group_key
from dual_evo.lily_client import LilyClient
from dual_evo.types import BundleResolverFn, RoutingDecision, TaskEvalResult, TaskSpec


def format_dbbench_task_prompt(opened: OpenedDBBenchSession) -> str:
    return (
        f"DBBench Relational Database Task (`{opened.task_id}`, category=`{opened.task_type}`)\n\n"
        f"Task Instruction:\n{opened.description}\n\n"
        "Environment Interface:\n"
        "- Interact with the isolated task database via `db.py` in your current workspace:\n"
        "  1. Inspect table schemas & sample rows first: `python3 db.py --describe`\n"
        "  2. Run SQL queries/mutations: `python3 db.py --sql 'SELECT ...'`\n"
        "  3. Commit your final answer when verified: `python3 db.py --commit '<ANSWER>'`\n"
        "     (For `INSERT`/`UPDATE` tasks, verify the table state with a `SELECT` query, then run `python3 db.py --commit 'DONE'`).\n"
        f"- Step budget: at most {opened.max_interactions} SQL executions.\n"
    )


def build_dbbench_tasks(
    task_ids: list[str],
    *,
    split: Literal["train", "dev", "test"],
    workspace_seed_dir: Path,
    max_turns: int = 16,
    timeout_ms: int = 90_000,
) -> list[TaskSpec]:
    workspace_seed_dir.mkdir(parents=True, exist_ok=True)
    readme = workspace_seed_dir / "DBBENCH_WORKSPACE.txt"
    if not readme.exists():
        readme.write_text(
            "This workspace contains `db.py`, a capability-scoped SQL client connected to the active DBBench database.\n",
            encoding="utf-8",
        )
    return [
        TaskSpec(
            task_id=tid,
            prompt=f"[DBBench task {tid} — hydrated dynamically at session open]",
            workspace_dir=workspace_seed_dir,
            verify_cmd="true",
            split=split,
            domain="dbbench",
            group_key=infer_group_key("dbbench", tid),
            max_turns=max_turns,
            timeout_ms=timeout_ms,
            backend="local",
        )
        for tid in task_ids
    ]


class DBBenchEvaluator(TaskEvaluator):
    """Concurrent TaskEvaluator pairing each Lily workspace with an isolated SQLite DBBench session."""

    def __init__(
        self,
        client: LilyClient,
        bridge: DBBenchBridgeServer,
        *,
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
        self.bridge = bridge

    def evaluate_single_task(
        self,
        task: TaskSpec,
        *,
        bundle_digest: str | None,
        bundle_resolver: BundleResolverFn | None = None,
    ) -> tuple[TaskEvalResult, dict[str, Any] | None]:
        t0 = time.monotonic()
        opened = self.bridge.open_session(task.task_id)
        live_prompt = format_dbbench_task_prompt(opened)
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
        eval_payload: dict[str, Any] = {}
        passed = False

        try:
            if bundle_resolver is not None:
                eff_bundle_digest, routing_decision = bundle_resolver(task, live_prompt)

            eff_search = resolve_task_search_policy(task, self.search_policy, domain_override="dbbench")
            labels = build_session_labels(task, domain_override="dbbench")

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
                "db.py",
                render_db_client_script(opened.sql_base_url),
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
                    timeout_sec=max(30.0, task.timeout_ms / 1000.0 + 25.0),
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

            if run_id:
                record_eval_annotations(
                    self.client,
                    run_id,
                    {
                        "domain": "dbbench",
                        "taskId": task.task_id,
                        "groupKey": task.group_key,
                        "taskType": opened.task_type,
                        "passed": passed,
                        "score": 1.0 if passed else 0.0,
                        "answerCommitted": bool(eval_payload.get("answer_committed", False)),
                        "sqlSteps": int(eval_payload.get("steps", 0)),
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
                score=1.0 if passed else 0.0,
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
                domain="dbbench",
                hydrated_prompt=live_prompt,
                routing_decision=routing_decision,
            ),
            traj,
        )
