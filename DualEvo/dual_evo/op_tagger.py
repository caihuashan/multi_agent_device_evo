"""Trajectory parser, de-lexicalized `AbstractOpTag` sequence extractor, and failure-mode classifier."""

from __future__ import annotations

import json
import re
from typing import Any

from dual_evo.types import (
    AbstractOpTag,
    Component,
    StepDigest,
    TaskEvalResult,
    TaskRoundRecord,
)


def _truncate(text: str, limit: int = 320) -> str:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    return f"{cleaned[:limit]}...[+{len(cleaned) - limit} chars]"


def classify_abstract_op(
    *,
    tool_name: str,
    args_text: str,
    output_text: str,
    is_error: bool,
    workflow_blocked: bool,
) -> AbstractOpTag:
    combined = f"{tool_name} {args_text}"
    lower = combined.lower()

    if workflow_blocked:
        return "WORKFLOW_BLOCKED"
    if "complete_task(" in combined or "--commit" in combined:
        return "SUBMIT_COMPLETE"
    if any(
        kw in combined
        for kw in (
            "show_app_descriptions",
            "show_api_descriptions",
            "show_api_doc",
            "--describe",
            "PRAGMA table_info",
        )
    ):
        return "DISCOVER_SCHEMA"
    if "page_index" in combined or ("while " in combined and "get_" in combined):
        return "PAGINATE_ENUM"
    if tool_name in {"edit", "write"}:
        return "EDIT_CODE"
    if any(kw in lower for kw in ("unittest", "pytest", "git diff", "git status")):
        return "RUN_VERIFY"
    if re.search(r"\b(INSERT\s+INTO|UPDATE\s+\S+|DELETE\s+FROM)\b", args_text, flags=re.IGNORECASE) or any(
        kw in combined for kw in ("send_money", "create_playlist", "close_task", "update_", "create_", "delete_")
    ):
        return "MUTATE_STATE"
    if re.search(r"\bSELECT\b", args_text, flags=re.IGNORECASE) or any(
        kw in combined for kw in ("get_", "list_", "search_", "show_", ".login(")
    ):
        return "QUERY_STATE"
    if is_error:
        return "HANDLE_ERROR"
    if tool_name == "read" or any(kw in lower for kw in ("grep ", "rg ", "find ", "cat ", "ls ")):
        return "READ_CONTEXT"
    return "QUERY_STATE"


def extract_steps_and_ops(
    trajectory: dict[str, Any] | None,
) -> tuple[list[StepDigest], list[AbstractOpTag], str]:
    """Parse Lily `GET /api/runs/:id/trajectory?raw=1` (or synthetic test dicts) into `StepDigest` + `AbstractOpTag`s."""
    if not isinstance(trajectory, dict):
        return [], [], ""

    final_assistant_text = ""
    outcome_obj = trajectory.get("outcome")
    if isinstance(outcome_obj, dict) and isinstance(outcome_obj.get("finalText"), str):
        final_assistant_text = outcome_obj["finalText"].strip()[:400]
    turns_list = trajectory.get("turns") or []
    if not final_assistant_text and isinstance(turns_list, list) and turns_list:
        last_turn = turns_list[-1]
        if isinstance(last_turn, dict):
            final_assistant_text = str(last_turn.get("assistantText") or "")[:400]

    raw_items: list[dict[str, Any]] = []
    if isinstance(trajectory.get("toolExecutions"), list) and trajectory["toolExecutions"]:
        raw_items = [x for x in trajectory["toolExecutions"] if isinstance(x, dict)]
    elif isinstance(trajectory.get("steps"), list) and trajectory["steps"]:
        raw_items = [x for x in trajectory["steps"] if isinstance(x, dict)]
    elif isinstance(trajectory.get("tools"), list) and trajectory["tools"]:
        seen_tc_ids: set[str] = set()
        for t in trajectory["tools"]:
            if not isinstance(t, dict):
                continue
            tc_id = str(t.get("toolCallId") or "")
            if tc_id:
                seen_tc_ids.add(tc_id)
            raw_env = t.get("raw") if isinstance(t.get("raw"), dict) else {}
            exec_info = raw_env.get("exec") if isinstance(raw_env.get("exec"), dict) else {}
            obs_obj = t.get("observation")
            obs_text = ""
            if isinstance(obs_obj, str):
                obs_text = obs_obj
            elif isinstance(obs_obj, dict) and isinstance(obs_obj.get("content"), list):
                obs_text = "\n".join(
                    str(p.get("text", "")) for p in obs_obj["content"] if isinstance(p, dict)
                )
            raw_items.append(
                {
                    "toolName": t.get("toolName") or raw_env.get("tool") or "bash",
                    "args": t.get("args") or raw_env.get("args") or {},
                    "output": raw_env.get("output") if isinstance(raw_env.get("output"), str) else obs_text,
                    "exitCode": exec_info.get("exitCode") if "exitCode" in exec_info else t.get("exitCode"),
                    "isError": bool(t.get("isError", False)),
                }
            )
        # Also pick up any synthetic `[Workflow Gate Blocked ...]` toolResults from the last LLM call input
        calls = trajectory.get("calls") or []
        if calls and isinstance(calls[-1], dict):
            last_ctx = calls[-1].get("input") or calls[-1].get("context") or {}
            msgs = last_ctx.get("messages") if isinstance(last_ctx, dict) else None
            if isinstance(msgs, list):
                pending_calls: dict[str, tuple[str, Any]] = {}
                for m in msgs:
                    if not isinstance(m, dict):
                        continue
                    role = m.get("role", "")
                    content = m.get("content")
                    if role == "assistant" and isinstance(content, list):
                        for blk in content:
                            if isinstance(blk, dict) and blk.get("type") in {"toolCall", "tool_use"}:
                                tid = str(blk.get("id") or blk.get("toolCallId") or "")
                                pending_calls[tid] = (
                                    str(blk.get("name") or blk.get("toolName") or "bash"),
                                    blk.get("arguments") or blk.get("input") or {},
                                )
                    elif role in {"toolResult", "tool"}:
                        tid = str(m.get("toolCallId") or m.get("id") or "")
                        if tid in seen_tc_ids:
                            continue
                        out_parts: list[str] = []
                        if isinstance(content, str):
                            out_parts.append(content)
                        elif isinstance(content, list):
                            for blk in content:
                                if isinstance(blk, dict) and isinstance(blk.get("text"), str):
                                    out_parts.append(blk["text"])
                        out_txt = "\n".join(out_parts)
                        details = m.get("details") if isinstance(m.get("details"), dict) else {}
                        if details.get("lilyWorkflowGateBlocked") or "[workflow gate blocked" in out_txt.lower():
                            t_name, t_args = pending_calls.get(tid, (str(m.get("toolName") or "bash"), {}))
                            raw_items.append(
                                {
                                    "toolName": t_name,
                                    "args": t_args,
                                    "output": out_txt,
                                    "exitCode": None,
                                    "isError": True,
                                    "workflowBlocked": True,
                                }
                            )
    else:
        # Check Lily `calls` with `envelope` (tool envelopes) OR `calls[-1].input.messages` / `context.messages`
        calls = trajectory.get("calls") or []
        env_calls = [c for c in calls if isinstance(c, dict) and isinstance(c.get("envelope"), dict)]
        if env_calls:
            for c in env_calls:
                env = c.get("envelope") or {}
                raw_items.append(
                    {
                        "toolName": c.get("toolName") or env.get("toolName") or "bash",
                        "args": c.get("args") or {},
                        "output": env.get("rawText") or "",
                        "exitCode": env.get("exitCode"),
                        "isError": bool(env.get("isError", False)),
                    }
                )
        else:
            msgs = trajectory.get("messages")
            if not isinstance(msgs, list) and calls and isinstance(calls[-1], dict):
                ctx = calls[-1].get("input") or calls[-1].get("context") or {}
                if isinstance(ctx, dict):
                    msgs = ctx.get("messages")
            if isinstance(msgs, list):
                pending_calls_fallback: dict[str, tuple[str, Any]] = {}
                for m in msgs:
                    if not isinstance(m, dict):
                        continue
                    role = m.get("role", "")
                    content = m.get("content")
                    if role == "assistant":
                        if isinstance(content, str) and content.strip() and not final_assistant_text:
                            final_assistant_text = content.strip()[:400]
                        elif isinstance(content, list):
                            for blk in content:
                                if not isinstance(blk, dict):
                                    continue
                                if blk.get("type") == "text" and isinstance(blk.get("text"), str) and not final_assistant_text:
                                    final_assistant_text = blk["text"].strip()[:400]
                                elif blk.get("type") in {"toolCall", "tool_use"}:
                                    tc_id = str(blk.get("id") or blk.get("toolCallId") or f"tc_{len(pending_calls_fallback)}")
                                    t_name = str(blk.get("name") or blk.get("toolName") or "bash")
                                    t_args = blk.get("arguments") or blk.get("input") or {}
                                    pending_calls_fallback[tc_id] = (t_name, t_args)
                    elif role in {"toolResult", "tool"}:
                        tc_id = str(m.get("toolCallId") or m.get("id") or "")
                        t_name, t_args = pending_calls_fallback.get(tc_id, (str(m.get("toolName") or "bash"), {}))
                        out_parts_fb: list[str] = []
                        if isinstance(content, str):
                            out_parts_fb.append(content)
                        elif isinstance(content, list):
                            for blk in content:
                                if isinstance(blk, dict) and isinstance(blk.get("text"), str):
                                    out_parts_fb.append(blk["text"])
                        details = m.get("details") if isinstance(m.get("details"), dict) else {}
                        raw_items.append(
                            {
                                "toolName": t_name,
                                "args": t_args,
                                "output": "\n".join(out_parts_fb),
                                "exitCode": m.get("exitCode"),
                                "isError": bool(m.get("isError", False)),
                                "workflowBlocked": bool(details.get("lilyWorkflowGateBlocked")),
                            }
                        )

    steps: list[StepDigest] = []
    op_seq: list[AbstractOpTag] = []

    for idx, item in enumerate(raw_items):
        tool_name = str(item.get("toolName") or item.get("tool") or item.get("name") or "bash")
        raw_args = item.get("args") or item.get("arguments") or item.get("input") or item.get("command") or ""
        if isinstance(raw_args, dict):
            target_hint = str(raw_args.get("command") or raw_args.get("path") or json.dumps(raw_args, ensure_ascii=False))
            args_str = json.dumps(raw_args, ensure_ascii=False)
        else:
            target_hint = str(raw_args)
            args_str = str(raw_args)

        raw_out = item.get("output") or item.get("result") or item.get("stdout") or ""
        out_str = raw_out if isinstance(raw_out, str) else json.dumps(raw_out, ensure_ascii=False)
        exit_code_raw = item.get("exitCode")
        exit_code = int(exit_code_raw) if isinstance(exit_code_raw, int) and not isinstance(exit_code_raw, bool) else None

        wf_blocked = bool(
            item.get("workflowBlocked")
            or item.get("workflowRejected")
            or "[workflow gate blocked" in out_str.lower()
            or "workflow guard rejected" in out_str.lower()
            or "blocked in workflow state" in out_str.lower()
            or "blocked in workflow phase" in out_str.lower()
        )
        is_err = bool(
            item.get("isError")
            or wf_blocked
            or (exit_code is not None and exit_code != 0)
            or any(
                kw in out_str
                for kw in (
                    "Execution failed",
                    "Traceback (most recent call last):",
                    "SQL Execution Error:",
                    "SyntaxError:",
                )
            )
        )
        op_tag = classify_abstract_op(
            tool_name=tool_name,
            args_text=target_hint or args_str,
            output_text=out_str,
            is_error=is_err,
            workflow_blocked=wf_blocked,
        )
        steps.append(
            StepDigest(
                step_index=idx,
                tool=tool_name,
                target_hint=_truncate(target_hint, 180),
                abstract_op=op_tag,
                exit_code=exit_code,
                is_error=is_err,
                workflow_blocked=wf_blocked,
                output_chars=len(out_str),
                output_excerpt=_truncate(out_str, 260),
            )
        )
        op_seq.append(op_tag)

    return steps, op_seq, final_assistant_text


def classify_failure_mode(
    domain: str,
    result: TaskEvalResult,
    steps: list[StepDigest],
) -> str:
    if result.passed:
        return "passed"
    if result.error and ("timeout" in result.error.lower() or "timed out" in result.error.lower()):
        return "turn_or_time_budget_exhausted"
    if result.workflow_rejections >= 2 or any(s.workflow_blocked for s in steps):
        return "workflow_guard_deadlock"

    v_text = f"{result.verify_stdout}\n{result.verify_stderr}"
    tool_errors = sum(1 for s in steps if s.is_error)

    if domain == "appworld":
        if '"task_completed": false' in v_text.lower() or not any(s.abstract_op == "SUBMIT_COMPLETE" for s in steps):
            return "unsubmitted_task_termination"
        if 0.0 < result.score < 1.0 or not any(s.abstract_op == "PAGINATE_ENUM" for s in steps):
            return "incomplete_pagination_or_filter_logic"
        if tool_errors > 0:
            return "api_contract_or_auth_error"
        return "incorrect_appworld_state_or_answer"

    if domain == "dbbench":
        if '"answer_committed": false' in v_text.lower() or not any(s.abstract_op == "SUBMIT_COMPLETE" for s in steps):
            return "uncommitted_sql_answer"
        if tool_errors > 0 or any("SQL Execution Error" in s.output_excerpt for s in steps):
            return "sql_schema_or_quoting_error"
        return "sql_aggregation_or_filter_mismatch"

    # swe_gym / coding
    has_edit = any(s.abstract_op == "EDIT_CODE" for s in steps)
    has_verify = any(s.abstract_op == "RUN_VERIFY" for s in steps)
    if not has_edit:
        return "no_code_patch_generated"
    if not has_verify:
        return "premature_stop_without_tests"
    if "FAIL:" in v_text or "AssertionError" in v_text:
        return "edge_case_or_regression_test_failure"
    if "ERROR:" in v_text or "SyntaxError" in v_text or "ImportError" in v_text:
        return "syntax_or_import_breakage"
    return "verification_command_failed"


def suggest_components_for_failure_mode(failure_mode: str) -> list[Component]:
    if failure_mode in {
        "unsubmitted_task_termination",
        "uncommitted_sql_answer",
        "premature_stop_without_tests",
        "workflow_guard_deadlock",
    }:
        return ["W", "P"]
    if failure_mode in {"turn_or_time_budget_exhausted"}:
        return ["F", "U"]
    if failure_mode in {
        "incomplete_pagination_or_filter_logic",
        "sql_schema_or_quoting_error",
        "sql_aggregation_or_filter_mismatch",
        "edge_case_or_regression_test_failure",
    }:
        return ["P", "S", "U"]
    return ["P", "U", "W"]


def build_task_round_record(
    *,
    round_idx: int,
    bundle_id: str,
    bundle_digest: str | None,
    task_prompt: str,
    result: TaskEvalResult,
    trajectory: dict[str, Any] | None,
) -> TaskRoundRecord:
    steps, op_seq, final_assistant_text = extract_steps_and_ops(trajectory)
    f_mode = classify_failure_mode(result.domain, result, steps)
    v_summary = _truncate(f"{result.verify_stdout}\n{result.verify_stderr}", 360)
    return TaskRoundRecord(
        task_id=result.task_id,
        group_key=result.group_key,
        domain=result.domain,
        round_idx=round_idx,
        bundle_id=bundle_id,
        bundle_digest=bundle_digest,
        passed=result.passed,
        score=result.score,
        instance_score=result.instance_score,
        total_tokens=result.total_tokens,
        turns=result.turns,
        tool_calls=result.tool_calls,
        workflow_rejections=result.workflow_rejections,
        final_workflow_state=result.final_workflow_state,
        run_id=result.run_id,
        prompt_preview=_truncate(task_prompt, 320),
        steps=steps,
        op_sequence=op_seq,
        failure_mode=f_mode,
        verifier_summary=v_summary,
        final_assistant_text=final_assistant_text,
    )
