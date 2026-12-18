"""Deterministic zero-container local bundle & trajectory prescreener (no `callView` dependency)."""

from __future__ import annotations

from typing import Any

from dual_evo.lily_client import LilyClient
from dual_evo.types import (
    BundleDraft,
    CandidateProposal,
    FailureCluster,
    LayerMode,
    PrescreenScore,
)
from dual_evo.validators import validate_bundle_draft


def _context_char_size(context: dict[str, Any]) -> int:
    total = len(str(context.get("systemPrompt") or ""))
    for msg in context.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        c = msg.get("content")
        if isinstance(c, str):
            total += len(c)
        elif isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    total += len(part["text"])
    return total


def _draft_prompt_surface_text(draft: BundleDraft | None) -> str:
    if draft is None:
        return ""
    chunks: list[str] = []
    if draft.attached_prompt and draft.attached_prompt.strip():
        chunks.append(draft.attached_prompt.strip())
    if draft.memory_text and draft.memory_text.strip():
        chunks.append(draft.memory_text.strip())
    for tool_name, guidance in sorted(draft.tool_guidance.items()):
        if guidance and guidance.strip():
            chunks.append(f"[tool:{tool_name}] {guidance.strip()}")
    for sname, skill in sorted(draft.skills.items()):
        chunks.append(f"[skill:{sname}] {skill.description}\n{skill.body_markdown.strip()}")
    if draft.workflow and draft.workflow.strip():
        chunks.append(draft.workflow.strip())
    return "\n\n".join(chunks)


def _draft_injected_prompt_chars(draft: BundleDraft | None) -> int:
    if draft is None:
        return 0
    total = 0
    if draft.attached_prompt:
        total += len(draft.attached_prompt.strip())
    if draft.memory_text:
        total += len(draft.memory_text.strip())
    for guidance in draft.tool_guidance.values():
        if guidance:
            total += len(guidance.strip())
    for skill in draft.skills.values():
        # Lily injects compact skill catalog metadata (name + description) in system prompt; bodies load on demand.
        total += len(skill.name) + len(skill.description) + 32
    if draft.workflow and draft.workflow.strip():
        # Workflow hook contributes a concise phase status / prompt line per turn (~180 chars).
        total += 180
    return total


def _estimate_processor_compaction(
    processor: dict[str, Any] | None,
    traj: dict[str, Any],
) -> tuple[int, int]:
    """Return `(rerendered_count, chars_saved)` across recorded tool outputs in `traj`."""
    if not isinstance(processor, dict) or processor.get("format") != "lily.processor/v1":
        return 0, 0
    rules_by_tool = processor.get("tools")
    if not isinstance(rules_by_tool, dict) or not rules_by_tool:
        return 0, 0

    tool_items = traj.get("tools") or traj.get("toolExecutions") or []
    rerendered = 0
    chars_saved = 0
    for item in tool_items:
        if not isinstance(item, dict):
            continue
        tname = str(item.get("toolName") or item.get("name") or "bash")
        rules = rules_by_tool.get(tname) or []
        if not isinstance(rules, list) or not rules:
            continue
        raw_env = item.get("raw") if isinstance(item.get("raw"), dict) else {}
        output = raw_env.get("output") if isinstance(raw_env.get("output"), str) else item.get("output")
        if not isinstance(output, str) or not output:
            continue
        out_bytes = len(output.encode("utf-8"))
        out_lines = output.count("\n") + 1
        for rule in rules:
            if not isinstance(rule, dict):
                continue
            when = rule.get("when") or {}
            lines_gt = int(when.get("outputLinesGt") or 0)
            bytes_gt = int(when.get("outputBytesGt") or 0)
            if (lines_gt and out_lines <= lines_gt) or (bytes_gt and out_bytes <= bytes_gt):
                continue
            rerendered += 1
            kept_lines = out_lines
            max_line_chars = 1000
            for step in rule.get("steps") or []:
                if not isinstance(step, dict):
                    continue
                if step.get("op") == "truncateLines":
                    max_line_chars = int(step.get("maxChars") or max_line_chars)
                elif step.get("op") == "headTail":
                    kept_lines = min(
                        kept_lines,
                        int(step.get("head") or 20) + int(step.get("tail") or 10) + 1,
                    )
            est_after = min(len(output), kept_lines * min(120, max_line_chars) + 120)
            chars_saved += max(0, len(output) - est_after)
            break
    return rerendered, chars_saved


class CounterfactualPrescreener:
    """Validates candidate `BundleDraft`s statically and prescreens prompt/processor/workflow deltas locally."""

    def __init__(
        self,
        client: LilyClient | None = None,
        *,
        max_runs: int = 4,
        max_calls_per_run: int = 2,
        max_compression_ratio: float = 1.75,
    ) -> None:
        self.client = client
        self.max_runs = max_runs
        self.max_calls_per_run = max_calls_per_run
        self.max_compression_ratio = max_compression_ratio

    def validate_static(
        self,
        draft: BundleDraft,
        *,
        parent_draft: BundleDraft,
        layer_mode: LayerMode,
        domain: str,
    ) -> list[str]:
        return validate_bundle_draft(
            draft,
            parent=parent_draft,
            layer_mode=layer_mode,
            domain=domain,
        )

    def _compute_alignment_score(
        self,
        draft: BundleDraft,
        failure_modes: set[str],
    ) -> float:
        surface = _draft_prompt_surface_text(draft).lower()
        wf_active = bool(draft.workflow and draft.workflow.strip())
        checks = 0
        hits = 0.0
        if failure_modes & {
            "unsubmitted_task_termination",
            "uncommitted_sql_answer",
            "premature_stop_without_tests",
        }:
            checks += 1
            if wf_active or any(
                kw in surface
                for kw in ("complete_task", "--commit", "unittest", "pytest", "beforestop", "stop gate")
            ):
                hits += 1.0
        if failure_modes & {
            "incomplete_pagination_or_filter_logic",
            "sql_schema_or_quoting_error",
            "sql_aggregation_or_filter_mismatch",
            "edge_case_or_regression_test_failure",
            "api_contract_or_auth_error",
        }:
            checks += 1
            if any(
                kw in surface
                for kw in ("page_index", "--describe", "deepcopy", "nan", "pagination", "show_api_doc")
            ):
                hits += 1.0
        if failure_modes & {"context_or_observation_bloat", "turn_or_time_budget_exhausted"}:
            checks += 1
            if draft.processor is not None or wf_active:
                hits += 1.0
        return round(hits / checks, 4) if checks > 0 else 0.75

    def score_proposal(
        self,
        proposal: CandidateProposal,
        *,
        trajectories_by_run_id: dict[str, dict[str, Any]],
        clusters: list[FailureCluster],
        parent_draft: BundleDraft | None = None,
    ) -> PrescreenScore:
        if not proposal.bundle_digest:
            raise ValueError("CandidateProposal must be imported into Lily before counterfactual prescreening.")

        ordered_run_ids: list[str] = []
        target_cluster_set = set(proposal.target_clusters)
        scoped_clusters = (
            [fc for fc in clusters if fc.cluster_id in target_cluster_set]
            if target_cluster_set
            else list(clusters)
        )
        if not scoped_clusters:
            scoped_clusters = list(clusters)

        for rid in proposal.target_run_ids:
            if rid in trajectories_by_run_id and rid not in ordered_run_ids:
                ordered_run_ids.append(rid)
        for cp in (proposal.evidence.get("contrast_pairs") or []):
            if isinstance(cp, dict):
                prid = cp.get("passed_run_id")
                if isinstance(prid, str) and prid in trajectories_by_run_id and prid not in ordered_run_ids:
                    ordered_run_ids.append(prid)
        for fc in scoped_clusters:
            for rid in fc.representative_run_ids:
                if rid in trajectories_by_run_id and rid not in ordered_run_ids:
                    ordered_run_ids.append(rid)
        for rid in trajectories_by_run_id:
            if rid not in ordered_run_ids:
                ordered_run_ids.append(rid)
        ordered_run_ids = ordered_run_ids[: self.max_runs]

        failure_modes = {fc.failure_mode for fc in scoped_clusters}
        wf_active = bool(proposal.draft.workflow and proposal.draft.workflow.strip())
        wf_ratio = 1.0 if wf_active else 0.0
        align_score = self._compute_alignment_score(proposal.draft, failure_modes)

        prompt_delta_chars = _draft_injected_prompt_chars(proposal.draft) - _draft_injected_prompt_chars(parent_draft)
        calls_inspected = 0
        rerendered_obs = 0
        orig_chars = 0
        new_chars = 0
        notes: list[str] = []

        for run_id in ordered_run_ids:
            traj = trajectories_by_run_id.get(run_id) or {}
            run_rerendered, run_saved = _estimate_processor_compaction(proposal.draft.processor, traj)
            rerendered_obs += run_rerendered

            calls = [
                c
                for c in (traj.get("calls") or [])
                if isinstance(c, dict) and (c.get("purpose") in (None, "assistant")) and c.get("callId")
            ]
            if not calls:
                continue
            sampled = [calls[0]] if len(calls) == 1 else [calls[0], calls[-1]][: self.max_calls_per_run]
            for idx, call in enumerate(sampled):
                orig_ctx = call.get("input") or call.get("context") or {}
                oc = max(256, _context_char_size(orig_ctx))
                saved_here = run_saved if idx == len(sampled) - 1 else 0
                nc = max(1, oc + prompt_delta_chars - saved_here)
                orig_chars += oc
                new_chars += nc
                calls_inspected += 1

        if calls_inspected == 0:
            baseline = 4096
            comp_ratio = round(max(0.5, (baseline + prompt_delta_chars) / baseline), 4)
            overhead_penalty = max(0.0, comp_ratio - self.max_compression_ratio) * 0.8
            composite = round(
                max(
                    0.0,
                    0.55 * align_score
                    + 0.25 * wf_ratio
                    + 0.20 * min(1.0, 1.15 / max(0.5, comp_ratio))
                    - overhead_penalty,
                ),
                4,
            )
            return PrescreenScore(
                proposal_id=proposal.proposal_id,
                bundle_digest=proposal.bundle_digest,
                calls_inspected=0,
                rerendered_observations=rerendered_obs,
                mean_context_chars_delta=float(prompt_delta_chars),
                compression_ratio=comp_ratio,
                workflow_active_ratio=wf_ratio,
                critical_step_alignment=align_score,
                composite_score=composite,
                notes=notes or ["local_draft_prescreen_no_calls"],
            )

        mean_delta = round((new_chars - orig_chars) / calls_inspected, 2)
        comp_ratio = round(new_chars / max(1, orig_chars), 4)
        overhead_penalty = max(0.0, comp_ratio - self.max_compression_ratio) * 0.8
        composite = round(
            max(
                0.0,
                0.55 * align_score
                + 0.25 * wf_ratio
                + 0.20 * min(1.0, 1.15 / max(0.5, comp_ratio))
                - overhead_penalty,
            ),
            4,
        )
        if comp_ratio > self.max_compression_ratio:
            notes.append(f"context_overhead_high:{comp_ratio:.2f}")

        return PrescreenScore(
            proposal_id=proposal.proposal_id,
            bundle_digest=proposal.bundle_digest,
            calls_inspected=calls_inspected,
            rerendered_observations=rerendered_obs,
            mean_context_chars_delta=mean_delta,
            compression_ratio=comp_ratio,
            workflow_active_ratio=wf_ratio,
            critical_step_alignment=align_score,
            composite_score=composite,
            notes=notes,
        )
