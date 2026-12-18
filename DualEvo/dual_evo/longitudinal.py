"""Cross-round longitudinal trajectory tracker and full-stream failure cluster aggregator."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from dual_evo.op_tagger import build_task_round_record, suggest_components_for_failure_mode
from dual_evo.types import (
    AbstractOpTag,
    Component,
    FailureCluster,
    OrthogonalArchetype,
    OrthogonalRepairDirection,
    TaskEvalResult,
    TaskRoundRecord,
    TaskSpec,
    TaskTransitionDiff,
    TransitionBucket,
)

_ARCHETYPE_META: dict[OrthogonalArchetype, tuple[str, list[Component]]] = {
    "discovery_pagination_logic": (
        "Exhaustive Discovery, Pagination, Filter & Edge-Case Logic",
        ["P", "S", "U", "F"],
    ),
    "submission_commit_verification_gate": (
        "Mandatory Submission, Commit & Test-Verification Gate",
        ["W", "P", "U", "S", "F"],
    ),
    "api_schema_contract_recovery": (
        "Schema Inspection, Identifier Quoting & Tool Error Recovery",
        ["U", "S", "P", "W"],
    ),
    "context_observation_compaction": (
        "Context Compaction & Turn-Budget Efficiency",
        ["F", "U", "P", "W"],
    ),
}


def classify_orthogonal_archetype(rec: TaskRoundRecord) -> OrthogonalArchetype:
    """Assign a single failed `D_stream` record to its primary causal bottleneck archetype.

    Because every failed task receives a unique `OrthogonalArchetype`, grouping failed tasks by
    this function produces a strict mathematical partition (`D_i ∩ D_j = ∅`, `⊔_k D_k = D_stream^fail`).
    """
    f_mode = rec.failure_mode
    if f_mode in {"turn_or_time_budget_exhausted"}:
        return "context_observation_compaction"
    if f_mode in {
        "unsubmitted_task_termination",
        "uncommitted_sql_answer",
        "premature_stop_without_tests",
        "workflow_guard_deadlock",
        "no_code_patch_generated",
    }:
        return "submission_commit_verification_gate"
    if f_mode in {
        "incomplete_pagination_or_filter_logic",
        "sql_aggregation_or_filter_mismatch",
        "edge_case_or_regression_test_failure",
        "incorrect_appworld_state_or_answer",
        "verification_command_failed",
    }:
        return "discovery_pagination_logic"
    if f_mode in {
        "api_contract_or_auth_error",
        "sql_schema_or_quoting_error",
        "syntax_or_import_breakage",
    }:
        return "api_schema_contract_recovery"
    # Deterministic fallback based on op sequence: missing verification/submission vs domain logic
    if "SUBMIT_COMPLETE" not in rec.op_sequence and "RUN_VERIFY" not in rec.op_sequence:
        return "submission_commit_verification_gate"
    return "discovery_pagination_logic"


def _first_divergence_step(prev_ops: list[AbstractOpTag], curr_ops: list[AbstractOpTag]) -> int | None:
    limit = min(len(prev_ops), len(curr_ops))
    for i in range(limit):
        if prev_ops[i] != curr_ops[i]:
            return i
    if len(prev_ops) != len(curr_ops):
        return limit
    return None


class LongitudinalTracker:
    """Maintains longitudinal task trajectories $(\\tau^{(1)}(x), \\dots, \\tau^{(e)}(x))$ across rounds."""

    def __init__(self) -> None:
        self.history_by_task: dict[str, list[TaskRoundRecord]] = defaultdict(list)
        self.round_records: dict[int, dict[str, TaskRoundRecord]] = {}
        self.round_transitions: dict[int, list[TaskTransitionDiff]] = {}

    def record_round(
        self,
        *,
        round_idx: int,
        bundle_id: str,
        bundle_digest: str | None,
        tasks: list[TaskSpec],
        results: list[TaskEvalResult],
        trajectories_by_task: dict[str, dict[str, Any]],
    ) -> tuple[dict[str, TaskRoundRecord], list[TaskTransitionDiff]]:
        task_by_id = {t.task_id: t for t in tasks}
        curr_map: dict[str, TaskRoundRecord] = {}
        transitions: list[TaskTransitionDiff] = []

        for res in results:
            tspec = task_by_id.get(res.task_id)
            traj = trajectories_by_task.get(res.task_id)
            prompt_text = res.hydrated_prompt or (tspec.prompt if tspec is not None else "")
            rd = res.routing_decision
            routed_cid = (
                rd.get("selected_candidate_id")
                if isinstance(rd, dict)
                else getattr(rd, "selected_candidate_id", None)
            )
            eff_bundle_id = str(routed_cid) if routed_cid else bundle_id
            eff_bundle_digest = res.bundle_digest or bundle_digest
            rec = build_task_round_record(
                round_idx=round_idx,
                bundle_id=eff_bundle_id,
                bundle_digest=eff_bundle_digest,
                task_prompt=prompt_text,
                result=res,
                trajectory=traj,
            )
            curr_map[res.task_id] = rec

            prior_list = self.history_by_task[res.task_id]
            prev_rec = prior_list[-1] if prior_list else None
            prior_list.append(rec)

            if prev_rec is None:
                bucket: TransitionBucket = "initial_pass" if rec.passed else "initial_fail"
                transitions.append(
                    TaskTransitionDiff(
                        task_id=rec.task_id,
                        group_key=rec.group_key,
                        domain=rec.domain,
                        round_idx=round_idx,
                        bucket=bucket,
                        prev_record=None,
                        curr_record=rec,
                        divergence_step=None,
                        score_delta=round(rec.instance_score, 4),
                        token_delta=0,
                        error_shifted=False,
                        added_ops=list(dict.fromkeys(rec.op_sequence)),
                        removed_ops=[],
                        summary=f"round_{round_idx}:{bucket} mode={rec.failure_mode} ops={'->'.join(rec.op_sequence[:6])}",
                    )
                )
            else:
                if not prev_rec.passed and rec.passed:
                    bucket = "fail_to_pass"
                elif prev_rec.passed and not rec.passed:
                    bucket = "pass_to_fail"
                elif not prev_rec.passed and not rec.passed:
                    bucket = "fail_to_fail"
                else:
                    bucket = "pass_to_pass"

                prev_set = set(prev_rec.op_sequence)
                curr_set = set(rec.op_sequence)
                added_ops: list[AbstractOpTag] = [op for op in dict.fromkeys(rec.op_sequence) if op not in prev_set]
                removed_ops: list[AbstractOpTag] = [op for op in dict.fromkeys(prev_rec.op_sequence) if op not in curr_set]
                div_step = _first_divergence_step(prev_rec.op_sequence, rec.op_sequence)
                err_shifted = (not prev_rec.passed and not rec.passed and prev_rec.failure_mode != rec.failure_mode)

                transitions.append(
                    TaskTransitionDiff(
                        task_id=rec.task_id,
                        group_key=rec.group_key,
                        domain=rec.domain,
                        round_idx=round_idx,
                        bucket=bucket,
                        prev_record=prev_rec,
                        curr_record=rec,
                        divergence_step=div_step,
                        score_delta=round(rec.instance_score - prev_rec.instance_score, 4),
                        token_delta=rec.total_tokens - prev_rec.total_tokens,
                        error_shifted=err_shifted,
                        added_ops=added_ops,
                        removed_ops=removed_ops,
                        summary=(
                            f"r{prev_rec.round_idx}->r{round_idx} [{bucket}] "
                            f"mode:{prev_rec.failure_mode}->{rec.failure_mode} "
                            f"added={added_ops} removed={removed_ops} tok_delta={rec.total_tokens - prev_rec.total_tokens}"
                        ),
                    )
                )

        self.round_records[round_idx] = curr_map
        self.round_transitions[round_idx] = transitions
        return curr_map, transitions

    def transition_counts(self, round_idx: int) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for diff in self.round_transitions.get(round_idx, []):
            counts[diff.bucket] += 1
        return dict(counts)

    def build_failure_clusters(
        self,
        round_idx: int,
        *,
        max_representatives_per_cluster: int = 3,
    ) -> list[FailureCluster]:
        """Aggregate 100% of failed $D_{\\text{stream}}$ runs in `round_idx` into ranked `FailureCluster`s."""
        curr_map = self.round_records.get(round_idx, {})
        diffs_by_task = {d.task_id: d for d in self.round_transitions.get(round_idx, [])}
        stream_total = max(1, len(curr_map))

        buckets: dict[str, list[TaskRoundRecord]] = defaultdict(list)
        for rec in curr_map.values():
            if not rec.passed:
                buckets[rec.failure_mode].append(rec)

        clusters: list[FailureCluster] = []
        for idx, (f_mode, members) in enumerate(
            sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        ):
            tr_counts: Counter[str] = Counter()
            for m in members:
                d = diffs_by_task.get(m.task_id)
                if d is not None:
                    tr_counts[d.bucket] += 1

            ordered_members = sorted(
                members,
                key=lambda r: (
                    0 if (diffs_by_task.get(r.task_id) and diffs_by_task[r.task_id].bucket == "pass_to_fail") else 1,
                    -r.workflow_rejections,
                    -sum(1 for s in r.steps if s.is_error),
                    r.task_id,
                ),
            )
            reps: list[str] = []
            seen_groups: set[str] = set()
            for m in ordered_members:
                if len(reps) >= max_representatives_per_cluster:
                    break
                if m.group_key not in seen_groups:
                    reps.append(m.task_id)
                    seen_groups.add(m.group_key)
            for m in ordered_members:
                if len(reps) >= max_representatives_per_cluster:
                    break
                if m.task_id not in reps:
                    reps.append(m.task_id)

            rep_run_ids = [curr_map[t].run_id for t in reps if curr_map[t].run_id]
            symptom_lines = [
                f"{t} (grp={curr_map[t].group_key}): ops={'->'.join(curr_map[t].op_sequence[:6])} | verify={curr_map[t].verifier_summary[:120]}"
                for t in reps
            ]
            clusters.append(
                FailureCluster(
                    cluster_id=f"r{round_idx}_fc{idx + 1:02d}_{f_mode}",
                    failure_mode=f_mode,
                    domain=members[0].domain,
                    count=len(members),
                    fraction_of_stream=round(len(members) / stream_total, 4),
                    task_ids=[m.task_id for m in ordered_members],
                    group_keys=sorted({m.group_key for m in ordered_members}),
                    transition_counts=dict(tr_counts),
                    representative_task_ids=reps,
                    representative_run_ids=rep_run_ids,  # type: ignore[arg-type]
                    symptom_summary=" || ".join(symptom_lines),
                    suggested_components=suggest_components_for_failure_mode(f_mode),
                )
            )
        return clusters

    def find_same_group_passing_sibling(
        self,
        *,
        round_idx: int,
        failed_record: TaskRoundRecord,
    ) -> TaskRoundRecord | None:
        curr_map = self.round_records.get(round_idx, {})
        candidates = [
            r
            for r in curr_map.values()
            if r.passed and r.group_key == failed_record.group_key and r.task_id != failed_record.task_id
        ]
        if not candidates:
            return None
        candidates.sort(
            key=lambda r: (
                sum(1 for s in r.steps if s.is_error),
                r.workflow_rejections,
                r.turns,
                r.total_tokens,
            )
        )
        return candidates[0]

    def best_passing_record(self, task_id: str) -> TaskRoundRecord | None:
        passing = [r for r in self.history_by_task.get(task_id, []) if r.passed]
        if not passing:
            return None
        passing.sort(
            key=lambda r: (
                -r.instance_score,
                sum(1 for s in r.steps if s.is_error),
                r.workflow_rejections,
                r.turns,
                r.total_tokens,
            )
        )
        return passing[0]

    def build_orthogonal_directions(
        self,
        round_idx: int,
        *,
        clusters: list[FailureCluster] | None = None,
        parent_candidate_id: str | None = None,
        filter_task_ids: set[str] | None = None,
        max_directions: int = 4,
        max_representatives_per_direction: int = 3,
    ) -> list[OrthogonalRepairDirection]:
        """Partition 100% of failed `D_stream` tasks into mutually non-overlapping orthogonal repair directions.

        Guarantees:
          1. Pairwise disjointness: `D_i.task_ids ∩ D_j.task_ids = ∅` for all `i != j`.
          2. Completeness: `⊔_k D_k.task_ids == failed_task_ids` (within `filter_task_ids` if given).
          3. Longitudinal + contrast grounding: attaches `transition_counts` (`pass_to_fail`, `fail_to_fail`,
             `initial_fail`) and paired passing contrast episodes (same-`group_key` sibling or prior-round pass).
        """
        curr_map = self.round_records.get(round_idx, {})
        diffs_by_task = {d.task_id: d for d in self.round_transitions.get(round_idx, [])}
        all_clusters = clusters if clusters is not None else self.build_failure_clusters(round_idx)
        cluster_by_mode = {c.failure_mode: c.cluster_id for c in all_clusters}

        failed_records = [
            rec
            for rec in curr_map.values()
            if not rec.passed and (filter_task_ids is None or rec.task_id in filter_task_ids)
        ]
        if not failed_records:
            return []

        stream_total = max(1, len(curr_map) if filter_task_ids is None else len(filter_task_ids))
        failed_total = len(failed_records)

        buckets: dict[OrthogonalArchetype, list[TaskRoundRecord]] = defaultdict(list)
        for rec in failed_records:
            arch = classify_orthogonal_archetype(rec)
            buckets[arch].append(rec)

        # If `max_directions` < number of active archetypes, fold smallest compatible archetypes without dropping tasks.
        max_dirs = max(1, int(max_directions))
        fold_targets: dict[OrthogonalArchetype, OrthogonalArchetype] = {
            "api_schema_contract_recovery": "discovery_pagination_logic",
            "context_observation_compaction": "submission_commit_verification_gate",
            "submission_commit_verification_gate": "discovery_pagination_logic",
        }
        while len(buckets) > max_dirs:
            smallest_arch = min(buckets.keys(), key=lambda a: (len(buckets[a]), a))
            target_arch = fold_targets.get(smallest_arch)
            if target_arch is None or target_arch == smallest_arch or target_arch not in buckets:
                others = [a for a in buckets if a != smallest_arch]
                if not others:
                    break
                target_arch = max(others, key=lambda a: (len(buckets[a]), a))
            buckets[target_arch].extend(buckets.pop(smallest_arch))

        directions: list[OrthogonalRepairDirection] = []
        prefix = f"r{round_idx}_{parent_candidate_id}_" if parent_candidate_id else f"r{round_idx}_"

        for idx, (arch, members) in enumerate(
            sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        ):
            tr_counts: Counter[str] = Counter()
            f_modes: list[str] = []
            c_ids: list[str] = []
            for m in members:
                d = diffs_by_task.get(m.task_id)
                if d is not None:
                    tr_counts[d.bucket] += 1
                if m.failure_mode not in f_modes:
                    f_modes.append(m.failure_mode)
                cid = cluster_by_mode.get(m.failure_mode)
                if cid and cid not in c_ids:
                    c_ids.append(cid)

            ordered_members = sorted(
                members,
                key=lambda r: (
                    0 if (diffs_by_task.get(r.task_id) and diffs_by_task[r.task_id].bucket == "pass_to_fail") else 1,
                    -r.workflow_rejections,
                    -sum(1 for s in r.steps if s.is_error),
                    r.task_id,
                ),
            )

            reps: list[str] = []
            seen_groups: set[str] = set()
            for m in ordered_members:
                if len(reps) >= max_representatives_per_direction:
                    break
                if m.group_key not in seen_groups:
                    reps.append(m.task_id)
                    seen_groups.add(m.group_key)
            for m in ordered_members:
                if len(reps) >= max_representatives_per_direction:
                    break
                if m.task_id not in reps:
                    reps.append(m.task_id)

            rep_run_ids = [curr_map[t].run_id for t in reps if curr_map[t].run_id]  # type: ignore[misc]

            contrast_pairs: list[dict[str, Any]] = []
            for m in ordered_members:
                if len(contrast_pairs) >= max_representatives_per_direction:
                    break
                sibling = self.find_same_group_passing_sibling(round_idx=round_idx, failed_record=m)
                prior_pass = self.best_passing_record(m.task_id)
                anchor = prior_pass or sibling
                if anchor is not None:
                    contrast_pairs.append(
                        {
                            "failed_task_id": m.task_id,
                            "failed_run_id": m.run_id,
                            "failed_ops": list(m.op_sequence[:8]),
                            "anchor_kind": "prior_round_pass" if prior_pass is not None else "same_group_sibling",
                            "passed_task_id": anchor.task_id,
                            "passed_run_id": anchor.run_id,
                            "passed_ops": list(anchor.op_sequence[:8]),
                        }
                    )

            symptom_lines = [
                f"{t} (grp={curr_map[t].group_key}, mode={curr_map[t].failure_mode}): "
                f"ops={'->'.join(curr_map[t].op_sequence[:6])} | verify={curr_map[t].verifier_summary[:120]}"
                for t in reps
            ]
            title, default_comps = _ARCHETYPE_META.get(
                arch,
                ("Orthogonal Failure Repair Direction", ["P", "U", "S", "F", "W"]),
            )
            directions.append(
                OrthogonalRepairDirection(
                    direction_id=f"{prefix}dir{idx + 1:02d}_{arch}",
                    title=title,
                    archetype=arch,
                    domain=members[0].domain,
                    cluster_ids=c_ids,
                    failure_modes=sorted(f_modes),
                    task_ids=[m.task_id for m in ordered_members],
                    group_keys=sorted({m.group_key for m in ordered_members}),
                    fraction_of_failed_stream=round(len(members) / failed_total, 4),
                    fraction_of_total_stream=round(len(members) / stream_total, 4),
                    transition_counts=dict(tr_counts),
                    representative_task_ids=reps,
                    representative_run_ids=rep_run_ids,  # type: ignore[arg-type]
                    contrast_pairs=contrast_pairs,
                    symptom_summary=" || ".join(symptom_lines),
                    target_components=list(default_comps),
                    parent_candidate_id=parent_candidate_id,
                )
            )

        return directions
