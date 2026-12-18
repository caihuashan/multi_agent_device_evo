"""Branch (2): Multi-Round C2/C3 3-Tier Skill Library & Contrastive Experience Bank Distiller (Offline Export Only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dual_evo.longitudinal import LongitudinalTracker
from dual_evo.types import (
    AbstractOpTag,
    DiagnosisStrategyPair,
    DistilledSkill,
    EvidenceTier,
    SkillLevel,
    TaskRoundRecord,
    TaskTransitionDiff,
)

_EVIDENCE_RANK: dict[EvidenceTier, int] = {
    "unverified_failure_diagnosis": 1,
    "verified_pass": 2,
    "sibling_contrast": 3,
    "cross_round_fail_to_pass": 4,
}


def _dedupe_ops(ops: list[AbstractOpTag]) -> list[AbstractOpTag]:
    out: list[AbstractOpTag] = []
    for op in ops:
        if not out or out[-1] != op:
            out.append(op)
    return out


def _domain_strategy_templates(domain: str, failure_mode: str) -> dict[str, Any]:
    if domain == "appworld":
        if failure_mode == "incomplete_pagination_or_filter_logic":
            return {
                "root_cause": "Agent queried only `page_index=0` or omitted exact direction/status predicates on multi-page AppWorld endpoints.",
                "tool_strategy": "Batch a `while True` loop over `page_index = 0, 1, ...` inside `python3 aw.py` until `not page`, then apply explicit field filters before aggregating.",
                "control_flow": "Require `DISCOVER_SCHEMA -> PAGINATE_ENUM -> SUBMIT_COMPLETE` before allowing assistant turn stop.",
                "anti_pattern": "Calling `list_*` / `search_*` once without `page_index` iteration and immediately submitting partial counts.",
                "c2_concrete": "Loop `page_index` across `apis.<app>.search_*` / `list_*` until `[]`, verify `direction`/`status`, then call `apis.supervisor.complete_task(...)`.",
            }
        return {
            "root_cause": "Agent terminated its turn after inspecting state or encountering an API error without invoking `apis.supervisor.complete_task(...)`.",
            "tool_strategy": "Check endpoint docs via `apis.api_docs.show_api_doc(app, api)` and explicitly execute `apis.supervisor.complete_task(answer=..., status='success')` via `python3 aw.py`.",
            "control_flow": "Gate `allowStop=false` in initial state `working` and transition to `completed` (`allowStop=true`) only upon `task_completed=true`.",
            "anti_pattern": "Printing the answer in prose without calling `apis.supervisor.complete_task`.",
            "c2_concrete": "Verify `[APPWORLD_STATUS: task_completed=true]` in `python3 aw.py` output prior to ending the session.",
        }

    if domain == "dbbench":
        if failure_mode == "sql_schema_or_quoting_error":
            return {
                "root_cause": "Agent issued SQL with unquoted reserved keywords (`order`, `group`, `rank`) or guessed column names without inspecting table metadata.",
                "tool_strategy": "Run `python3 db.py --describe` first and wrap all table/column identifiers that collide with SQL keywords in double quotes (`\"order\"`).",
                "control_flow": "Execute `DISCOVER_SCHEMA -> QUERY_STATE -> SUBMIT_COMPLETE` and append schema-inspection hints on nonzero SQL exit codes.",
                "anti_pattern": "Writing `SELECT order FROM ...` without quoting or skipping `python3 db.py --describe`.",
                "c2_concrete": "Inspect `PRAGMA table_info` via `python3 db.py --describe`, quote reserved columns (`\"order\"`), and commit with `python3 db.py --commit`.",
            }
        return {
            "root_cause": "Agent computed a query result in stdout or mis-aggregated NULL/duplicate rows without committing via `python3 db.py --commit`.",
            "tool_strategy": "Validate `COUNT(DISTINCT ...)` / `COALESCE` edge cases via `python3 db.py --sql` and commit exact scalar output via `python3 db.py --commit \"<answer>\"`.",
            "control_flow": "Block stop in `working` (`allowStop=false`) until `outputMatches: answer_committed=true` transitions to `committed`.",
            "anti_pattern": "Stopping after `python3 db.py --sql` without running `python3 db.py --commit`.",
            "c2_concrete": "Confirm `[DBBENCH_STATUS: answer_committed=true]` in `python3 db.py --commit` output before stopping.",
        }

    # swe_gym / coding
    if failure_mode in {"edge_case_or_regression_test_failure", "verification_command_failed"}:
        return {
            "root_cause": "Patch fixed the surface symptom but violated shared mutable-default isolation (`deepcopy`) or `NaN`/empty boundary invariants.",
            "tool_strategy": "Read both implementation and `test_*.py`, isolate nested mutable defaults with `copy.deepcopy`, guard `math.isnan` / empty inputs, and run `python3 -m unittest discover -v`.",
            "control_flow": "Require `READ_CONTEXT -> EDIT_CODE -> RUN_VERIFY` and reopen `inspect_and_edit` whenever `edit`/`write` runs after verification.",
            "anti_pattern": "Using shallow `.copy()` on nested dicts or dividing by raw `len(values)` when `NaN` entries are skipped.",
            "c2_concrete": "Use `copy.deepcopy` for nested config defaults, filter `not math.isnan(x)` before averaging, and verify exit code 0 on `unittest`/`pytest`.",
        }
    return {
        "root_cause": "Agent stopped after inspecting or editing files without running the repository test suite to confirm exit code 0.",
        "tool_strategy": "Execute `python3 -m unittest discover -v` (or `pytest`) via `bash` immediately after every `edit`/`write` call.",
        "control_flow": "Keep `allowStop=false` in `inspect_and_edit` until `(unittest|pytest)` exits with code 0, and transition back on subsequent edits.",
        "anti_pattern": "Editing source files and immediately returning a summary without executing `unittest` or `pytest`.",
        "c2_concrete": "Enforce `READ_CONTEXT -> EDIT_CODE -> RUN_VERIFY (exitCode=0)` before final response.",
    }


def _seed_skill_specs_for_record(rec: TaskRoundRecord) -> list[dict[str, Any]]:
    deduped_ops = _dedupe_ops(rec.op_sequence) or ["READ_CONTEXT", "QUERY_STATE", "SUBMIT_COMPLETE"]
    exemplar = " -> ".join(f"{s.tool}:{s.abstract_op}" for s in rec.steps[:5]) or "verified_trajectory"

    if rec.domain == "appworld":
        return [
            {
                "skill_id": "skill_appworld_planning_decompose_verify_submit",
                "level": "planning",
                "name": "Multi-App Schema-Paginate-Verify-Submit Plan",
                "c3_transferable": True,
                "trigger_condition": "Multi-step interactive API task requiring cross-app lookup, aggregation, or state mutation.",
                "preconditions": ["Interactive API REPL (`aw.py`) available"],
                "procedure_steps": [
                    "Discover target app & endpoint contracts before invoking unfamiliar APIs.",
                    "Authenticate user session and enumerate all paginated records (`page_index` until empty).",
                    "Apply exact filter predicates, perform required mutations, and invoke explicit completion API.",
                ],
                "verification_check": "Confirm `[APPWORLD_STATUS: task_completed=true]` before stopping.",
                "abstract_op_signature": ["DISCOVER_SCHEMA", "PAGINATE_ENUM", "SUBMIT_COMPLETE"],
                "concrete_exemplar": exemplar,
            },
            {
                "skill_id": "skill_appworld_functional_exhaustive_pagination",
                "level": "functional",
                "name": "Exhaustive 0-Indexed Page Enumeration & Predicate Filtering",
                "c3_transferable": True,
                "trigger_condition": "Any `list_*` or `search_*` endpoint supporting `page_index` pagination.",
                "preconditions": ["Authenticated session token acquired"],
                "procedure_steps": [
                    "Initialize `page_index = 0` and accumulator list `items = []`.",
                    "Loop `page = api(..., page_index=page_index)` until `not page`, extending `items`.",
                    "Filter `items` on explicit direction/status fields prior to computing totals or mutations.",
                ],
                "verification_check": "Verify loop terminated on an empty page `[]` rather than `page_index == 0`.",
                "abstract_op_signature": ["QUERY_STATE", "PAGINATE_ENUM"],
                "concrete_exemplar": exemplar,
            },
            {
                "skill_id": "skill_appworld_atomic_aw_repl_heredoc",
                "level": "atomic",
                "name": "AppWorld `aw.py` Heredoc Batching & `complete_task` Call",
                "c3_transferable": False,
                "trigger_condition": "Executing Python snippets against the stateful `aw.py` HTTP session bridge.",
                "preconditions": ["`aw.py` present in workspace"],
                "procedure_steps": [
                    "Run `python3 aw.py - <<'PY' ... PY` to preserve clean quoting across multi-line loops.",
                    "Call `apis.supervisor.complete_task(answer=str_or_num, status='success')` in the final step.",
                ],
                "verification_check": "Stdout ends with `[APPWORLD_STATUS: task_completed=true]` and exit code 0.",
                "abstract_op_signature": deduped_ops[:4],
                "concrete_exemplar": exemplar,
            },
        ]

    if rec.domain == "dbbench":
        return [
            {
                "skill_id": "skill_dbbench_planning_schema_first_sql_commit",
                "level": "planning",
                "name": "Schema-First Relational Query & Verified Answer Commit Plan",
                "c3_transferable": True,
                "trigger_condition": "Analytical or transactional question over a relational database.",
                "preconditions": ["Database CLI bridge (`db.py`) available"],
                "procedure_steps": [
                    "Inspect all table schemas, column types, and sample rows before drafting SQL.",
                    "Test candidate SQL query, checking reserved-identifier quoting and NULL/duplicate semantics.",
                    "Commit the verified scalar/list answer explicitly.",
                ],
                "verification_check": "Confirm `[DBBENCH_STATUS: answer_committed=true]` before stopping.",
                "abstract_op_signature": ["DISCOVER_SCHEMA", "QUERY_STATE", "SUBMIT_COMPLETE"],
                "concrete_exemplar": exemplar,
            },
            {
                "skill_id": "skill_dbbench_functional_identifier_quoting_and_null_guard",
                "level": "functional",
                "name": "Reserved SQL Keyword Quoting & NULL-Safe Aggregation",
                "c3_transferable": True,
                "trigger_condition": "SQL query referencing columns like `order`/`group`/`rank` or computing `AVG`/`SUM`/`COUNT`.",
                "preconditions": ["Table columns inspected via `--describe`"],
                "procedure_steps": [
                    "Wrap reserved table/column identifiers in ANSI double quotes (`\"order\"`).",
                    "Check whether `DISTINCT` or `WHERE col IS NOT NULL` is required by the question wording.",
                ],
                "verification_check": "SQL execution returns exit code 0 with non-empty expected row shape.",
                "abstract_op_signature": ["DISCOVER_SCHEMA", "QUERY_STATE"],
                "concrete_exemplar": exemplar,
            },
            {
                "skill_id": "skill_dbbench_atomic_db_cli_commit",
                "level": "atomic",
                "name": "DBBench `db.py --describe / --sql / --commit` Invocation",
                "c3_transferable": False,
                "trigger_condition": "Running SQL inspection and final answer submission via `db.py`.",
                "preconditions": ["`db.py` present in workspace"],
                "procedure_steps": [
                    "Run `python3 db.py --describe` once at task start.",
                    "Execute `python3 db.py --sql \"SELECT ...\"` to inspect exact values, then `python3 db.py --commit \"<val>\"`.",
                ],
                "verification_check": "Stdout contains `[DBBENCH_STATUS: answer_committed=true]`.",
                "abstract_op_signature": deduped_ops[:4],
                "concrete_exemplar": exemplar,
            },
        ]

    return [
        {
            "skill_id": "skill_swegym_planning_reproduce_isolate_verify",
            "level": "planning",
            "name": "Read-Isolate-Patch-Verify Repository Repair Plan",
            "c3_transferable": True,
            "trigger_condition": "Repository bugfix issue requiring code modification without breaking existing tests.",
            "preconditions": ["Git workspace and unit test runner (`unittest`/`pytest`) available"],
            "procedure_steps": [
                "Read target implementation and existing unit tests to localize the root cause.",
                "Audit boundary conditions (mutable defaults, `NaN`/`None`, empty inputs, off-by-one bounds).",
                "Apply minimal targeted edit and run unit tests to confirm zero regressions.",
            ],
            "verification_check": "Test runner (`unittest` or `pytest`) exits with code 0 after the final edit.",
            "abstract_op_signature": ["READ_CONTEXT", "EDIT_CODE", "RUN_VERIFY"],
            "concrete_exemplar": exemplar,
        },
        {
            "skill_id": "skill_swegym_functional_mutation_and_nan_guard",
            "level": "functional",
            "name": "Nested Mutable-State Deepcopy & NaN/Empty Boundary Guard",
            "c3_transferable": True,
            "trigger_condition": "Functions merging nested config dicts or computing numeric/windowed statistics.",
            "preconditions": ["Target function signature and callers inspected"],
            "procedure_steps": [
                "Deep-copy nested default containers (`copy.deepcopy`) before in-place recursive updates.",
                "Filter `math.isnan` / `None` prior to counting valid denominators, and guard empty collections.",
            ],
            "verification_check": "Repeated calls do not mutate module-level defaults and `NaN`/empty inputs pass assertions.",
            "abstract_op_signature": ["READ_CONTEXT", "EDIT_CODE", "RUN_VERIFY"],
            "concrete_exemplar": exemplar,
        },
        {
            "skill_id": "skill_swegym_atomic_unittest_discovery",
            "level": "atomic",
            "name": "Python `unittest` / `pytest` Verification Command",
            "c3_transferable": False,
            "trigger_condition": "Verifying Python repository edits in SWE-Gym workspace.",
            "preconditions": ["Modified `.py` files saved to workspace"],
            "procedure_steps": [
                "Run `python3 -m unittest discover -v` (or targeted `pytest -q`) via `bash`.",
                "Inspect `git diff` to ensure no unintended debug artifacts remain.",
            ],
            "verification_check": "Command exits with code 0 and prints `OK`.",
            "abstract_op_signature": deduped_ops[:4],
            "concrete_exemplar": exemplar,
        },
    ]


class KnowledgeAndSkillDistiller:
    """Iteratively distills & execution-refines 3-tier skills and contrastive `DiagnosisStrategyPair`s across rounds."""

    def __init__(self) -> None:
        self.skills: dict[str, DistilledSkill] = {}
        self.experience_pairs: dict[str, DiagnosisStrategyPair] = {}
        self.round_changelog: list[dict[str, Any]] = []

    def update_from_round(
        self,
        *,
        round_idx: int,
        tracker: LongitudinalTracker,
    ) -> dict[str, Any]:
        curr_map = tracker.round_records.get(round_idx, {})
        transitions = tracker.round_transitions.get(round_idx, [])

        added_skills = 0
        refined_skills = 0
        deprecated_skills = 0
        added_pairs = 0
        upgraded_pairs = 0

        # 1. Extract / reinforce 3-tier skills from passing records & refine via cross-round transitions
        for diff in transitions:
            rec = diff.curr_record
            if rec.passed:
                is_rescue = diff.bucket == "fail_to_pass"
                tier: EvidenceTier = "cross_round_fail_to_pass" if is_rescue else "verified_pass"
                for spec in _seed_skill_specs_for_record(rec):
                    sid = spec["skill_id"]
                    level: SkillLevel = spec["level"]
                    existing = self.skills.get(sid)
                    if existing is None:
                        init_conf = 0.85 if is_rescue else 0.68
                        self.skills[sid] = DistilledSkill(
                            skill_id=sid,
                            level=level,
                            name=spec["name"],
                            domain=rec.domain,
                            c3_transferable=bool(spec["c3_transferable"]),
                            trigger_condition=spec["trigger_condition"],
                            preconditions=list(spec["preconditions"]),
                            anti_preconditions=[],
                            procedure_steps=list(spec["procedure_steps"]),
                            verification_check=spec["verification_check"],
                            abstract_op_signature=list(spec["abstract_op_signature"]),
                            concrete_exemplar=spec["concrete_exemplar"],
                            evidence_tier=tier,
                            support_pass_count=1,
                            verified_rescue_count=1 if is_rescue else 0,
                            confidence=init_conf,
                            source_task_ids=[rec.task_id],
                            last_updated_round=round_idx,
                            revision_notes=[f"r{round_idx}: initialized from {diff.bucket} ({rec.task_id})"],
                        )
                        added_skills += 1
                    else:
                        existing.support_pass_count += 1
                        if is_rescue:
                            existing.verified_rescue_count += 1
                            if _EVIDENCE_RANK[tier] > _EVIDENCE_RANK[existing.evidence_tier]:
                                existing.evidence_tier = tier
                            existing.revision_notes.append(
                                f"r{round_idx}: verified fail_to_pass rescue on {rec.task_id} (added_ops={diff.added_ops})"
                            )
                        elif diff.bucket == "pass_to_pass" and diff.token_delta < 0:
                            existing.concrete_exemplar = spec["concrete_exemplar"]
                            existing.revision_notes.append(
                                f"r{round_idx}: compressed exemplar from leaner pass_to_pass on {rec.task_id} ({diff.token_delta} tokens)"
                            )
                        if rec.task_id not in existing.source_task_ids:
                            existing.source_task_ids.append(rec.task_id)
                        existing.confidence = round(
                            min(
                                0.99,
                                0.55
                                + 0.06 * existing.support_pass_count
                                + 0.12 * existing.verified_rescue_count
                                - 0.18 * existing.regression_penalty_count,
                            ),
                            4,
                        )
                        if existing.confidence >= 0.40:
                            existing.deprecated = False
                        existing.last_updated_round = round_idx
                        refined_skills += 1

            elif diff.bucket == "pass_to_fail" and diff.prev_record is not None:
                # Execution-feedback refinement on regression: attach anti_preconditions & penalize confidence
                for sid, sk in self.skills.items():
                    if sk.domain != rec.domain:
                        continue
                    sk.regression_penalty_count += 1
                    anti_note = (
                        f"Avoid `{rec.failure_mode}` (observed on {rec.task_id} in r{round_idx}; "
                        f"missing ops={diff.removed_ops or ['SUBMIT_COMPLETE']})."
                    )
                    if anti_note not in sk.anti_preconditions:
                        sk.anti_preconditions.append(anti_note)
                    sk.confidence = round(max(0.10, sk.confidence - 0.22), 4)
                    sk.last_updated_round = round_idx
                    sk.revision_notes.append(f"r{round_idx}: pass_to_fail regression penalty on {rec.task_id}")
                    if sk.confidence < 0.35:
                        sk.deprecated = True
                        deprecated_skills += 1
                    refined_skills += 1

            elif diff.bucket == "fail_to_fail" and diff.prev_record is not None:
                for sk in self.skills.values():
                    if sk.domain == rec.domain:
                        sk.unresolved_attempt_count += 1
                        if diff.error_shifted:
                            sk.revision_notes.append(
                                f"r{round_idx}: partial shift {diff.prev_record.failure_mode}->{rec.failure_mode} on {rec.task_id}"
                            )

        # 2. Extract & iteratively upgrade DiagnosisStrategyPairs across all 4 Evidence Tiers
        for diff in transitions:
            rec = diff.curr_record
            prev = diff.prev_record

            # Case A: Tier 1 (`cross_round_fail_to_pass`) — gold causal trajectory contrast on the exact same task!
            if diff.bucket == "fail_to_pass" and prev is not None:
                f_mode = prev.failure_mode
                pid = f"pair_{rec.domain}_{f_mode}"
                tmpl = _domain_strategy_templates(rec.domain, f_mode)
                contrast_info = {
                    "type": "cross_round_same_task",
                    "task_id": rec.task_id,
                    "failed_round": prev.round_idx,
                    "passed_round": rec.round_idx,
                    "failed_ops": prev.op_sequence,
                    "passed_ops": rec.op_sequence,
                    "added_ops": diff.added_ops,
                    "divergence_step": diff.divergence_step,
                }
                added, upgraded = self._upsert_pair(
                    pair_id=pid,
                    domain=rec.domain,
                    failure_mode=f_mode,
                    tier="cross_round_fail_to_pass",
                    failed_rec=prev,
                    passed_rec=rec,
                    tmpl=tmpl,
                    contrast_source=contrast_info,
                    round_idx=round_idx,
                )
                added_pairs += added
                upgraded_pairs += upgraded
                continue

            # Case B: Current record failed — check Tier 2 (`sibling_contrast`) or Tier 4 (`unverified_failure_diagnosis`)
            if not rec.passed:
                f_mode = rec.failure_mode
                pid = f"pair_{rec.domain}_{f_mode}"
                tmpl = _domain_strategy_templates(rec.domain, f_mode)
                sibling = tracker.find_same_group_passing_sibling(round_idx=round_idx, failed_record=rec)
                if sibling is not None:
                    contrast_info = {
                        "type": "same_group_sibling_contrast",
                        "group_key": rec.group_key,
                        "failed_task_id": rec.task_id,
                        "passing_sibling_task_id": sibling.task_id,
                        "failed_ops": rec.op_sequence,
                        "sibling_passed_ops": sibling.op_sequence,
                    }
                    added, upgraded = self._upsert_pair(
                        pair_id=pid,
                        domain=rec.domain,
                        failure_mode=f_mode,
                        tier="sibling_contrast",
                        failed_rec=rec,
                        passed_rec=sibling,
                        tmpl=tmpl,
                        contrast_source=contrast_info,
                        round_idx=round_idx,
                    )
                else:
                    contrast_info = {
                        "type": "single_failure_trace",
                        "task_id": rec.task_id,
                        "failed_ops": rec.op_sequence,
                        "bucket": diff.bucket,
                    }
                    added, upgraded = self._upsert_pair(
                        pair_id=pid,
                        domain=rec.domain,
                        failure_mode=f_mode,
                        tier="unverified_failure_diagnosis",
                        failed_rec=rec,
                        passed_rec=None,
                        tmpl=tmpl,
                        contrast_source=contrast_info,
                        round_idx=round_idx,
                    )
                    if diff.bucket == "pass_to_fail":
                        pair = self.experience_pairs[pid]
                        pair.regression_count += 1
                        pair.confidence = round(max(0.20, pair.confidence - 0.10), 4)
                added_pairs += added
                upgraded_pairs += upgraded

            # Case C: Clean initial/repeated pass — record Tier 3 (`verified_pass`) proactive strategy if none exists yet
            elif rec.passed and len(curr_map) > 0:
                proactive_mode = (
                    "incomplete_pagination_or_filter_logic"
                    if rec.domain == "appworld"
                    else ("sql_schema_or_quoting_error" if rec.domain == "dbbench" else "edge_case_or_regression_test_failure")
                )
                pid = f"pair_{rec.domain}_{proactive_mode}"
                if pid not in self.experience_pairs:
                    tmpl = _domain_strategy_templates(rec.domain, proactive_mode)
                    added, upgraded = self._upsert_pair(
                        pair_id=pid,
                        domain=rec.domain,
                        failure_mode=proactive_mode,
                        tier="verified_pass",
                        failed_rec=None,
                        passed_rec=rec,
                        tmpl=tmpl,
                        contrast_source={
                            "type": "verified_clean_pass",
                            "task_id": rec.task_id,
                            "passed_ops": rec.op_sequence,
                        },
                        round_idx=round_idx,
                    )
                    added_pairs += added
                    upgraded_pairs += upgraded

        summary = {
            "round_idx": round_idx,
            "total_skills": len(self.skills),
            "active_skills": sum(1 for s in self.skills.values() if not s.deprecated),
            "deprecated_skills": sum(1 for s in self.skills.values() if s.deprecated),
            "c3_transferable_skills": sum(1 for s in self.skills.values() if s.c3_transferable and not s.deprecated),
            "added_skills": added_skills,
            "refined_skills": refined_skills,
            "newly_deprecated_skills": deprecated_skills,
            "total_experience_pairs": len(self.experience_pairs),
            "added_pairs": added_pairs,
            "upgraded_pairs": upgraded_pairs,
            "pairs_by_evidence_tier": self._count_pairs_by_tier(),
        }
        self.round_changelog.append(summary)
        return summary

    def _count_pairs_by_tier(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for p in self.experience_pairs.values():
            counts[p.evidence_tier] = counts.get(p.evidence_tier, 0) + 1
        return counts

    def _upsert_pair(
        self,
        *,
        pair_id: str,
        domain: str,
        failure_mode: str,
        tier: EvidenceTier,
        failed_rec: TaskRoundRecord | None,
        passed_rec: TaskRoundRecord | None,
        tmpl: dict[str, Any],
        contrast_source: dict[str, Any],
        round_idx: int,
    ) -> tuple[int, int]:
        failed_ops = _dedupe_ops(failed_rec.op_sequence) if failed_rec else []
        passed_ops = _dedupe_ops(passed_rec.op_sequence) if passed_rec else ["DISCOVER_SCHEMA", "QUERY_STATE", "SUBMIT_COMPLETE"]
        repair_ops = [op for op in passed_ops if op not in set(failed_ops)] or passed_ops[-2:]

        trigger_sig = {
            "domain": domain,
            "failure_mode": failure_mode,
            "observed_failed_op_pattern": failed_ops,
            "verifier_symptom": failed_rec.verifier_summary[:180] if failed_rec else "preventive_guard",
        }
        c2_view = {
            "domain": domain,
            "concrete_guidance": tmpl["c2_concrete"],
            "tool_strategy": tmpl["tool_strategy"],
            "example_task_id": (passed_rec.task_id if passed_rec else (failed_rec.task_id if failed_rec else "")),
        }
        c3_view = {
            "failed_abstract_ops": failed_ops,
            "verified_abstract_ops": passed_ops,
            "required_repair_ops": repair_ops,
            "topology_invariant": tmpl["control_flow"],
            "transferable_across_benchmarks": True,
        }

        existing = self.experience_pairs.get(pair_id)
        task_id_ref = passed_rec.task_id if passed_rec else (failed_rec.task_id if failed_rec else "")
        if existing is None:
            base_conf = {
                "cross_round_fail_to_pass": 0.90,
                "sibling_contrast": 0.78,
                "verified_pass": 0.68,
                "unverified_failure_diagnosis": 0.45,
            }[tier]
            self.experience_pairs[pair_id] = DiagnosisStrategyPair(
                pair_id=pair_id,
                domain=domain,
                failure_mode=failure_mode,
                evidence_tier=tier,
                trigger_signature=trigger_sig,
                root_cause_diagnosis=tmpl["root_cause"],
                tool_strategy=tmpl["tool_strategy"],
                control_flow_strategy=tmpl["control_flow"],
                anti_pattern=tmpl["anti_pattern"],
                c2_view=c2_view,
                c3_view=c3_view,
                contrast_source=contrast_source,
                verified_resolution_count=1 if tier == "cross_round_fail_to_pass" else 0,
                sibling_support_count=1 if tier == "sibling_contrast" else 0,
                unresolved_count=1 if tier == "unverified_failure_diagnosis" else 0,
                confidence=base_conf,
                source_task_ids=[task_id_ref] if task_id_ref else [],
                last_updated_round=round_idx,
                revision_history=[f"r{round_idx}: created with tier={tier}"],
            )
            return 1, 0

        upgraded = 0
        if _EVIDENCE_RANK[tier] > _EVIDENCE_RANK[existing.evidence_tier]:
            old_tier = existing.evidence_tier
            existing.evidence_tier = tier
            existing.contrast_source = contrast_source
            existing.c2_view = c2_view
            existing.c3_view = c3_view
            existing.revision_history.append(f"r{round_idx}: upgraded evidence_tier {old_tier} -> {tier}")
            upgraded = 1

        if tier == "cross_round_fail_to_pass":
            existing.verified_resolution_count += 1
            existing.contrast_source = contrast_source
            existing.c3_view = c3_view
        elif tier == "sibling_contrast":
            existing.sibling_support_count += 1
        elif tier == "unverified_failure_diagnosis":
            existing.unresolved_count += 1

        if task_id_ref and task_id_ref not in existing.source_task_ids:
            existing.source_task_ids.append(task_id_ref)

        tier_floor = {
            "cross_round_fail_to_pass": 0.86,
            "sibling_contrast": 0.74,
            "verified_pass": 0.65,
            "unverified_failure_diagnosis": 0.42,
        }[existing.evidence_tier]
        existing.confidence = round(
            min(
                0.99,
                max(
                    tier_floor,
                    tier_floor
                    + 0.04 * existing.verified_resolution_count
                    + 0.02 * existing.sibling_support_count
                    - 0.08 * existing.regression_count,
                ),
            ),
            4,
        )
        existing.last_updated_round = round_idx
        return 0, upgraded

    def export_offline_artifacts(self, output_dir: Path) -> dict[str, str]:
        """Write offline-only `skills_kb.{json,jsonl}` and `experience_bank.{json,jsonl}` (zero test-time retrieval)."""
        output_dir.mkdir(parents=True, exist_ok=True)
        ordered_skills = sorted(
            self.skills.values(),
            key=lambda s: (s.deprecated, -s.confidence, s.level, s.skill_id),
        )
        ordered_pairs = sorted(
            self.experience_pairs.values(),
            key=lambda p: (-_EVIDENCE_RANK[p.evidence_tier], -p.confidence, p.pair_id),
        )

        skills_json = output_dir / "skills_kb.json"
        skills_jsonl = output_dir / "skills_kb.jsonl"
        exp_json = output_dir / "experience_bank.json"
        exp_jsonl = output_dir / "experience_bank.jsonl"
        changelog_json = output_dir / "distillation_changelog.json"

        skills_payload = {
            "schema": "dualevo.skills_kb/v1",
            "mode": "offline_export_only",
            "total_skills": len(ordered_skills),
            "by_level": {
                lvl: sum(1 for s in ordered_skills if s.level == lvl)
                for lvl in ("planning", "functional", "atomic")
            },
            "c3_transferable_count": sum(1 for s in ordered_skills if s.c3_transferable and not s.deprecated),
            "skills": [s.to_dict() for s in ordered_skills],
        }
        skills_json.write_text(json.dumps(skills_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        skills_jsonl.write_text(
            "".join(json.dumps(s.to_dict(), ensure_ascii=False) + "\n" for s in ordered_skills),
            encoding="utf-8",
        )

        exp_payload = {
            "schema": "dualevo.experience_bank/v1",
            "mode": "offline_export_only",
            "total_pairs": len(ordered_pairs),
            "by_evidence_tier": self._count_pairs_by_tier(),
            "pairs": [p.to_dict() for p in ordered_pairs],
        }
        exp_json.write_text(json.dumps(exp_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        exp_jsonl.write_text(
            "".join(json.dumps(p.to_dict(), ensure_ascii=False) + "\n" for p in ordered_pairs),
            encoding="utf-8",
        )
        changelog_json.write_text(
            json.dumps(self.round_changelog, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        return {
            "skills_kb_json": str(skills_json),
            "skills_kb_jsonl": str(skills_jsonl),
            "experience_bank_json": str(exp_json),
            "experience_bank_jsonl": str(exp_jsonl),
            "distillation_changelog_json": str(changelog_json),
        }


def distill_from_trajectory_dir(
    trajectories_dir: Path,
    output_dir: Path,
    *,
    save_round_snapshots: bool = True,
) -> dict[str, Any]:
    """Post-hoc offline C2/C3 distillation directly from archived `round_*_stream.jsonl` files.

    Requires zero Lily server or benchmark container access: replays saved per-round trajectories
    into `LongitudinalTracker`, updates `KnowledgeAndSkillDistiller` round by round, optionally
    writes `round_XX/` snapshots, and exports final `skills_kb` & `experience_bank` artifacts.
    """
    from dual_evo.trajectory_store import load_stream_rounds

    tracker = LongitudinalTracker()
    distiller = KnowledgeAndSkillDistiller()
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    sweeps = load_stream_rounds(trajectories_dir)
    round_snapshots: dict[str, dict[str, str]] = {}

    for sweep in sweeps:
        r_idx = int(sweep["round_idx"])
        tracker.record_round(
            round_idx=r_idx,
            bundle_id=str(sweep["candidate_id"]),
            bundle_digest=sweep.get("bundle_digest"),
            tasks=sweep["tasks"],
            results=sweep["results"],
            trajectories_by_task=sweep["trajectories_by_task"],
        )
        distiller.update_from_round(round_idx=r_idx, tracker=tracker)
        if save_round_snapshots:
            snap_dir = out_root / f"round_{r_idx:02d}"
            round_snapshots[f"round_{r_idx:02d}"] = distiller.export_offline_artifacts(snap_dir)

    final_artifacts = distiller.export_offline_artifacts(out_root)
    return {
        "replayed_rounds": len(sweeps),
        "artifacts": final_artifacts,
        "round_snapshots": round_snapshots,
        "changelog": distiller.round_changelog,
    }
