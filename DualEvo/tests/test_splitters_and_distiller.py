"""Unit tests for real 3-benchmark group-disjoint splitters, static validators, monotonic holdout gate, and multi-round distiller."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from dual_evo.benchmarks.splitters import (
    partition_appworld_splits,
    partition_dbbench_splits,
    partition_swe_gym_splits,
)
from dual_evo.distiller import KnowledgeAndSkillDistiller, distill_from_trajectory_dir
from dual_evo.longitudinal import LongitudinalTracker
from dual_evo.pareto import MonotonicHoldoutGate
from dual_evo.proposer import RuleBasedClusterProposer
from dual_evo.trajectory_store import TrajectoryArchiveStore, replay_longitudinal_tracker
from dual_evo.types import (
    BundleDraft,
    BundleEvalSummary,
    DualEvoArchiveEntry,
    TaskEvalResult,
    TaskSpec,
)
from dual_evo.validators import validate_bundle_draft


def _find_benchmark_root() -> Path | None:
    env_dir = os.environ.get("HARNESS_BENCHMARK_DIR")
    candidates: list[Path] = []
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend(
        [
            Path(__file__).resolve().parents[2] / "harness_benchmark",
            Path(__file__).resolve().parents[3] / "harness_benchmark",
            Path.home() / "Documents" / "harness_benchmark",
        ]
    )
    for p in candidates:
        try:
            if p.exists():
                return p
        except OSError:
            continue
    return None


class SplittersValidatorsAndDistillerTest(unittest.TestCase):
    def test_real_benchmark_group_disjoint_splits(self) -> None:
        bench_root = _find_benchmark_root()
        if bench_root is None:
            self.skipTest("Benchmark directory not mounted")

        aw = partition_appworld_splits(bench_root / "AppWorld", pareto_size=60)
        self.assertEqual(len(aw.d_pareto_ids), 60)
        self.assertEqual(len(aw.d_stream_ids), 260)
        self.assertEqual(len(aw.val_ids), 150)
        self.assertEqual(len(aw.test_ids), 262)
        self.assertTrue(set(aw.d_pareto_ids).isdisjoint(aw.d_stream_ids))
        self.assertTrue(set(aw.d_pareto_ids).isdisjoint(aw.val_ids))
        self.assertTrue(set(aw.d_pareto_ids).isdisjoint(aw.test_ids))
        aw_pareto_groups = {aw.group_by_task_id[t] for t in aw.d_pareto_ids}
        aw_stream_groups = {aw.group_by_task_id[t] for t in aw.d_stream_ids}
        self.assertTrue(aw_pareto_groups.isdisjoint(aw_stream_groups))

        swe = partition_swe_gym_splits(bench_root / "SWE-Gym", pareto_size=48, group_isolation="auto")
        self.assertEqual(len(swe.d_pareto_ids), 48)
        self.assertEqual(len(swe.d_stream_ids), 192)
        self.assertEqual(len(swe.val_ids), 100)
        self.assertEqual(len(swe.test_ids), 160)
        self.assertTrue(set(swe.d_pareto_ids).isdisjoint(swe.d_stream_ids))

        dbb = partition_dbbench_splits(bench_root / "DBBench", pareto_size=96)
        self.assertEqual(len(dbb.d_pareto_ids), 96)
        self.assertEqual(len(dbb.d_stream_ids), 1504)
        self.assertEqual(len(dbb.val_ids), 200)
        self.assertEqual(len(dbb.test_ids), 300)
        dbb_pareto_groups = {dbb.group_by_task_id[t] for t in dbb.d_pareto_ids}
        dbb_stream_groups = {dbb.group_by_task_id[t] for t in dbb.d_stream_ids}
        self.assertTrue(dbb_pareto_groups.isdisjoint(dbb_stream_groups))

    def test_proposer_candidates_pass_static_validators_and_layer_masks(self) -> None:
        seed = BundleDraft()
        empty_summary = BundleEvalSummary(bundle_digest="sha256:00", label="seed", layer_mode="H_base", results=[])
        parent = DualEvoArchiveEntry(
            candidate_id="seed",
            round_idx=0,
            bundle_digest="sha256:00",
            label="seed",
            layer_mode="H_base",
            origin_kind="seed",
            parent_ids=[],
            parent_digests=[],
            target_clusters=[],
            mutated_components=[],
            step_mutated_components=[],
            rationale="seed",
            draft=seed,
            pareto_summary=empty_summary,
        )
        proposer = RuleBasedClusterProposer()
        for domain in ("appworld", "dbbench", "swe_gym"):
            for mode in ("C0", "C1", "C0+C1"):
                props = proposer.propose_candidates(
                    round_idx=1,
                    domain=domain,
                    layer_mode=mode,  # type: ignore[arg-type]
                    seed_draft=seed,
                    parent_entry=parent,
                    clusters=[],
                    regressions=[],
                    records_by_task={},
                    max_proposals=4,
                )
                self.assertGreaterEqual(len(props), 1)
                for p in props:
                    errs = validate_bundle_draft(p.draft, parent=seed, layer_mode=mode, domain=domain)  # type: ignore[arg-type]
                    self.assertEqual(errs, [], f"Unexpected errors for {domain}/{mode}/{p.proposal_id}: {errs}")

        # Verify validator catches missing outputBytesGt on AppWorld processor
        bad_draft = BundleDraft(
            processor={
                "format": "lily.processor/v1",
                "tools": {"bash": [{"when": {"outputLinesGt": 40}, "steps": [{"op": "stripAnsi"}]}]},
            }
        )
        errs = validate_bundle_draft(bad_draft, parent=seed, layer_mode="C1", domain="appworld")
        self.assertTrue(any("outputBytesGt" in e for e in errs))

        # Verify validator rejects legacy lily.workflow/v1 dict and stop-gate deadlocks
        legacy_wf = BundleDraft(workflow={"format": "lily.workflow/v1", "initial": "s", "states": {"s": {}}})  # type: ignore[arg-type]
        self.assertTrue(
            any("lily.workflow/v1" in e for e in validate_bundle_draft(legacy_wf, parent=seed, layer_mode="C1", domain="appworld"))
        )
        deadlock_wf = BundleDraft(
            workflow=(
                'import { defineWorkflow } from "lily-harness";\n'
                "export default defineWorkflow({\n"
                '  name: "deadlock",\n'
                '  initialState: () => ({ phase: "working" }),\n'
                '  beforeStop: () => ({ block: { reason: "never allow" } }),\n'
                "});\n"
            )
        )
        self.assertTrue(
            any("deadlock" in e for e in validate_bundle_draft(deadlock_wf, parent=seed, layer_mode="C1", domain="appworld"))
        )

    def test_multi_round_longitudinal_tracker_and_distiller_refinement(self) -> None:
        tasks = [
            TaskSpec(task_id="t_pag_1", group_key="scen_a", domain="appworld", prompt="Sum paginated invoices A"),
            TaskSpec(task_id="t_pag_2", group_key="scen_a", domain="appworld", prompt="Sum paginated invoices B"),
            TaskSpec(task_id="t_reg_1", group_key="scen_b", domain="appworld", prompt="Close urgent reminder"),
        ]
        tracker = LongitudinalTracker()
        distiller = KnowledgeAndSkillDistiller()

        # Round 1: t_pag_1 fails (no pagination), sibling t_pag_2 passes, t_reg_1 passes
        r1_results = [
            TaskEvalResult(
                task_id="t_pag_1",
                domain="appworld",
                passed=False,
                score=0.33,
                total_tokens=400,
                turns=2,
                tool_calls=1,
                group_key="scen_a",
                verify_stdout='{"task_completed": true}',
            ),
            TaskEvalResult(
                task_id="t_pag_2",
                domain="appworld",
                passed=True,
                score=1.0,
                total_tokens=500,
                turns=2,
                tool_calls=2,
                group_key="scen_a",
                verify_stdout='{"task_completed": true}',
            ),
            TaskEvalResult(
                task_id="t_reg_1",
                domain="appworld",
                passed=True,
                score=1.0,
                total_tokens=450,
                turns=2,
                tool_calls=2,
                group_key="scen_b",
                verify_stdout='{"task_completed": true}',
            ),
        ]
        r1_trajs = {
            "t_pag_1": {
                "steps": [
                    {"tool": "bash", "command": "python3 aw.py \"apis.venmo.get_tx()\"", "output": "tx0"},
                    {"tool": "bash", "command": "python3 aw.py \"apis.supervisor.complete_task(answer='10')\"", "output": "[APPWORLD_STATUS: task_completed=true]"},
                ]
            },
            "t_pag_2": {
                "steps": [
                    {"tool": "bash", "command": "python3 aw.py \"apis.api_docs.show_api_doc('venmo','get_tx')\"", "output": "doc"},
                    {"tool": "bash", "command": "python3 aw.py \"page_index = 0\ncomplete_task(answer='30')\"", "output": "[APPWORLD_STATUS: task_completed=true]"},
                ]
            },
            "t_reg_1": {
                "steps": [
                    {"tool": "bash", "command": "python3 aw.py \"apis.supervisor.complete_task(answer='done')\"", "output": "[APPWORLD_STATUS: task_completed=true]"},
                ]
            },
        }
        tracker.record_round(
            round_idx=1,
            bundle_id="phi_0",
            bundle_digest="sha256:0",
            tasks=tasks,
            results=r1_results,
            trajectories_by_task=r1_trajs,
        )
        clusters_r1 = tracker.build_failure_clusters(1)
        self.assertEqual(len(clusters_r1), 1)
        self.assertEqual(clusters_r1[0].failure_mode, "incomplete_pagination_or_filter_logic")

        s1 = distiller.update_from_round(round_idx=1, tracker=tracker)
        self.assertEqual(s1["total_skills"], 3)
        pair_id = "pair_appworld_incomplete_pagination_or_filter_logic"
        self.assertEqual(distiller.experience_pairs[pair_id].evidence_tier, "sibling_contrast")

        # Round 2: t_pag_1 transitions fail_to_pass! t_pag_2 pass_to_pass (leaner tokens)! t_reg_1 regresses pass_to_fail!
        r2_results = [
            TaskEvalResult(
                task_id="t_pag_1",
                domain="appworld",
                passed=True,
                score=1.0,
                total_tokens=420,
                turns=2,
                tool_calls=2,
                group_key="scen_a",
                verify_stdout='{"task_completed": true}',
            ),
            TaskEvalResult(
                task_id="t_pag_2",
                domain="appworld",
                passed=True,
                score=1.0,
                total_tokens=380,
                turns=2,
                tool_calls=2,
                group_key="scen_a",
                verify_stdout='{"task_completed": true}',
            ),
            TaskEvalResult(
                task_id="t_reg_1",
                domain="appworld",
                passed=False,
                score=0.0,
                total_tokens=300,
                turns=1,
                tool_calls=1,
                group_key="scen_b",
                verify_stdout='{"task_completed": false}',
            ),
        ]
        r2_trajs = {
            "t_pag_1": {
                "steps": [
                    {"tool": "bash", "command": "python3 aw.py \"show_api_doc('venmo','get_tx')\"", "output": "doc"},
                    {"tool": "bash", "command": "python3 aw.py \"page_index = 0\"", "output": "all"},
                    {"tool": "bash", "command": "python3 aw.py \"complete_task(answer='30')\"", "output": "[APPWORLD_STATUS: task_completed=true]"},
                ]
            },
            "t_pag_2": r1_trajs["t_pag_2"],
            "t_reg_1": {
                "steps": [
                    {"tool": "bash", "command": "python3 aw.py \"apis.todoist.get_tasks()\"", "output": "[APPWORLD_STATUS: task_completed=false]"},
                ]
            },
        }
        tracker.record_round(
            round_idx=2,
            bundle_id="phi_1",
            bundle_digest="sha256:1",
            tasks=tasks,
            results=r2_results,
            trajectories_by_task=r2_trajs,
        )
        counts_r2 = tracker.transition_counts(2)
        self.assertEqual(counts_r2["fail_to_pass"], 1)
        self.assertEqual(counts_r2["pass_to_pass"], 1)
        self.assertEqual(counts_r2["pass_to_fail"], 1)

        distiller.update_from_round(round_idx=2, tracker=tracker)
        # Evidence tier upgraded from sibling_contrast -> cross_round_fail_to_pass!
        self.assertEqual(distiller.experience_pairs[pair_id].evidence_tier, "cross_round_fail_to_pass")
        self.assertGreaterEqual(distiller.experience_pairs[pair_id].verified_resolution_count, 1)

        # Atomic skill is marked c3_transferable=False, planning/functional are True, and anti_preconditions recorded
        atomic_skill = distiller.skills["skill_appworld_atomic_aw_repl_heredoc"]
        planning_skill = distiller.skills["skill_appworld_planning_decompose_verify_submit"]
        self.assertFalse(atomic_skill.c3_transferable)
        self.assertTrue(planning_skill.c3_transferable)
        self.assertGreaterEqual(len(planning_skill.anti_preconditions), 1)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            exported = distiller.export_offline_artifacts(tmp_path / "inline_kb")
            kb_data = json.loads(Path(exported["skills_kb_json"]).read_text(encoding="utf-8"))
            exp_data = json.loads(Path(exported["experience_bank_json"]).read_text(encoding="utf-8"))
            self.assertEqual(kb_data["mode"], "offline_export_only")
            self.assertEqual(kb_data["by_level"], {"planning": 1, "functional": 1, "atomic": 1})
            self.assertEqual(exp_data["mode"], "offline_export_only")
            self.assertGreaterEqual(exp_data["by_evidence_tier"].get("cross_round_fail_to_pass", 0), 1)

            # Also verify post-hoc offline trajectory archiving & replay (`TrajectoryArchiveStore` -> `distill_from_trajectory_dir`)
            store = TrajectoryArchiveStore(tmp_path / "trajectories")
            store.record_sweep(
                phase="stream",
                round_idx=1,
                candidate_id="phi_0",
                bundle_digest="sha256:0",
                layer_mode="H_base",
                tasks=tasks,
                summary=BundleEvalSummary(bundle_digest="sha256:0", label="r1", layer_mode="H_base", results=r1_results),
                trajectories_by_task=r1_trajs,
            )
            store.record_sweep(
                phase="stream",
                round_idx=2,
                candidate_id="phi_1",
                bundle_digest="sha256:1",
                layer_mode="C0+C1",
                tasks=tasks,
                summary=BundleEvalSummary(bundle_digest="sha256:1", label="r2", layer_mode="C0+C1", results=r2_results),
                trajectories_by_task=r2_trajs,
            )
            replayed_tracker = replay_longitudinal_tracker(tmp_path / "trajectories")
            self.assertEqual(replayed_tracker.transition_counts(2), {"fail_to_pass": 1, "pass_to_pass": 1, "pass_to_fail": 1})

            posthoc_res = distill_from_trajectory_dir(tmp_path / "trajectories", tmp_path / "posthoc_kb")
            self.assertEqual(posthoc_res["replayed_rounds"], 2)
            self.assertIn("round_01", posthoc_res["round_snapshots"])
            self.assertIn("round_02", posthoc_res["round_snapshots"])
            posthoc_exp = json.loads(Path(posthoc_res["artifacts"]["experience_bank_json"]).read_text(encoding="utf-8"))
            self.assertEqual(posthoc_exp["by_evidence_tier"], exp_data["by_evidence_tier"])

    def test_monotonic_holdout_gate_promotion_and_tie_break(self) -> None:
        gate = MonotonicHoldoutGate()

        def _entry(cid: str, scores: dict[str, float], tokens: int = 500) -> DualEvoArchiveEntry:
            res = [
                TaskEvalResult(task_id=k, domain="appworld", passed=(v >= 1.0), score=v, total_tokens=tokens)
                for k, v in scores.items()
            ]
            summ = BundleEvalSummary(bundle_digest=f"sha256:{cid}", label=cid, layer_mode="C0+C1", results=res)
            return DualEvoArchiveEntry(
                candidate_id=cid,
                round_idx=1,
                bundle_digest=f"sha256:{cid}",
                label=cid,
                layer_mode="C0+C1",
                origin_kind="cluster_mutation",
                parent_ids=[],
                parent_digests=[],
                target_clusters=[],
                mutated_components=["P"],
                step_mutated_components=["P"],
                rationale=cid,
                draft=BundleDraft(),
                pareto_summary=summ,
                instance_scores=summ.instance_score_map(),
            )

        base = _entry("base", {"p1": 1.0, "p2": 0.0, "p3": 0.0}, tokens=500)
        equal_slower = _entry("equal_slower", {"p1": 0.0, "p2": 1.0, "p3": 0.0}, tokens=550)
        equal_leaner = _entry("equal_leaner", {"p1": 0.0, "p2": 1.0, "p3": 0.0}, tokens=420)
        strictly_better = _entry("strictly_better", {"p1": 1.0, "p2": 1.0, "p3": 0.0}, tokens=600)

        gate.add(base)
        ok_slower, _ = gate.should_promote(equal_slower, base)
        self.assertFalse(ok_slower)

        ok_leaner, _ = gate.should_promote(equal_leaner, base)
        self.assertTrue(ok_leaner)
        gate.add(equal_leaner)

        ok_better, _ = gate.should_promote(strictly_better, equal_leaner)
        self.assertTrue(ok_better)
        gate.add(strictly_better)

        self.assertEqual(gate.best_entry().candidate_id, "strictly_better")


if __name__ == "__main__":
    unittest.main()
