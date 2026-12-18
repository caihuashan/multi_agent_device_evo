"""Unit & real `lily serve` E2E tests for DualEvo orthogonal repair directions and `merge` vs `routed_pool` modes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from dual_evo.benchmarks import (
    SimulatedMultiBenchmarkAgentServer,
    SimulatedRouterModelServer,
    build_appworld_tasks,
    open_mock_domain_suite,
)
from dual_evo.benchmarks.mock_suites import _pick_id_for_bucket
from dual_evo.cli import build_parser
from dual_evo.distiller import distill_from_trajectory_dir
from dual_evo.engine import DualEvoConfig, DualEvoEngine, evaluate_saved_pool_with_router
from dual_evo.lily_client import LilyServerProcess
from dual_evo.longitudinal import LongitudinalTracker
from dual_evo.proposer import RuleBasedClusterProposer
from dual_evo.router_pool import DualEvoSiblingPool, build_dualevo_router
from dual_evo.cli import _default_lily_repo
from dual_evo.validators import validate_bundle_draft
from dual_evo.types import (
    BundleDraft,
    BundleEvalSummary,
    DualEvoArchiveEntry,
    TaskEvalResult,
    TaskSpec,
)



class OrthogonalPartitionAndProposerUnitTests(unittest.TestCase):
    def _build_synthetic_tracker(self, domain: str) -> tuple[LongitudinalTracker, dict[str, object]]:
        tracker = LongitudinalTracker()
        tasks = [
            TaskSpec(task_id=f"{domain}_t1", prompt="venmo pagination sam.lee@example.com", workspace_dir=Path("."), domain=domain, group_key="g1"),
            TaskSpec(task_id=f"{domain}_t2", prompt="todoist close p1 ticket", workspace_dir=Path("."), domain=domain, group_key="g2"),
            TaskSpec(task_id=f"{domain}_t3", prompt="schema parameter error", workspace_dir=Path("."), domain=domain, group_key="g1"),
            TaskSpec(task_id=f"{domain}_t4", prompt="huge stdout log dump", workspace_dir=Path("."), domain=domain, group_key="g3"),
            TaskSpec(task_id=f"{domain}_t5", prompt="spotify focus jazz page 1", workspace_dir=Path("."), domain=domain, group_key="g4"),
        ]
        results = [
            TaskEvalResult(task_id=f"{domain}_t1", run_id="r1", session_id="s1", bundle_digest="b0", passed=False, score=0.4, verify_exit_code=1, verify_stdout='{"task_completed": true, "answer_committed": true}', verify_stderr="", input_tokens=200, output_tokens=50, total_tokens=250, turns=2, tool_calls=2, workflow_rejections=0, final_workflow_state="discover", elapsed_ms=10, group_key="g1", domain=domain),
            TaskEvalResult(task_id=f"{domain}_t2", run_id="r2", session_id="s2", bundle_digest="b0", passed=False, score=0.0, verify_exit_code=1, verify_stdout='{"task_completed": false, "answer_committed": false}', verify_stderr="not committed", input_tokens=200, output_tokens=50, total_tokens=250, turns=2, tool_calls=2, workflow_rejections=1, final_workflow_state="execute", elapsed_ms=10, group_key="g2", domain=domain),
            TaskEvalResult(task_id=f"{domain}_t3", run_id="r3", session_id="s3", bundle_digest="b0", passed=False, score=0.0, verify_exit_code=1, verify_stdout='{"task_completed": true, "answer_committed": true}', verify_stderr="SyntaxError: invalid syntax", input_tokens=200, output_tokens=50, total_tokens=250, turns=3, tool_calls=3, workflow_rejections=0, final_workflow_state="execute", elapsed_ms=10, group_key="g1", domain=domain),
            TaskEvalResult(task_id=f"{domain}_t4", run_id="r4", session_id="s4", bundle_digest="b0", passed=False, score=0.0, verify_exit_code=1, verify_stdout="x" * 9000, verify_stderr="context token overflow", error="run timed out", input_tokens=16000, output_tokens=400, total_tokens=16400, turns=6, tool_calls=6, workflow_rejections=0, final_workflow_state="discover", elapsed_ms=10, group_key="g3", domain=domain),
            TaskEvalResult(task_id=f"{domain}_t5", run_id="r5", session_id="s5", bundle_digest="b0", passed=True, score=1.0, verify_exit_code=0, verify_stdout="ok", verify_stderr="", input_tokens=180, output_tokens=40, total_tokens=220, turns=3, tool_calls=3, workflow_rejections=0, final_workflow_state="submit", elapsed_ms=10, group_key="g4", domain=domain),
        ]
        trajs = {
            f"{domain}_t1": {
                "toolExecutions": [
                    {"toolName": "edit", "args": {"path": "mod.py"}, "isError": False, "output": "edited"},
                    {"toolName": "bash", "args": {"command": "pytest -q"}, "isError": False, "output": "1 failed"},
                    {"toolName": "bash", "args": {"command": "python3 db.py --commit '10' && complete_task(answer='10')"}, "isError": False, "output": "ok"},
                ]
            },
            f"{domain}_t2": {
                "toolExecutions": [
                    {"toolName": "bash", "args": {"command": "ls -la"}, "isError": False, "output": "listed"},
                ]
            },
            f"{domain}_t3": {
                "toolExecutions": [
                    {"toolName": "edit", "args": {"path": "mod.py"}, "isError": False, "output": "edited"},
                    {"toolName": "bash", "args": {"command": "python3 api.py --page_index 0"}, "isError": False, "output": "items"},
                    {"toolName": "bash", "args": {"command": "pytest -q"}, "isError": True, "output": "SQL Execution Error: SyntaxError:"},
                    {"toolName": "bash", "args": {"command": "python3 db.py --commit 'err' && complete_task(answer='err')"}, "isError": True, "output": "SQL Execution Error: SyntaxError:"},
                ]
            },
            f"{domain}_t4": {
                "toolExecutions": [
                    {"toolName": "bash", "args": {"command": "cat giant.log"}, "isError": False, "output": "z" * 12000},
                ]
            },
            f"{domain}_t5": {
                "toolExecutions": [
                    {"toolName": "bash", "args": {"command": "complete_task(answer='X')"}, "isError": False, "output": "done"},
                ]
            },
        }
        recs, _ = tracker.record_round(
            round_idx=1,
            bundle_id="phi_0_seed",
            bundle_digest="b0",
            tasks=tasks,
            results=results,
            trajectories_by_task=trajs,
        )
        return tracker, recs

    def test_strict_task_disjoint_partition_and_tail_folding(self) -> None:
        tracker, recs = self._build_synthetic_tracker("appworld")
        clusters = tracker.build_failure_clusters(1)
        failed_ids = {tid for tid, r in recs.items() if not r.passed}
        self.assertEqual(len(failed_ids), 4)

        for max_dirs in (4, 2, 1):
            directions = tracker.build_orthogonal_directions(
                1,
                clusters=clusters,
                parent_candidate_id="phi_0_seed",
                max_directions=max_dirs,
            )
            self.assertLessEqual(len(directions), max_dirs)
            seen: set[str] = set()
            for d in directions:
                d_set = set(d.task_ids)
                self.assertTrue(seen.isdisjoint(d_set), f"Overlap detected in directions: {directions}")
                seen |= d_set
            self.assertEqual(seen, failed_ids, "Orthogonal directions must cover 100% of failed D_stream tasks")

    def test_full_component_directional_proposals_across_all_domains_and_layers(self) -> None:
        proposer = RuleBasedClusterProposer()
        seed = BundleDraft(model_hint="sim/mock")
        dummy_summary = BundleEvalSummary(bundle_digest="b0", label="seed", layer_mode="H_base", results=[])
        parent_entry = DualEvoArchiveEntry(
            candidate_id="phi_0_seed",
            round_idx=0,
            bundle_digest="b0",
            label="seed",
            layer_mode="H_base",
            origin_kind="seed",
            parent_ids=[],
            parent_digests=[],
            target_clusters=[],
            mutated_components=[],
            step_mutated_components=[],
            rationale="seed",
            draft=seed.clone(),
            pareto_summary=dummy_summary,
            instance_scores={},
        )
        for domain in ("appworld", "dbbench", "swe_gym"):
            tracker, recs = self._build_synthetic_tracker(domain)
            clusters = tracker.build_failure_clusters(1)
            directions = tracker.build_orthogonal_directions(1, clusters=clusters, max_directions=4)
            self.assertGreaterEqual(len(directions), 3)

            for layer_mode, allowed_set in (
                ("C0", {"P", "U", "S"}),
                ("C1", {"F", "W"}),
                ("C0+C1", {"P", "U", "S", "F", "W"}),
            ):
                props = proposer.propose_candidates(
                    round_idx=1,
                    domain=domain,
                    layer_mode=layer_mode,  # type: ignore[arg-type]
                    seed_draft=seed,
                    parent_entry=parent_entry,
                    clusters=clusters,
                    regressions=[],
                    records_by_task=recs,  # type: ignore[arg-type]
                    max_proposals=4,
                    directions=directions,
                )
                self.assertEqual(len(props), len(directions))
                for prop in props:
                    self.assertEqual(prop.origin_kind, "directional_mutation")
                    self.assertIsNotNone(prop.direction_id)
                    self.assertIsNotNone(prop.archetype)
                    self.assertTrue(set(prop.step_mutated_components).issubset(allowed_set))
                    if layer_mode == "C0+C1":
                        # Verify full C0=(P,U,S) + C1=(F,W) coverage
                        self.assertEqual(set(prop.step_mutated_components), {"P", "U", "S", "F", "W"})
                    errs = validate_bundle_draft(
                        prop.draft,
                        parent=seed,
                        layer_mode=layer_mode,  # type: ignore[arg-type]
                        domain=domain,
                    )
                    self.assertEqual(errs, [], f"Static validation failed for {domain}/{layer_mode}/{prop.archetype}: {errs}")

    def test_cli_parses_consolidation_mode_and_reroute_flags(self) -> None:
        parser = build_parser()
        evo_args = parser.parse_args(
            [
                "evolve",
                "--domain",
                "dbbench",
                "--consolidation-mode",
                "routed_pool",
                "--max-pool-size",
                "6",
                "--runs-per-task",
                "3",
                "--router-model",
                "claude-sonnet-4.5,gpt-4.1",
                "--output-dir",
                "/tmp/dualevo_cli_test",
                "--mock",
            ]
        )
        self.assertEqual(evo_args.consolidation_mode, "routed_pool")
        self.assertEqual(evo_args.max_pool_size, 6)
        self.assertEqual(evo_args.runs_per_task, 3)
        self.assertEqual(evo_args.router_model, "claude-sonnet-4.5,gpt-4.1")

        reroute_args = parser.parse_args(
            [
                "reroute",
                "--pool-dir",
                "/tmp/dualevo_cli_test/pool",
                "--domain",
                "dbbench",
                "--runs-per-task",
                "3",
                "--rule-based-router",
                "--output-dir",
                "/tmp/dualevo_reroute_out",
                "--mock",
            ]
        )
        self.assertEqual(reroute_args.command, "reroute")
        self.assertEqual(reroute_args.runs_per_task, 3)
        self.assertTrue(reroute_args.rule_based_router)


class DualEvoMergeVsRoutedPoolLilyE2ETests(unittest.TestCase):
    def test_merge_vs_routed_pool_under_interference_and_reroute_on_real_lily(self) -> None:
        """Verifies both consolidation modes on real `lily serve`:
        1. Under prompt interference (`penalize_merged_prompts=True`), `merge` mode's `MonotonicHoldoutGate`
           rejects the degraded `r1_orthogonal_merge` and safely falls back to the single best specialist (`0.5`).
        2. On the exact same interfering agent, `routed_pool` mode + independent HTTP `SimulatedRouterModelServer`
           retains both specialists cleanly in `DualEvoSiblingPool` and routes per-task `H_rank1(x)` to hit `1.0`
           (`Pass@3 = 1.0`, `Avg@3 = 1.0`), plus supports zero-re-evolution `evaluate_saved_pool_with_router`
           and post-hoc C2/C3 `distill_from_trajectory_dir`.
        """
        lily_repo = _default_lily_repo()
        with tempfile.TemporaryDirectory(prefix="dualevo_dual_modes_e2e_") as tmp:
            root = Path(tmp)
            with SimulatedMultiBenchmarkAgentServer(penalize_merged_prompts=True) as sim_exec:
                with SimulatedRouterModelServer() as sim_router_srv:
                    with LilyServerProcess(
                        lily_repo,
                        lily_home=root / "lily_home",
                        config=sim_exec.lily_config(),
                    ) as client:
                        seed_draft = BundleDraft(model_hint=sim_exec.lily_model_ref)

                        # Balanced 2-task held-out test set covering both orthogonal failure archetypes (bucket 1 + bucket 2)
                        balanced_test_ids = [
                            _pick_id_for_bucket("awtest_pag_", 1),
                            _pick_id_for_bucket("awtest_sub_", 2),
                        ]

                        # --- Mode 1: `merge` under interference -> verifies automatic specialist fallback ---
                        with open_mock_domain_suite(
                            domain="appworld",
                            client=client,
                            work_dir=root / "appworld_merge_work",
                            executor_model=sim_exec.lily_model_ref,
                            pareto_size=2,
                            max_concurrency=2,
                        ) as suite_merge:
                            merge_test_tasks = build_appworld_tasks(
                                balanced_test_ids,
                                split="test",
                                workspace_seed_dir=root / "appworld_merge_test_ws",
                            )
                            eng_merge = DualEvoEngine(
                                client=client,
                                evaluator=suite_merge.evaluator,
                                output_dir=root / "out_merge_interference",
                                proposer=RuleBasedClusterProposer(),
                            )
                            rep_merge = eng_merge.run(
                                config=DualEvoConfig(
                                    domain="appworld",
                                    layer_mode="C0+C1",
                                    consolidation_mode="merge",
                                    rounds=1,
                                    stream_concurrency=2,
                                    pareto_concurrency=2,
                                ),
                                seed_draft=seed_draft,
                                d_pareto=suite_merge.d_pareto,
                                d_stream=suite_merge.d_stream,
                                val_tasks=suite_merge.val_tasks,
                                test_tasks=merge_test_tasks,
                            )
                            r1_log = rep_merge.round_logs[0]
                            self.assertTrue(r1_log["orthogonal_partition_check"]["pairwise_disjoint"])
                            self.assertTrue(r1_log["orthogonal_partition_check"]["complete_coverage"])
                            self.assertIsNotNone(r1_log["merge_audit"])
                            self.assertEqual(
                                r1_log["merge_audit"]["status"],
                                "rejected_interference_fallback",
                            )
                            # Seed was 0.0; fallback specialist achieves 0.50 (no collapse to 0.0!)
                            assert rep_merge.seed_test_summary is not None
                            assert rep_merge.final_test_summary is not None
                            self.assertEqual(rep_merge.seed_test_summary.pass_rate, 0.0)
                            self.assertAlmostEqual(rep_merge.final_test_summary.pass_rate, 0.5, places=4)

                        # --- Mode 2: `routed_pool` with decoupled HTTP `RouterModel` -> hits 1.0 (`Pass@3` & `Avg@3`) ---
                        router, router_info = build_dualevo_router(
                            rule_based_only=False,
                            router_models=[
                                "sim-router-voter-a",
                                "sim-router-voter-b",
                                "sim-router-voter-c",
                                "sim-router-voter-d",
                            ],
                            router_base_url=sim_router_srv.base_url,
                            router_api_key="sim-router-key",
                        )
                        with open_mock_domain_suite(
                            domain="appworld",
                            client=client,
                            work_dir=root / "appworld_pool_work",
                            executor_model=sim_exec.lily_model_ref,
                            pareto_size=2,
                            max_concurrency=2,
                        ) as suite_pool:
                            pool_test_tasks = build_appworld_tasks(
                                balanced_test_ids,
                                split="test",
                                workspace_seed_dir=root / "appworld_pool_test_ws",
                            )
                            pool_out_dir = root / "out_routed_pool"
                            eng_pool = DualEvoEngine(
                                client=client,
                                evaluator=suite_pool.evaluator,
                                output_dir=pool_out_dir,
                                proposer=RuleBasedClusterProposer(),
                                router=router,
                                router_info=router_info,
                            )
                            rep_pool = eng_pool.run(
                                config=DualEvoConfig(
                                    domain="appworld",
                                    layer_mode="C0+C1",
                                    consolidation_mode="routed_pool",
                                    rounds=2,
                                    max_pool_size=6,
                                    runs_per_task=3,
                                    stream_concurrency=2,
                                    pareto_concurrency=2,
                                ),
                                seed_draft=seed_draft,
                                d_pareto=suite_pool.d_pareto,
                                d_stream=suite_pool.d_stream,
                                val_tasks=suite_pool.val_tasks,
                                test_tasks=pool_test_tasks,
                            )
                            # Verify independent RouterModel server actually received HTTP routing requests!
                            self.assertGreater(len(sim_router_srv.router_calls), 0)
                            # Round 2 stream was routed per-task by the sibling pool
                            self.assertTrue(rep_pool.round_logs[1]["stream_routed_by_pool"])
                            self.assertEqual(rep_pool.round_logs[1]["stream_summary"]["pass_rate"], 1.0)

                            assert rep_pool.final_val_summary is not None
                            assert rep_pool.final_test_summary is not None
                            self.assertEqual(rep_pool.final_val_summary.pass_rate, 1.0)
                            self.assertEqual(rep_pool.final_test_summary.pass_rate, 1.0)
                            self.assertEqual(rep_pool.final_test_summary.pass_at_k, 1.0)
                            self.assertEqual(rep_pool.final_test_summary.avg_at_k, 1.0)
                            self.assertEqual(rep_pool.final_test_summary.runs_per_task, 3)

                            # Verify multiple distinct specialists were routed across the test split
                            routed_dist = rep_pool.final_test_summary.routed_distribution()
                            self.assertGreaterEqual(len(routed_dist), 2)

                            # Verify pool persistence & zero-re-evolution `evaluate_saved_pool_with_router`
                            saved_pool_dir = pool_out_dir / "pool"
                            self.assertTrue((saved_pool_dir / "pool_manifest.json").is_file())
                            loaded_pool = DualEvoSiblingPool.load(saved_pool_dir)
                            self.assertGreaterEqual(len(loaded_pool.active_entries), 2)

                            alt_router, alt_info = build_dualevo_router(rule_based_only=True)
                            reroute_res = evaluate_saved_pool_with_router(
                                pool_dir=saved_pool_dir,
                                client=client,
                                evaluator=suite_pool.evaluator,
                                router=alt_router,
                                router_info=alt_info,
                                val_tasks=suite_pool.val_tasks,
                                test_tasks=pool_test_tasks,
                                runs_per_task=2,
                                output_dir=root / "out_reroute",
                            )
                            self.assertEqual(reroute_res["test"]["pass_at_k"], 1.0)
                            self.assertEqual(reroute_res["test"]["avg_at_k"], 1.0)

                            # Verify post-hoc C2/C3 distillation works seamlessly over routed_pool trajectories
                            distill_summary = distill_from_trajectory_dir(
                                pool_out_dir / "trajectories",
                                root / "posthoc_routed_kb",
                            )
                            self.assertGreaterEqual(distill_summary["replayed_rounds"], 2)

                        # --- Mode 3: `routed_pool` across `dbbench` and `swe_gym` on real `lily serve` ---
                        for other_domain in ("dbbench", "swe_gym"):
                            with open_mock_domain_suite(
                                domain=other_domain,
                                client=client,
                                work_dir=root / f"{other_domain}_pool_work",
                                executor_model=sim_exec.lily_model_ref,
                                pareto_size=2,
                                max_concurrency=2,
                            ) as suite_other:
                                eng_other = DualEvoEngine(
                                    client=client,
                                    evaluator=suite_other.evaluator,
                                    output_dir=root / f"out_pool_{other_domain}",
                                    proposer=RuleBasedClusterProposer(),
                                    router=router,
                                    router_info=router_info,
                                )
                                rep_other = eng_other.run(
                                    config=DualEvoConfig(
                                        domain=other_domain,
                                        layer_mode="C0+C1",
                                        consolidation_mode="routed_pool",
                                        rounds=1,
                                        max_pool_size=6,
                                        stream_concurrency=2,
                                        pareto_concurrency=2,
                                    ),
                                    seed_draft=seed_draft,
                                    d_pareto=suite_other.d_pareto,
                                    d_stream=suite_other.d_stream,
                                    val_tasks=suite_other.val_tasks,
                                    test_tasks=suite_other.test_tasks,
                                )
                                assert rep_other.final_test_summary is not None
                                self.assertEqual(
                                    rep_other.final_test_summary.pass_rate,
                                    1.0,
                                    f"Expected 1.0 routed_pool pass rate on {other_domain}",
                                )


if __name__ == "__main__":
    unittest.main()
