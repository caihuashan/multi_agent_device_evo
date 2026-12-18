"""End-to-end integration tests for DualEvo across AppWorld, DBBench, and SWE-Gym on real `lily serve`."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from dual_evo.benchmarks import (
    SimulatedMultiBenchmarkAgentServer,
    open_mock_domain_suite,
)
from dual_evo.cli import _default_lily_repo
from dual_evo.distiller import distill_from_trajectory_dir
from dual_evo.engine import DualEvoConfig, DualEvoEngine
from dual_evo.lily_client import LilyServerProcess
from dual_evo.merge import compose_c0_c1_bundles
from dual_evo.proposer import RuleBasedClusterProposer
from dual_evo.types import BundleDraft, BundleEvalSummary, DualEvoArchiveEntry



class DualEvoRealLilyE2ETest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lily_repo = _default_lily_repo()
        cls._tmp_obj = tempfile.TemporaryDirectory(prefix="dualevo_e2e_suite_")
        cls.tmp_root = Path(cls._tmp_obj.name)
        cls.sim_llm = SimulatedMultiBenchmarkAgentServer()
        cls.sim_llm.__enter__()
        cls.lily_proc = LilyServerProcess(
            cls.lily_repo,
            lily_home=cls.tmp_root / "lily_home",
            config=cls.sim_llm.lily_config(),
        )
        cls.client = cls.lily_proc.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.lily_proc.stop()
        cls.sim_llm.__exit__(None, None, None)
        cls._tmp_obj.cleanup()

    def _assert_domain_dualevo_lifecycle(self, domain: str) -> None:
        out_dir = self.tmp_root / f"run_{domain}"
        with open_mock_domain_suite(
            domain=domain,
            client=self.client,
            work_dir=self.tmp_root / f"{domain}_work",
            executor_model=self.sim_llm.lily_model_ref,
            pareto_size=2,
            max_concurrency=2,
        ) as suite:
            engine = DualEvoEngine(
                client=self.client,
                evaluator=suite.evaluator,
                output_dir=out_dir,
                proposer=RuleBasedClusterProposer(),
            )
            report = engine.run(
                config=DualEvoConfig(
                    domain=domain,
                    layer_mode="C0+C1",
                    rounds=2,
                    proposals_per_round=3,
                    max_pareto_evals_per_round=3,
                    stream_concurrency=2,
                    pareto_concurrency=2,
                ),
                seed_draft=BundleDraft(model_hint=self.sim_llm.lily_model_ref),
                d_pareto=suite.d_pareto,
                d_stream=suite.d_stream,
                val_tasks=suite.val_tasks,
                test_tasks=suite.test_tasks,
            )

        if self.client.status().get("capabilities", {}).get("callView") is False:
            self.assertTrue(report.round_logs)
            self.assertTrue(all(r["call_view_available"] is False for r in report.round_logs))
        # Verify promotion against the live Pareto holdout.
        self.assertEqual(len(report.round_logs), 2)
        r1 = report.round_logs[0]
        r2 = report.round_logs[1]
        self.assertEqual(r1["mounted_base_before_round"], "phi_0_seed")
        self.assertNotEqual(r1["mounted_base_after_round"], "phi_0_seed")
        self.assertEqual(r2["mounted_base_before_round"], r1["mounted_base_after_round"])
        self.assertGreaterEqual(len(r1["failure_clusters"]), 1)

        # 2. Round 2 executed D_stream under mounted Phi^(1) and produced cross-round fail_to_pass transitions!
        self.assertGreaterEqual(r2["transition_counts"].get("fail_to_pass", 0), 1)
        self.assertGreater(
            report.final_mounted_entry.pareto_summary.mean_instance_score,
            report.seed_entry.pareto_summary.mean_instance_score,
        )
        assert report.final_val_summary is not None
        assert report.final_test_summary is not None
        self.assertEqual(report.final_val_summary.pass_rate, 1.0)
        self.assertEqual(report.final_test_summary.pass_rate, 1.0)

        # 3. Main C0/C1 loop ran decoupled from inline distiller (`distilled_artifacts == {}`) and persisted full raw trajectories
        self.assertEqual(report.distilled_artifacts, {})
        self.assertEqual(report.trajectory_archive["stream_files"], ["round_01_stream.jsonl", "round_02_stream.jsonl"])
        r1_stream_path = out_dir / "trajectories" / "round_01_stream.jsonl"
        self.assertTrue(r1_stream_path.is_file())
        first_row = json.loads(r1_stream_path.read_text(encoding="utf-8").splitlines()[0])
        self.assertIsInstance(first_row.get("raw_trajectory"), dict)

        # 4. Post-hoc offline C2/C3 database reconstruction directly from saved `trajectories/` (after suite teardown!)
        posthoc = distill_from_trajectory_dir(out_dir / "trajectories", out_dir / "posthoc_kb")
        self.assertEqual(posthoc["replayed_rounds"], 2)
        skills_kb = json.loads(Path(posthoc["artifacts"]["skills_kb_json"]).read_text(encoding="utf-8"))
        exp_bank = json.loads(Path(posthoc["artifacts"]["experience_bank_json"]).read_text(encoding="utf-8"))
        self.assertEqual(skills_kb["mode"], "offline_export_only")
        self.assertEqual(skills_kb["by_level"], {"planning": 1, "functional": 1, "atomic": 1})
        self.assertEqual(exp_bank["mode"], "offline_export_only")
        self.assertGreaterEqual(exp_bank["by_evidence_tier"].get("cross_round_fail_to_pass", 0), 1)

    def test_appworld_dualevo_and_c0_c1_orthogonal_compose(self) -> None:
        self._assert_domain_dualevo_lifecycle("appworld")

        # Also verify C0 × C1 orthogonal composition via POST /api/bundles/compose
        entries = self._get_archive_entries("appworld")
        c0_entries = [e for e in entries if set(e.mutated_components) <= {"P", "U", "S"} and e.mutated_components]
        c1_entries = [e for e in entries if set(e.mutated_components) <= {"F", "W"} and e.mutated_components]
        if c0_entries and c1_entries:
            comp_digest, _ = compose_c0_c1_bundles(
                self.client,
                c0_entry=c0_entries[0],
                c1_entry=c1_entries[0],
                label="e2e_aw_c0_x_c1",
            )
            self.assertTrue(comp_digest.startswith("sha256:"))

    def _get_archive_entries(self, domain: str) -> list[DualEvoArchiveEntry]:
        rep_path = self.tmp_root / f"run_{domain}" / "dualevo_report.json"
        data = json.loads(rep_path.read_text(encoding="utf-8"))
        out: list[DualEvoArchiveEntry] = []
        for item in data["archive_summary"]["entries"]:
            out.append(
                DualEvoArchiveEntry(
                    candidate_id=item["candidate_id"],
                    round_idx=item["round_idx"],
                    bundle_digest=item["bundle_digest"],
                    label=item["candidate_id"],
                    layer_mode=item["layer_mode"],
                    origin_kind=item["origin_kind"],
                    parent_ids=item["parent_ids"],
                    parent_digests=[],
                    target_clusters=[],
                    mutated_components=item["mutated_components"],
                    step_mutated_components=item["mutated_components"],
                    rationale="",
                    draft=BundleDraft(),
                    pareto_summary=BundleEvalSummary(
                        bundle_digest=item["bundle_digest"],
                        label=item["candidate_id"],
                        layer_mode=item["layer_mode"],
                        results=[],
                    ),
                )
            )
        return out

    def test_appworld_paired_arms_share_seed_and_retrieve_only_in_full_arm(self) -> None:
        frozen = self.tmp_root / "frozen_h0"
        BundleDraft().materialize(frozen, name="H0")
        digest = self.client.import_bundle(frozen)["digest"]
        for mode in ("C1-2", "C1-4"):
            out = self.tmp_root / mode
            with self.subTest(mode=mode), open_mock_domain_suite(
                domain="appworld", client=self.client, executor_model=self.sim_llm.lily_model_ref,
                work_dir=out / "work", pareto_size=2, max_concurrency=2,
            ) as suite:
                engine = DualEvoEngine(client=self.client, evaluator=suite.evaluator, output_dir=out)
                report = engine.run(
                    config=DualEvoConfig(domain="appworld", layer_mode=mode, rounds=1, proposals_per_round=2),
                    seed_draft=frozen, d_pareto=suite.d_pareto, d_stream=suite.d_stream,
                    val_tasks=suite.val_tasks, test_tasks=suite.test_tasks,
                )
                self.assertEqual(report.seed_entry.bundle_digest, digest)
                self.assertEqual((out / "memory_entries.json").exists(), mode == "C1-4")
                for sweep in report.trajectory_archive["sweeps"]:
                    if sweep["phase"] != "val":
                        continue
                    row = json.loads((out / "trajectories" / sweep["file"]).read_text().splitlines()[0])
                    contexts = [call["context"] for call in row["raw_trajectory"]["calls"]]
                    expect_memory = mode == "C1-4" and sweep["layer_mode"] != "H_base"
                    self.assertEqual("Retrieved structured experiences" in json.dumps(contexts), expect_memory)

    def test_dbbench_dualevo_e2e(self) -> None:
        self._assert_domain_dualevo_lifecycle("dbbench")

    def test_swe_gym_dualevo_e2e(self) -> None:
        self._assert_domain_dualevo_lifecycle("swe_gym")

    def test_c1_only_workflow_v2_execution_on_real_lily(self) -> None:
        """Verify pure C1 (`F` + `lily.workflow/v2` `workflow/workflow.ts`) executes cleanly in Lily's VM sandbox."""
        out_dir = self.tmp_root / "run_appworld_c1_only"
        with open_mock_domain_suite(
            domain="appworld",
            client=self.client,
            work_dir=self.tmp_root / "appworld_c1_work",
            executor_model=self.sim_llm.lily_model_ref,
            pareto_size=2,
            max_concurrency=2,
        ) as suite:
            engine = DualEvoEngine(
                client=self.client,
                evaluator=suite.evaluator,
                output_dir=out_dir,
                proposer=RuleBasedClusterProposer(),
            )
            report = engine.run(
                config=DualEvoConfig(
                    domain="appworld",
                    layer_mode="C1",
                    rounds=1,
                    proposals_per_round=2,
                    max_pareto_evals_per_round=2,
                    stream_concurrency=2,
                    pareto_concurrency=2,
                ),
                seed_draft=BundleDraft(model_hint=self.sim_llm.lily_model_ref),
                d_pareto=suite.d_pareto,
                d_stream=suite.d_stream,
                val_tasks=suite.val_tasks,
                test_tasks=suite.test_tasks,
            )
        self.assertNotEqual(report.final_mounted_entry.candidate_id, "phi_0_seed")
        self.assertIn("W", report.final_mounted_entry.mutated_components)
        self.assertGreater(
            report.final_mounted_entry.pareto_summary.pass_rate,
            report.seed_entry.pareto_summary.pass_rate,
        )
        self.assertTrue(
            any(r.final_workflow_state == "completed" for r in report.final_mounted_entry.pareto_summary.results),
            f"Expected VM workflow state 'completed' in pareto results, got {[r.final_workflow_state for r in report.final_mounted_entry.pareto_summary.results]}",
        )
        assert report.final_test_summary is not None
        self.assertGreaterEqual(report.final_test_summary.mean_instance_score, 0.5)
        self.assertEqual(report.final_test_summary.results[0].final_workflow_state, "completed")

    def test_multi_round_lily_memory_dream_hybrid_search_and_memory_guided_proposer(self) -> None:
        """Verify multi-round C0/C1 + native Lily C2/C3 Memory/Dream/Hybrid-Search + Memory-Guided Proposer co-evolution."""
        out_dir = self.tmp_root / "run_dbbench_lily_memory_coevo"
        bank_id = "coevo-shared-bank"
        with open_mock_domain_suite(
            domain="dbbench",
            client=self.client,
            work_dir=self.tmp_root / "dbbench_coevo_work",
            executor_model=self.sim_llm.lily_model_ref,
            pareto_size=2,
            max_concurrency=2,
        ) as suite:
            engine = DualEvoEngine(
                client=self.client,
                evaluator=suite.evaluator,
                output_dir=out_dir,
                proposer=RuleBasedClusterProposer(),
            )
            report = engine.run(
                config=DualEvoConfig(
                    domain="dbbench",
                    layer_mode="C0+C1",
                    rounds=2,
                    proposals_per_round=3,
                    max_pareto_evals_per_round=3,
                    stream_concurrency=2,
                    pareto_concurrency=2,
                    enable_lily_memory=True,
                    memory_bank_id=bank_id,
                    memory_selector="composite",
                    memory_transforms=("episode", "wiki", "insight"),
                    memory_layers=("episode", "wiki", "insight", "external"),
                    dream_after_ingest=True,
                    search_mode="hybrid",
                    domain_scope="same_domain",
                    search_top_k=4,
                    expose_memory_readonly_dir=True,
                    memory_guided_proposer=True,
                ),
                seed_draft=BundleDraft(model_hint=self.sim_llm.lily_model_ref),
                d_pareto=suite.d_pareto,
                d_stream=suite.d_stream,
                val_tasks=suite.val_tasks,
                test_tasks=suite.test_tasks,
            )

        assert report.memory_summary is not None
        self.assertTrue(report.memory_summary.get("enabled"))
        self.assertEqual(report.memory_summary.get("bank_id"), bank_id)
        self.assertEqual(len(report.round_logs), 2)
        self.assertTrue((out_dir / "memory_round_01.json").is_file())
        self.assertTrue((out_dir / "memory_round_02.json").is_file())
        self.assertTrue((out_dir / "memory_entries.json").is_file())

        # Both rounds ingested stream trajectories and supplied consolidated memory_summary to the proposer
        self.assertIn("memory_ingest", report.round_logs[0])
        self.assertIn("memory_summary", report.round_logs[0])
        self.assertIn("memory_ingest", report.round_logs[1])
        self.assertIn("memory_summary", report.round_logs[1])
        self.assertGreater(report.round_logs[1]["memory_summary"]["active_count"], 0)
        self.assertGreaterEqual(
            report.round_logs[1]["memory_ingest"]["sourceRunsScanned"],
            report.round_logs[0]["memory_ingest"]["sourceRunsScanned"] * 2,
        )

        entries = json.loads((out_dir / "memory_entries.json").read_text(encoding="utf-8"))
        self.assertIsInstance(entries, list)
        layers_present = {e["layer"] for e in entries if e.get("status") == "active"}
        self.assertIn("episode", layers_present)
        self.assertIn("wiki", layers_present)
        self.assertIn("insight", layers_present)
        # Round 2 fail -> pass transition produced verified entries and dreaming ran cleanly
        verified_entries = [e for e in entries if e.get("status") == "active" and e.get("verification") == "verified"]
        self.assertGreaterEqual(len(verified_entries), 1)

        # Verify dynamic hybrid retrieval injected <dynamic_memory> in val/test runs with strict task-ID leak exclusion
        val_sweeps = [
            s for s in report.trajectory_archive["sweeps"]
            if s["phase"] == "val" and s["layer_mode"] != "H_base"
        ]
        self.assertTrue(val_sweeps)
        val_rows = [
            json.loads(line)
            for line in (out_dir / "trajectories" / val_sweeps[0]["file"]).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertTrue(val_rows)
        injected_found = False
        for row in val_rows:
            tid = row["task"]["task_id"]
            calls_blob = json.dumps([c.get("context") for c in row["raw_trajectory"].get("calls", [])])
            if "Retrieved structured experiences" in calls_blob:
                injected_found = True
            # Confirm leak-free exclusion: directly query search_memory with excludeTaskIds=[tid]
            sr = self.client.search_memory(
                row["task"]["prompt"] or tid,
                policy={
                    "enabled": True,
                    "bankId": bank_id,
                    "layers": ["episode", "wiki", "insight"],
                    "internalMode": "hybrid",
                    "domainScope": "same_domain",
                    "domain": "dbbench",
                    "excludeTaskIds": [tid],
                    "topK": 4,
                },
            )
            self.assertGreaterEqual(len(sr.get("hits", [])), 1)
            for hit in sr.get("hits", []):
                src_tasks = hit.get("entry", {}).get("taskIds") or []
                self.assertNotIn(tid, src_tasks)
        self.assertTrue(injected_found)

        # Verify cross-domain C3 structural insight transfer from dbbench -> swe_gym
        cross_sr = self.client.search_memory(
            "inspect state and verify constraints before applying mutations",
            policy={
                "enabled": True,
                "bankId": bank_id,
                "layers": ["insight"],
                "internalMode": "hybrid",
                "domainScope": "cross_domain_only",
                "domain": "swe_gym",
                "topK": 3,
            },
        )
        self.assertGreaterEqual(len(cross_sr.get("hits", [])), 1)
        self.assertTrue(all(h["entry"]["layer"] == "insight" for h in cross_sr["hits"]))

    def test_all_evolution_harnesses_including_h0_ingested_without_val_test_leakage(self) -> None:
        """Verify 100% of train runs (H0 + stream + all specialists + orthogonal_merge) enter MemoryBank with 0 val/test leakage."""
        out_dir = self.tmp_root / "run_all_harnesses_ingested"
        bank_id = "all-harnesses-bank"
        with open_mock_domain_suite(
            domain="appworld",
            client=self.client,
            work_dir=self.tmp_root / "appworld_all_harnesses_work",
            executor_model=self.sim_llm.lily_model_ref,
            pareto_size=2,
            max_concurrency=2,
        ) as suite:
            engine = DualEvoEngine(
                client=self.client,
                evaluator=suite.evaluator,
                output_dir=out_dir,
                proposer=RuleBasedClusterProposer(),
            )
            report = engine.run(
                config=DualEvoConfig(
                    domain="appworld",
                    layer_mode="C0+C1",
                    rounds=1,
                    proposals_per_round=3,
                    max_pareto_evals_per_round=3,
                    stream_concurrency=2,
                    pareto_concurrency=2,
                    enable_lily_memory=True,
                    memory_bank_id=bank_id,
                ),
                seed_draft=BundleDraft(model_hint=self.sim_llm.lily_model_ref),
                d_pareto=suite.d_pareto,
                d_stream=suite.d_stream,
                val_tasks=suite.val_tasks,
                test_tasks=suite.test_tasks,
            )

        self.assertTrue((out_dir / "memory_round_00.json").is_file())
        self.assertTrue((out_dir / "memory_round_01.json").is_file())
        self.assertTrue((out_dir / "memory_entries.json").is_file())
        self.assertIn("post_pareto_memory_ingest", report.round_logs[0])

        # Collect 100% of recorded train sweeps (H0 pareto, stream, all specialists pareto, orthogonal_merge pareto)
        train_run_ids: set[str] = set()
        train_runs_by_task: dict[str, set[str]] = {}
        eval_run_ids: set[str] = set()
        candidate_ids_seen_in_train: set[str] = set()
        for sweep in report.trajectory_archive["sweeps"]:
            rows = [
                json.loads(line)
                for line in (out_dir / "trajectories" / sweep["file"]).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            rids = {r["eval_result"]["run_id"] for r in rows if r.get("eval_result", {}).get("run_id")}
            if sweep["phase"] in {"pareto", "stream"}:
                train_run_ids |= rids
                candidate_ids_seen_in_train.add(sweep["candidate_id"])
                for r in rows:
                    rid = r.get("eval_result", {}).get("run_id")
                    tid = r.get("task", {}).get("task_id")
                    if rid and tid:
                        train_runs_by_task.setdefault(tid, set()).add(rid)
            else:
                eval_run_ids |= rids

        self.assertIn("phi_0_seed", candidate_ids_seen_in_train)
        self.assertGreaterEqual(len(candidate_ids_seen_in_train), 3)
        self.assertGreater(len(eval_run_ids), 0)

        # Verify H0 snapshot (memory_round_00.json) captured H0 seed_pareto runs immediately after Step 0
        h0_entries = json.loads((out_dir / "memory_round_00.json").read_text(encoding="utf-8"))
        h0_traj_run_ids = {
            rid
            for e in h0_entries
            if e.get("layer") == "trajectory" and e.get("status") == "active"
            for rid in (e.get("sourceRunIds") or [])
        }
        seed_pareto_run_ids = {r.run_id for r in report.seed_entry.pareto_summary.results if r.run_id}
        self.assertEqual(h0_traj_run_ids, seed_pareto_run_ids)

        # Verify final MemoryBank has 100% of train_run_ids in active `trajectory` entries and 0 val/test leakage
        final_entries = json.loads((out_dir / "memory_entries.json").read_text(encoding="utf-8"))
        traj_entries = [e for e in final_entries if e.get("layer") == "trajectory" and e.get("status") == "active"]
        ingested_traj_run_ids = {rid for e in traj_entries for rid in (e.get("sourceRunIds") or [])}
        all_bank_run_ids = {rid for e in final_entries for rid in (e.get("sourceRunIds") or [])}

        self.assertEqual(ingested_traj_run_ids, train_run_ids)
        self.assertEqual(len(all_bank_run_ids & eval_run_ids), 0)

        # Verify distilled higher layers (`episode`, `wiki`, `insight`) also exist and include verified rules
        active_non_traj = [e for e in final_entries if e.get("status") == "active" and e.get("layer") != "trajectory"]
        self.assertEqual({e["layer"] for e in active_non_traj}, {"episode", "wiki", "insight"})
        self.assertTrue(any(e.get("verification") == "verified" for e in active_non_traj))

        # Verify Layer-2 `episode` entries are keyed 1-to-1 by training `task_id` and updated in place across H0 + evolved harnesses
        h0_ep_by_task = {
            e["taskIds"][0]: e
            for e in h0_entries
            if e.get("layer") == "episode" and e.get("status") == "active" and len(e.get("taskIds") or []) == 1
        }
        all_episode_entries = [e for e in final_entries if e.get("layer") == "episode"]
        active_episodes = [e for e in all_episode_entries if e.get("status") == "active"]
        # Zero superseded duplicate fragments generated for the same task_id
        self.assertEqual(len(all_episode_entries), len(train_runs_by_task))
        ep_by_task: dict[str, dict] = {}
        for ep in active_episodes:
            for tid in ep.get("taskIds") or []:
                self.assertNotIn(tid, ep_by_task, f"Duplicate active episode found for task_id={tid}")
                ep_by_task[tid] = ep
        self.assertEqual(set(ep_by_task.keys()), set(train_runs_by_task.keys()))

        for tid, expected_rids in train_runs_by_task.items():
            ep = ep_by_task[tid]
            self.assertEqual(set(ep.get("sourceRunIds") or []), expected_rids)
            self.assertTrue(bool(ep.get("goal")))
            self.assertTrue(bool(ep.get("attemptOutcome")))
            self.assertTrue(len(ep.get("verifiedRulesOrWorkflow") or []) >= 1)
            if tid in h0_ep_by_task:
                # Same canonical Episode ID evolved in place from Round 0 (H0) through Round 1 specialists & merge
                self.assertEqual(ep["id"], h0_ep_by_task[tid]["id"])
                self.assertGreater(len(ep["sourceRunIds"]), len(h0_ep_by_task[tid]["sourceRunIds"]))


if __name__ == "__main__":
    unittest.main()
