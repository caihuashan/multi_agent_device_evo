import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from dual_evo import contrast


def episode(task, group, passed, run):
    raw = {
        "calls": [{"callId": "decision", "response": {"content": [{"type": "toolCall", "id": "tool"}]}}],
        "tools": [
            {
                "toolCallId": "tool",
                "args": {"command": "apis.store.list_items()"},
                "raw": {"output": "field missing" if not passed else "result returned"},
            }
        ],
    }
    return contrast.trace(task, group, run, passed, raw)


class ContrastTest(unittest.TestCase):
    def test_training_requirements_exclude_oracle(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "experiments/outputs/e/tasks/t/evaluation/report.md"
            report.parent.mkdir(parents=True)
            report.write_text(">> Failed Requirement\nassert answers match.\nAssertionError: SECRET_ORACLE")
            receipt = json.dumps({"task_id": "t", "experiment_name": "e"})
            self.assertEqual(contrast.training_checks(tmp, "t", receipt),
                             [{"status": "Failed", "requirement": "assert answers match."}])
            self.assertEqual(contrast.training_checks(tmp, "different", receipt), [])

    def test_pair_scope_and_quotes(self):
        f = episode("t1", "g", False, "f")
        p = episode("t1", "g", True, "p")
        sibling = episode("t2", "g", True, "sibling")
        other = episode("t3", "other", True, "other")
        self.assertEqual(contrast.select_pairs([f, sibling, other], [p], 2), [(f, p)])
        response = dict(
            failed_step=1,
            passed_step=1,
            failed_quote="field missing",
            passed_quote="result returned",
            diagnosis="different result",
            rule="Check the required field before sending a query.",
        )
        evidence = contrast.grounded_edit(response, f, p, "")
        self.assertEqual(evidence["failed"]["call"], "decision")
        self.assertIsNone(contrast.grounded_edit(dict(response, passed_quote="never observed"), f, p, ""))
        self.assertIsNone(contrast.grounded_edit(dict(response, passed_step=2), f, p, ""))

    def test_reviewer_can_reject_a_correctly_quoted_edit(self):
        f, p = episode("t1", "g", False, "f"), episode("t1", "g", True, "p")
        diagnosis = dict(failed_step=1, passed_step=1, failed_quote="field missing",
                         passed_quote="result returned", diagnosis="query issue",
                         rule="Check the required field before sending a query.")
        parent = SimpleNamespace(draft=SimpleNamespace(attached_prompt=""))
        with patch.object(contrast, "diagnose", side_effect=[diagnosis, {"supported": False, "reason": "recovered"}]):
            proposals, audit = contrast.propose(None, [f], [p], parent, None, 2, 1)
        self.assertFalse(proposals)
        self.assertEqual(audit[0]["status"], "review_rejected")

    def test_render_requires_both_calls(self):
        proposal = SimpleNamespace(
            proposal_id="c",
            bundle_digest="new",
            parent_digest="base",
            evidence=dict(rule="new rule", failed=dict(run="f", call="f1"), passed=dict(run="p", call="p1")),
        )
        proposal.draft = SimpleNamespace(attached_prompt="new rule")
        score = contrast.screen(
            None, proposal, parent_draft=SimpleNamespace(attached_prompt="base"),
            trajectories_by_run_id={"f": {"calls": [{"callId": "f1", "context": {"systemPrompt": "base"}}]}},
        )
        self.assertEqual(score.calls_inspected, 1)
        self.assertEqual(score.composite_score, 0)

    def test_local_counterfactual_prescreener_and_replay_c0_without_call_view(self):
        from dual_evo.cli import build_parser
        from dual_evo.engine import DualEvoEngine
        from dual_evo.prescreener import CounterfactualPrescreener
        from dual_evo.proposer import RuleBasedClusterProposer, format_memory_guidance_section
        from dual_evo.types import BundleDraft, CandidateProposal, FailureCluster, SkillDraft

        seed_draft = BundleDraft(attached_prompt="Base instructions.")
        cand_draft = seed_draft.clone()
        cand_draft.attached_prompt = "Base instructions.\n\nAlways run --describe before UPDATE."
        cand_draft.skills["sql-guard"] = SkillDraft(
            name="sql-guard",
            description="Verify table columns before mutating rows.",
            body_markdown="# SQL Guard\nRun --describe before UPDATE/DELETE.",
        )
        cand_draft.processor = {
            "format": "lily.processor/v1",
            "tools": {
                "bash": [
                    {
                        "when": {"outputBytesGt": 120},
                        "steps": [{"op": "headTail", "head": 2, "tail": 1}],
                    }
                ]
            },
        }

        long_obs = "\n".join(f"line_{i}: " + ("X" * 40) for i in range(25))
        trajectories = {
            "run_fail_1": {
                "calls": [
                    {
                        "callId": "call_01",
                        "context": {
                            "systemPrompt": "Base instructions.",
                            "tools": [{"name": "bash", "description": "Run shell command"}],
                            "messages": [
                                {"role": "user", "content": "Update user email"},
                                {"role": "toolResult", "content": long_obs},
                            ],
                        },
                    }
                ],
                "tools": [{"name": "bash", "raw": {"output": long_obs}}],
            }
        }
        proposal = CandidateProposal(
            proposal_id="cand_local_01",
            rationale="Add SQL guard + observation compaction",
            layer_mode="C0+C1",
            target_clusters=["cluster_sql"],
            parent_candidate_ids=["phi_0_seed"],
            parent_digest="sha256:base",
            bundle_digest="sha256:cand",
            mutated_components=["P", "S", "F"],
            step_mutated_components=["P", "S", "F"],
            draft=cand_draft,
        )
        cluster = FailureCluster(
            cluster_id="cluster_sql",
            failure_mode="sql_schema_or_quoting_error",
            domain="dbbench",
            count=1,
            fraction_of_stream=0.5,
            task_ids=["t_sql_1"],
            group_keys=["g_sql"],
            transition_counts={"persistent_fail": 1},
            representative_task_ids=["t_sql_1"],
            representative_run_ids=["run_fail_1"],
            symptom_summary="Unknown column error before DESCRIBE",
            suggested_components=["P", "S", "F"],
        )
        prescreener = CounterfactualPrescreener(None)
        prescreen_score = prescreener.score_proposal(
            proposal,
            trajectories_by_run_id=trajectories,
            clusters=[cluster],
            parent_draft=seed_draft,
        )
        self.assertEqual(prescreen_score.calls_inspected, 1)
        self.assertEqual(prescreen_score.rerendered_observations, 1)
        self.assertEqual(prescreen_score.critical_step_alignment, 1.0)
        self.assertGreater(prescreen_score.composite_score, 0.5)

        mem_ctx = DualEvoEngine._summarize_memory_entries(
            "dbbench-stream",
            [
                {
                    "id": "mem_v1",
                    "layer": "insight",
                    "status": "active",
                    "verification": "verified",
                    "confidence": 0.92,
                    "title": "Schema-first inspection before state mutation",
                    "summary": "Inspect schema/state read-only before issuing mutating calls.",
                    "whenToApply": "Stateful SQL and REST tasks",
                    "taskIds": ["t1", "t2"],
                    "selectorKind": "cross_round_contrast",
                },
                {
                    "id": "mem_h1",
                    "layer": "episode",
                    "status": "active",
                    "verification": "hypothesis",
                    "confidence": 0.65,
                    "title": "Handle NULL aggregation edge case",
                    "summary": "COALESCE nullable SUM results to 0 when rows are empty.",
                    "taskIds": ["t3"],
                    "selectorKind": "failed_only",
                },
            ],
        )
        self.assertEqual(len(mem_ctx["promotion_candidates"]), 1)
        self.assertEqual(len(mem_ctx["unresolved_hypotheses"]), 1)

        multi_bench_entries = [
            {
                "id": "wiki_gdpval_1",
                "slug": "gdpval-sheets",
                "layer": "wiki",
                "domain": "gdpval",
                "sourceDomains": ["gdpval"],
                "status": "active",
                "verification": "verified",
                "title": "GDPval multi-sheet workbook check",
                "summary": "Enumerate all sheets before aggregation.",
                "taskIds": ["g1", "g2"],
            },
            {
                "id": "wiki_osworld_1",
                "slug": "osworld-dialog",
                "layer": "wiki",
                "domain": "osworld",
                "sourceDomains": ["osworld"],
                "status": "active",
                "verification": "verified",
                "title": "OSWorld modal focus check",
                "summary": "Wait for modal dialog focus.",
                "taskIds": ["o1", "o2"],
            },
            {
                "id": "ins_exhaustive-source-enumeration",
                "slug": "exhaustive-source-enumeration",
                "layer": "insight",
                "domain": "appworld",
                "sourceDomains": ["appworld", "gdpval"],
                "status": "active",
                "verification": "verified",
                "title": "Insight: Exhaustive Source Enumeration",
                "summary": "Exhaust all pages and worksheets before aggregating.",
                "taskIds": ["a1", "g1"],
            },
        ]
        scoped_hybrid = DualEvoEngine._summarize_memory_entries(
            "shared-hub",
            multi_bench_entries,
            domain="gdpval",
            domain_scope="same_domain_plus_insights",
        )
        promo_ids = [item["id"] for item in scoped_hybrid["promotion_candidates"]]
        self.assertEqual(promo_ids, ["ins_exhaustive-source-enumeration", "wiki_gdpval_1"])
        self.assertNotIn("wiki_osworld_1", promo_ids)

        scoped_strict_c2 = DualEvoEngine._summarize_memory_entries(
            "shared-hub",
            multi_bench_entries,
            domain="gdpval",
            domain_scope="same_domain",
        )
        self.assertEqual([item["id"] for item in scoped_strict_c2["promotion_candidates"]], ["wiki_gdpval_1"])

        scoped_c3 = DualEvoEngine._summarize_memory_entries(
            "shared-hub",
            multi_bench_entries,
            domain="gdpval",
            domain_scope="cross_domain_only",
        )
        self.assertIn(
            "ins_exhaustive-source-enumeration",
            [item["id"] for item in scoped_c3["promotion_candidates"]],
        )
        guidance_txt = format_memory_guidance_section(
            mem_ctx,
            direction=SimpleNamespace(task_ids=["t3"]),
        )
        self.assertIn("Schema-first inspection", guidance_txt)
        self.assertIn("Handle NULL aggregation", guidance_txt)

        proposer = RuleBasedClusterProposer()
        guided_props = proposer.propose_candidates(
            domain="dbbench",
            round_idx=2,
            layer_mode="C0+C1",
            parent_entry=SimpleNamespace(
                candidate_id="phi_0_seed",
                bundle_digest="sha256:00",
                draft=seed_draft,
            ),
            seed_draft=seed_draft,
            clusters=[cluster],
            regressions=[],
            records_by_task={},
            max_proposals=2,
            memory_context=mem_ctx,
        )
        self.assertTrue(guided_props)
        self.assertTrue(all("memory_guidance" in p.evidence for p in guided_props))

        parser = build_parser()
        args = parser.parse_args(
            [
                "evolve",
                "--domain",
                "dbbench",
                "--mock",
                "--output-dir",
                "/tmp/dualevo_mem_cli_test",
                "--enable-lily-memory",
                "--memory-bank",
                "shared-c2c3",
                "--memory-selector",
                "composite",
                "--memory-transforms",
                "episode,wiki,insight",
                "--memory-layers",
                "episode,wiki,insight,external",
                "--search-mode",
                "hybrid",
                "--domain-scope",
                "all",
                "--expose-memory-dir",
            ]
        )
        self.assertTrue(args.enable_lily_memory)
        self.assertEqual(args.memory_bank, "shared-c2c3")
        self.assertEqual(args.search_mode, "hybrid")
        self.assertEqual(args.domain_scope, "all")
        self.assertTrue(args.expose_memory_dir)


if __name__ == "__main__":
    unittest.main()
