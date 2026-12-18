import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from dual_evo import contrast
from dual_evo.proposer import OpenAICompatibleClusterProposer
from dual_evo.types import BundleDraft


def export(path):
    runs, rules, workflows = [], [], []
    for run_id, task, round_id, outcome, status in [
        ("base", "A", 0, "failure", "error"),
        ("repair", "A", 1, "success", "ok"),
        ("FUTURE", "A", 2, "success", "ok"),
        ("HOLDOUT", "B", 0, "success", "ok"),
    ]:
        ref = f"trace/{run_id}/s/3"
        runs.append(dict(run_id=run_id, task_id=task, round_id=round_id, harness_version=f"H{round_id}",
                         outcome=outcome, goals=[dict(text="find the order", evidence=ref)],
                         attempts=[dict(tool="lookup", args="{}", status=status, result=ref,
                                        observation=run_id, call=ref)]))
        rules.append(dict(ref=ref, status=status))
        workflows.append([[ref], [ref]])
    group = dict(dimension="harness_version", value="common", run_ids=[r["run_id"] for r in runs],
                 observed_rules=[dict(condition=dict(tool="lookup", arguments_excerpt="{}"), evidence=rules)],
                 observed_workflows=[dict(steps=[["lookup (ok)"], ["check (ok)"]], evidence=workflows)])
    lessons = [{**group, "dimension": "task_id", "value": "A", "run_ids": ["base"],
                "llm_summary": {"id": "h0-lesson", "summary": "Check catalog scope",
                                "findings": [{"trigger": "incomplete lookup", "evidence": ["trace/base/s/3"]}]}},
               {**group, "dimension": "round_id", "value": 0, "run_ids": ["base", "HOLDOUT"],
                "llm_summary": {"id": "mixed-lesson", "summary": "held-out knowledge", "findings": []}},
               {**group, "run_ids": ["base", "FUTURE"],
                "llm_summary": {"id": "future-lesson", "summary": "future knowledge", "findings": []}}]
    path.write_text(json.dumps(dict(runs=runs, groups=[group, *lessons])))


class DshProposerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "dsh.json"
        export(path)
        self.proposer = OpenAICompatibleClusterProposer(base_url="http://example.invalid", dsh_summary=path)

    def test_scope_counts_and_round_zero(self):
        self.assertFalse(self.proposer.dsh.select(["missing"], 2))
        h0 = self.proposer.dsh.select(["A"], 1)
        self.assertEqual([r["run_id"] for r in h0["run_samples"]], ["base"])
        history = self.proposer.dsh.select(["A"], 2)
        group = history["scoped_groups"][0]
        self.assertEqual(group["rules"][0]["tool_status_counts"], {"ok": 1, "error": 1})
        self.assertEqual(group["workflows"][0]["task_grades"], {"success": 1, "failure": 1})
        for forbidden in ("FUTURE", "HOLDOUT"):
            self.assertNotIn(forbidden, json.dumps(history))

    def test_group_prose_requires_all_source_runs_to_be_eligible(self):
        dsh = self.proposer.dsh
        dsh.training_tasks = {"A"}
        lessons = dsh.select(["A"], 2)["llm_group_summaries"]
        self.assertEqual([s["id"] for s in lessons], ["h0-lesson"])
        dsh.training_tasks.add("B")
        lessons = dsh.select(["A"], 2)["llm_group_summaries"]
        self.assertEqual({s["id"] for s in lessons}, {"h0-lesson", "mixed-lesson"})

    @patch("dual_evo.copilot_proxy.copilot_chat_completion")
    def test_directional_model_request(self, chat):
        chat.return_value = {"choices": [{"message": {"content": '{"prompt_section":"Check scope."}'}}]}
        seed = BundleDraft(attached_prompt="Initial.")
        direction = Mock(task_ids=["A"], archetype="discovery_pagination_logic",
                         cluster_ids=[], representative_run_ids=[], direction_id="d")
        direction.to_dict.return_value = {"title": "Discovery"}
        candidate = self.proposer._refine_directional_proposal_via_llm(
            round_idx=2, domain="dbbench", layer_mode="C0", seed_draft=seed,
            parent_entry=SimpleNamespace(draft=seed, candidate_id="p", bundle_digest="H0"),
            direction=direction, regressions=[],
            base_proposal=SimpleNamespace(draft=seed, evidence={}, rationale="recheck"))
        content = chat.call_args.kwargs["messages"][0]["content"]
        self.assertIn("Check catalog scope", content)
        self.assertEqual(candidate.evidence["dsh_summary_ids"], ["h0-lesson"])
        self.assertIn("trace/base/s/3", content)
        self.assertIn("trace/repair/s/3", content)
        self.assertNotIn("FUTURE", content)
        self.assertEqual(candidate.evidence["dsh_presented_runs"], ["base", "repair"])

    @patch("dual_evo.copilot_proxy.copilot_chat_completion")
    def test_contrast_model_request(self, chat):
        chat.return_value = {"choices": [{"message": {"content": '{"abstain":true}'}}]}
        failed = contrast.trace("A", "g", "local_f", False, {})
        passed = contrast.trace("A", "g", "local_p", True, {})
        with patch.object(contrast, "select_pairs", return_value=[(failed, passed)]):
            proposals, audit = self.proposer.propose_from_stream(
                [failed], [passed], SimpleNamespace(draft=BundleDraft()), None, 1, 1)
        request = json.loads(chat.call_args.kwargs["messages"][1]["content"])
        self.assertEqual(request["dsh_history"]["llm_group_summaries"][0]["summary"], "Check catalog scope")
        self.assertEqual(audit[0]["dsh_summary_ids"], ["h0-lesson"])
        self.assertIn("dsh_history", request)
        self.assertNotIn("repair", json.dumps(request["dsh_history"]))
        self.assertEqual(audit[0]["dsh_presented_runs"], ["base"])
        self.assertFalse(proposals)
