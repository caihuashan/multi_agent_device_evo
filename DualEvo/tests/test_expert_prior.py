import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from dual_evo import paired_decisions
from dual_evo.cli import build_parser
from dual_evo.dsh_backend import COMPLEX_PARTS, NativeResources, Revision, propose
from dual_evo.expert_prior import GENERAL_C5_PATH, freeze_prior, frozen_prompt
from dual_evo.stream_memory import StreamMemory
from dual_evo.stream_planning import evidence_windows


def checklist():
    return {"schema": "dualevo.expert-prior/v1", "domain": "sheet", "entries": [
        {"id": "reopen", "when": "Values are computed", "action": "Reopen and check", "skip_when": "Style edit"}
    ]}


class ExpertPriorTest(unittest.TestCase):
    def test_legacy_freeze(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp)
            source = home / "input.json"
            source.write_text(json.dumps(checklist()))
            prior = freeze_prior(source, home)
            self.assertEqual(prior["sha256"], sha256(source.read_bytes()).hexdigest())
            self.assertEqual(source.read_bytes(), (home / "expert_prior.json").read_bytes())
            self.assertEqual(prior, freeze_prior(source, home))
            self.assertIn("Reopen and check", frozen_prompt(home, prior["sha256"]))
            with patch("dual_evo.stream_memory.require_dsh_complex", return_value=home):
                model = SimpleNamespace(base_url="local", api_key="", model="test")
                memory = StreamMemory(home, model, expert_prior_path=source)
                with self.assertRaisesRegex(ValueError, "domain"):
                    memory.plan("train", model, None, "other", 1)
            source.write_text(json.dumps(checklist(), indent=2))
            with self.assertRaises(ValueError):
                freeze_prior(source, home)
            with self.assertRaises(ValueError):
                freeze_prior(None, home)

    def test_custom_text_is_verbatim_and_frozen(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp)
            source = home / "human.txt"
            raw = "多保护已成功的任务。\r\n\r\nRetain this spacing.  ".encode("utf-8")
            source.write_bytes(raw)
            prior = freeze_prior(source, home)
            source.write_text("changed")
            self.assertEqual(raw, (home / "expert_prior.txt").read_bytes())
            self.assertEqual(raw.decode(), frozen_prompt(home, prior["sha256"]))
            with self.assertRaises(ValueError):
                freeze_prior(source, home)
            with self.assertRaises(ValueError):
                frozen_prompt(home, "0" * 64)

    def test_evidence_sampling_rotates_without_selecting_a_direction(self):
        rows = {str(i): {"task_id": str(i), "group": str(i % 3),
                         "outcome": "success" if i >= 40 else "failure"} for i in range(45)}
        first = evidence_windows(rows, 1, 2)
        selected = {tid for window in first for tid in window["task_ids"]}
        self.assertEqual(len(selected), 12)
        self.assertTrue(all(rows[tid]["outcome"] == "failure" for tid in selected))
        self.assertTrue(all(rows[tid]["outcome"] == "success"
                            for window in first for tid in window["protect_task_ids"]))
        self.assertNotEqual(selected, {tid for w in evidence_windows(rows, 2, 2) for tid in w["task_ids"]})
        self.assertEqual(evidence_windows({"40": rows["40"]}, 1, 2), [])

    def test_joint_proposal_with_and_without_c5(self):
        base_args = ["evolve-dsh", "--dsh-tasks", "tasks.json", "--output-dir", "run"]
        args = build_parser()
        self.assertEqual(args.parse_args(base_args + ["--proposer-expert-prior", "my.txt"]).proposer_expert_prior,
                         Path("my.txt"))
        captures = []
        for enabled in (False, True):
            with self.subTest(enabled=enabled), TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = args.parse_args(base_args + (["--general-c5"] if enabled else [])).proposer_expert_prior
                self.assertEqual(source, GENERAL_C5_PATH if enabled else None)
                model = SimpleNamespace(base_url="local", api_key="", model="test")
                with patch("dual_evo.stream_memory.require_dsh_complex", return_value=root):
                    memory = StreamMemory(root, model, expert_prior_path=source)
                parent = Revision("H0", "abc", NativeResources({k: {} for k in COMPLEX_PARTS}), "seed")
                context = {"overview": [{"task_id": "1", "outcome": "failure", "run_id": "run", "group": "g"}],
                           "round_id": 1, "wiki": {"pages": {}}, "groups": []}
                def read(request):
                    if "prepared" not in request:
                        return context
                    prepared = Path(request["prepared"]).read_text()
                    self.assertNotIn("Prioritize changes that can turn", prepared)
                    return {key: {"comparison": [{"task_id":"1", "outcome": "failure", "steps": [{"ref": "run#1"}]}]}
                            for key in request["directions"]}
                with patch("dual_evo.wiki_synthesis._ask", return_value={"patterns":[]}), patch.object(memory.store, "_read", side_effect=read), patch(
                    "dual_evo.stream_planning._ask"
                ) as planner:
                    directions, report = memory.plan("train", model, parent, "sheet", 1)
                planner.assert_not_called()
                packet = report["directions"][directions[0].direction_id]
                self.assertEqual("expert_prior_sha256" in packet, enabled)
                response = {"direction": "Verify persisted output", "component": "prompt", "value": "Verify saved values", "rationale": "Check result",
                            "evidence_refs": ["run#1"]}
                runtime = Mock(output=root)
                runtime.command.side_effect = ["", '["prompt"]', "[]"]
                with patch("dual_evo.dsh_backend._ask", return_value=response) as editor:
                    child, answer = propose(runtime, model, parent, directions[0], packet, root, previous=[])
                editor.assert_called_once()
                edit_payload = editor.call_args.args[2]
                self.assertNotIn("direction", edit_payload)
                self.assertEqual(edit_payload["evidence"]["problems"][0]["failure_cases"][0]["task_id"], "1")
                self.assertEqual(answer["direction"], "Verify persisted output")
                self.assertNotIn("expert_prior", edit_payload["evidence"])
                self.assertNotIn("expert_prior_sha256", edit_payload["evidence"])
                self.assertNotIn("expert_prior_ids", answer)
                self.assertEqual(child.step_mutated_components, ["prompt"])
                self.assertEqual(set(child.draft.parts), set(COMPLEX_PARTS))
                captures.append((editor.call_args.args[1], edit_payload))
        off, on = captures
        prompt = GENERAL_C5_PATH.read_text()
        self.assertEqual(len(prompt.splitlines()), 7)
        self.assertIn("earlier_candidates", prompt.splitlines()[4])
        self.assertIn("root cause", prompt.splitlines()[5])
        self.assertIn("executor's capabilities", prompt.splitlines()[6])
        self.assertNotIn("earlier_candidates", off[0])
        self.assertEqual(on[0], off[0] + "\n\n" + prompt)
        self.assertNotIn("expert_prior", off[0])
        self.assertEqual(off[1], on[1])

    def test_paired_evidence_requires_quotes_in_both_arms(self):
        windows = {side: {"ref": side, "observation": "observed value", "next_action": "read file"}
                   for side in ("failure", "success")}
        pair = {side: {"ref": side, "observation_quote": "value", "next_action_quote": "read"}
                for side in windows}
        pair.update(trigger="Observed a value", replacement_action="Read it")
        answer = {"paired_decision": pair, "evidence_refs": list(windows)}
        paired_decisions.validate(answer, windows)
        pair["success"]["next_action_quote"] = "fake"
        with self.assertRaisesRegex(ValueError, "copied exactly"):
            paired_decisions.validate(answer, windows)
        for term in ("success_bypass", "falsifier", "Preserve successful decisions", "Prefer independent tasks"):
            self.assertNotIn(term, paired_decisions.PICK + paired_decisions.INSTRUCTION)
