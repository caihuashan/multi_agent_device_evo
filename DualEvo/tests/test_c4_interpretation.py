"""Offline regression checks for optional C4 annotations and the final proposal payload."""
from pathlib import Path
import os
import json
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from dual_evo.cli import build_parser
from dual_evo.dsh_bridge import load_memory
from dual_evo.evidence_pack import build_pack
from dual_evo.stream_memory import StreamMemory
from dual_evo.stream_planning import _decode_reply


def response(text, finish="stop"):
    return dict(choices=[dict(message=dict(content=text), finish_reason=finish)])


class C4InterpretationTest(TestCase):
    def test_decoder_rejects_incomplete_and_ambiguous_json(self):
        for text in ('{"ok":1}', '```JSON\n{"ok":1}\n```', 'Answer:\n{"ok":1}'):
            self.assertEqual(_decode_reply(response(text)), {"ok": 1})
        for invalid in (response('{}', "length"), response('{"row":{}'), response('{} {}'),
                        dict(response('{}'), status='incomplete', incomplete_details=dict(reason='max_output_tokens'))):
            with self.assertRaises(ValueError):
                _decode_reply(invalid)

    def test_cli_and_truncation_audit(self):
        proposer = SimpleNamespace(model="mock", api_key="", base_url="http://fixture.invalid", timeout_sec=1)
        with tempfile.TemporaryDirectory() as tmp:
            args = build_parser().parse_args(["evolve-dsh", "--dsh-tasks", "fixture", "--output-dir", tmp,
                                              "--ablation", "C3+C4", "--c4-interpretation", "off"])
            self.assertFalse(StreamMemory(tmp, proposer, c4_interpretation=args.c4_interpretation).c4_interpretation)
            mem = StreamMemory(tmp, proposer, evolution_wiki=True, internal_memory_mode="in_domain_full",
                               c4_interpretation="on")
            self.assertTrue(mem.c4_interpretation)
            from importlib import import_module
            interpret = import_module(load_memory().__name__ + ".knowledge_synthesis").interpret
            card = dict(id="m", type="model", evidence=["r"], counterevidence=[])
            row = dict(id="m", finding="Observed", limit="Local", evidence=["r"], counterevidence=[])
            text = json.dumps(dict(interpretations=[row]))
            cut = dict(response(text, "length"), usage=dict(completion_tokens=3200))
            with patch("dual_evo.stream_planning.copilot_chat_completion",
                       side_effect=[cut, response(text)]) as post:
                audit = interpret(Path(tmp), mem.analyzer, dict(cards=[card]), {"m":card})
            self.assertEqual(post.call_count, 2)
            first = audit["batches"][0]["attempts"][0]
            self.assertEqual((first["finish_reason"], first["output_tokens"]), ("length", 3200))
            self.assertEqual(audit["interpreted"], 1)

    def test_proposal_budget_precedence(self):
        proposer = SimpleNamespace(model="mock", api_key="", base_url="http://fixture.invalid", timeout_sec=1)
        parser = build_parser()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            def budget(*flags):
                args = parser.parse_args(["evolve-dsh", "--dsh-tasks", "fixture", "--output-dir", tmp, *flags])
                return StreamMemory(tmp, proposer, proposal_budget=args.proposal_budget).proposal_budget

            self.assertEqual(budget(), 48000)
            os.environ["DSH_PROPOSAL_BUDGET"] = "32000"
            self.assertEqual(budget(), 32000)
            self.assertEqual(budget("--proposal-budget", "24000"), 24000)

    def test_drop_hypotheses_before_statistics(self):
        card = dict(id="h", statistics=dict(triggered=3), evidence=["r1"], counterevidence=["r2"],
                    interpretation=dict(finding="hypothesis " * 25, limit="small sample"))
        payload = dict(evidence=dict(problems=[], global_lessons=dict(wiki=dict(harness=[card]))))
        full, audit = build_pack("instructions", payload, 24000)
        self.assertEqual(audit["visible_interpreted_c4_ids"], ["h"])
        self.assertEqual(full, payload)
        small, reduced = build_pack("instructions", payload, audit["estimate"] - 1)
        kept = small["evidence"]["global_lessons"]["wiki"]["harness"][0]
        self.assertEqual(kept, {k:v for k,v in card.items() if k != "interpretation"})
        self.assertEqual(reduced["visible_interpreted_c4_ids"], [])
        self.assertFalse(reduced["over_budget"])
        self.assertIn("interpretation", card)
