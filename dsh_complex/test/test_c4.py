"""Exercise the single C4 switch and the four views of a training cutoff."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import json
import unittest
from unittest.mock import Mock, patch

from dsh_memory import Analyzer, ExperienceMemory, organize
from dsh_memory.knowledge import compile_knowledge, retrieve
from dsh_memory.profiles import CONTRACTS
from dsh_memory.interventions import _signals


class KnowledgeTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.scope = dict(executor='small-model', domain='demo', retrieval_mode='offline')
        parts = dict.fromkeys(CONTRACTS)
        parts.update(prompt='Inspect', skill={'inspect': 'Inspect input'},
                     workflow=dict(start='inspect', phases={'inspect': {'allow': ['skill']}}),
                     tool=dict(diagnostics={'diag_schema': {}}))
        self.parent = NS(bundle_digest='H0', candidate_id='seed', draft=NS(parts=parts))
        self.rows = {'a': dict(round=1, run='s1', passed=False, calls={'skill': 3},
                               events={'attempt/skill/inspect': 3, 'skill/inspect': 1}, captured=False,
                               signals=_signals([dict(tool='skill', is_error=True, target_hint='x')]*2 +
                                                [dict(tool='skill', result_seq=5)]))}
        pattern = dict(problem_id='P1', task_ids=['a'], mechanism='Input format', topic_ids=['t1'], analyses=[])
        page = dict(title='Preserve IDs', task_ids=['a', 'b'], members=['cid'], status='contested',
                    applicable_conditions='Identifiers', observed_approaches='Read as text',
                    acceptance_conditions='Verify spelling', limits='Text IDs')
        self.report = dict(round_id=1, overview=[dict(task_id='a', run_id='s1', outcome='failure')],
                           groups=[dict(dimension='task', value='a', llm_summary=dict(
                               summary='Inspect format', findings=[dict(target_component='skill')]))],
                           wiki=dict(pages={'t1': page}, failure_patterns=[pattern],
                                     clues={'cid': dict(evidence=['r1'], counterevidence=['r2'])}))

    def compile(self, analyzer=None, previous=None, history=()):
        return compile_knowledge(self.home, self.report, history, self.rows, self.parent,
                                 self.scope, previous or {}, analyzer)

    def test_grounded_profiles_and_cache(self):
        def complete(prompt, payload, limit):
            self.assertEqual(payload['scope']['executor'], 'small-model')
            card = payload['cards'][0]
            return dict(interpretations=[dict(id=card['id'], finding='A retry succeeded.',
                        limit='Task still failed.', evidence=['s1'], counterevidence=[])])
        fn = Mock(side_effect=complete)
        a = Analyzer('proposer', fn)
        k = self.compile(a)
        self.assertTrue(self.compile(a)['audit']['cache_hit'])
        self.assertEqual(fn.call_count, 3)
        self.assertEqual(k['intervention'], [])
        self.assertEqual(k['task'][0]['counterevidence'], ['r2'])
        self.assertEqual(k['model'][0]['interpretation']['status'], 'hypothesis')
        stats = k['model'][0]['statistics']
        self.assertEqual((stats['repeated_failed_call'], stats['same_tool_succeeded_later'],
                          stats['passed_after_error']), (1, 1, 0))
        harness = {c['component']: c['statistics'] for c in k['harness']}
        self.assertEqual(len(harness), 8)
        self.assertEqual(harness['skill']['activated_tasks'], 1)
        self.assertEqual(harness['skill']['passed_when_active'], 0)
        self.assertEqual(harness['tool']['allowed_in_some_phase'], 0)
        self.assertIsNone(harness['prompt']['activated_tasks'])
        self.assertFalse(harness['hooks']['installed'])
        routed = retrieve(k, self.report['wiki'], [dict(topic_id='t1')])
        self.assertIn('model', routed['global'])
        self.assertEqual(routed['problems']['P1']['harness'][0]['component'], 'skill')
        self.assertEqual(len(routed['problems']['P1']['task']), 2)

    def test_partial_retry_keeps_valid_rows_and_statistics(self):
        batches = []
        def complete(prompt, data, tokens):
            items = data["cards"]
            batches.append((items, tokens))
            self.assertLessEqual(len(items), 4)
            self.assertEqual(len({c["type"] for c in items}), 1)
            if items[0]["type"] == "model" and len(items) == 1:
                raise json.JSONDecodeError("cut", "short", 5)
            rows = [dict(id=c["id"], finding="Behavior", limit="Training only",
                         evidence=c["evidence"][:1], counterevidence=[]) for c in items]
            if items[0]["type"] == "model":
                rows[1]["evidence"] = ["wrong"]
            return dict(interpretations=rows)
        k = self.compile(Analyzer("proposer", complete))
        self.assertEqual([len(items) for items, _ in batches], [2, 1, 1, 4, 4])
        self.assertEqual(batches[1][0][0]["id"], k["model"][1]["id"])
        self.assertGreater(batches[1][1], batches[0][1])
        self.assertEqual((k["audit"]["mode"], k["audit"]["interpreted"]), ("partial", 9))
        self.assertEqual(k["audit"]["batches"][0]["attempts"][-1]["position"], 5)
        self.assertIn("interpretation", k["model"][0])
        self.assertNotIn("interpretation", k["model"][1])
        baseline = self.compile()
        for kind in ("model", "harness"):
            for card, old in zip(k[kind], baseline[kind]):
                self.assertEqual({k: v for k,v in card.items() if k != "interpretation"}, old)

    def test_off_and_corrupt_cache(self):
        fn = Mock(return_value=dict(interpretations=[]))
        analyzer = Analyzer("fixture", fn)
        self.compile(analyzer)
        self.assertEqual(fn.call_count, 3)
        path = next((self.home / "c4_cache").glob("*.json"))
        path.write_text("{")
        k = self.compile(analyzer)
        self.assertEqual(fn.call_count, 4)
        self.assertEqual(k["audit"]["reason"], "no_supported_cards")
        self.assertTrue(self.compile(analyzer)["audit"]["cache_hit"])
        off = compile_knowledge(self.home, self.report, [], self.rows, self.parent,
                                self.scope, {}, analyzer, interpretation=False)
        self.assertEqual(off["audit"]["reason"], "disabled")
        self.assertEqual(fn.call_count, 4)
        self.assertEqual(k["harness"], off["harness"])
        config = NS(model="fixture", base_url="https://fixture.invalid", api_key="")
        mem = ExperienceMemory(self.home, config, analyzer=analyzer, c4_interpretation="off",
                               evolution_wiki=True, internal_memory_mode="in_domain_full")
        mem._check_retrieval({"c4": off})
        with self.assertRaisesRegex(ValueError, "C4 interpretation changed"):
            mem._check_retrieval({"c4": k})

    def test_interventions_keep_populations_and_counterexamples(self):
        old = self.compile()
        self.report['round_id'] = self.rows['a']['round'] = 2
        self.parent.bundle_digest = 'H1'
        history = [dict(delta_id=str(i), source=source, round=1 if source == 'D_pareto' else 2,
                        component='skill', direction='Input format', mechanism='Check spelling', n=4,
                        gains=1, losses=losses, net=1-losses, token_pairs=3, token_delta=500,
                        paths=['skill/inspect', 'prompt'], pairs=['DEV_PRIVATE'])
                   for i, (source, losses) in enumerate([('D_pareto', 0), ('D_stream', 2), ('D_pareto', 1)])]
        k = self.compile(previous=old, history=history)
        self.assertEqual([r['revision'] for r in k['model'][0]['by_revision']], ['H0', 'H1'])
        self.assertNotIn('DEV_PRIVATE', json.dumps(k))
        cards = {c['population']: c for c in k['intervention']}
        self.assertEqual(cards['D_pareto']['evidence'], ['0', '2'])
        self.assertEqual(cards['D_pareto']['counterevidence'], ['2'])
        obs, = cards['D_stream']['comparisons']
        self.assertTrue(obs['co_changed'])
        self.assertEqual((obs['net'], obs['token_delta']), (-1, 500))
        self.scope = dict(self.scope, executor='other')
        with self.assertRaises(ValueError):
            self.compile(previous=old)

    def test_unknown_reference_cannot_replace_measurements(self):
        def invalid(prompt, data, limit):
            return dict(interpretations=[dict(id=data['cards'][0]['id'], finding='Unsupported',
                        limit='None', evidence=['invented'], counterevidence=[])])
        k = self.compile(Analyzer('proposer', invalid))
        self.assertEqual(k['audit']['mode'], 'statistics')
        self.assertNotIn('interpretation', k['model'][0])
        self.assertNotIn('invented', json.dumps(k))
        self.rows['a']['run'] = 'wrong'
        with self.assertRaises(ValueError):
            self.compile()

    def test_one_switch_preserves_c3(self):
        config = NS(model='fixture', base_url='http://localhost.invalid', api_key='')
        for enabled in (True, False):
            calls = Mock(return_value={'interpretations': []})
            mem = ExperienceMemory(self.home / str(enabled), config, analyzer=Analyzer('fixture', calls),
                                   executor_model='executor', internal_memory_mode='in_domain_full',
                                   evolution_wiki=enabled, web_search_mode='none')
            case = dict(task_id='a', run_id='s1', outcome='failure', steps=[dict(ref='s1:1')])
            report = json.loads(json.dumps(self.report))
            report['wiki'] = {'pages': {}}
            with patch.object(mem, '_read', side_effect=[report, {'d': dict(comparison=[case])}]), \
                 patch('dsh_memory.stream.interventions._read', return_value=self.rows), \
                 patch('dsh_memory.wiki_synthesis.synthesis', return_value=[]):
                archive = self.home / 'train'
                archive.touch()
                prepared = mem.prepare(archive, self.parent, 'demo', 1)
                mem.materialize(prepared, dict(proposal_mode='joint', selected=[
                    dict(direction_id='d', task_ids=['a'], protect_task_ids=[], rationale='format')]))
            self.assertEqual(report['groups'], self.report['groups'])
            self.assertEqual('c4' in report, enabled)
            self.assertEqual(calls.call_count, 3 * int(enabled))
            packet = organize(report['directions']['d'])
            self.assertEqual('wiki' in packet['global_lessons'], enabled)
            self.assertEqual('wiki' in packet['problems'][0], enabled)
            self.assertEqual(packet['problems'][0]['failure_cases'][0]['task_summary'], 'Inspect format')
