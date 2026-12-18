"""Regression tests for the final evidence seen by the proposer."""
from copy import deepcopy
from unittest import TestCase

from dual_evo.evidence_pack import _json, _tokens, build_pack, cases


def annotated(name):
    return dict(id=name, statistics=dict(count=7), evidence=['f1'], counterevidence=['s1'],
                interpretation=dict(finding='Grounded finding', limit='Local observations only',
                                    evidence=['f1'], counterevidence=['s1']))


class EvidenceRetention(TestCase):
    def test_overloaded_joint_request_keeps_both_sources_and_citable_steps(self):
        def trace(label, outcome):
            return dict(task_id=label, outcome=outcome, grade='checked', task_summary='summary',
                        final_answer='answer ' * 500, steps=[
                            dict(ref=f'{label}{i}', action='probe ' * 100, error=i == 1)
                            for i in range(40)])
        card = dict(id='reviewed', principle='Compare', mechanism='test', limitations='Rare cases',
                    applicability='On edit', verification='Check diff',
                    sources=[dict(id='frozen', route='R1', source_kind='K3')])
        wiki = {k: [annotated(k)] for k in ('model', 'harness', 'intervention')}
        problem = dict(failure_cases=[trace('f', 'failure')], success_cases=[trace('s', 'success')],
                       retrieved_knowledge=[card], wiki={'task': [dict(id='task')]})
        request = dict(resources=dict(prompt='parent'), evidence=dict(
            global_lessons=dict(wiki=wiki, historical_attempts=[dict(source='history', text='old ' * 3000)]),
            problems=[problem]), earlier_candidates=[dict(direction='fix', value='repeat ' * 3000)])
        original = deepcopy(request)
        data, audit = build_pack('system', request, 4800)
        self.assertGreater(audit['original'], 4800)
        self.assertLessEqual(audit['estimate'], 4800)
        self.assertEqual(audit['estimate'], _tokens('system') + 16 + _tokens(_json(data)))
        self.assertEqual(request, original)
        self.assertEqual(data['resources'], request['resources'])
        self.assertEqual(data['evidence']['global_lessons']['wiki'], wiki)
        self.assertEqual(data['evidence']['problems'][0]['retrieved_knowledge'], [card])
        self.assertCountEqual(audit['visible_interpreted_c4_ids'], wiki.keys())
        self.assertEqual(audit['visible_r1_sources'], [dict(id='frozen', source_kind='K3')])
        self.assertEqual(audit['dropped_interpreted_c4_ids'], [])
        self.assertEqual(audit['dropped_retrieval_ids'], [])
        rows = list(cases(data['evidence']))
        self.assertEqual([row['outcome'] for row in rows], ['failure', 'success'])
        for row in rows:
            refs = [int(step['ref'][1:]) for step in row['steps']]
            self.assertIn(1, refs)
            self.assertEqual(refs, sorted(set(refs)))

    def test_each_kind_keeps_an_interpretation_under_pressure(self):
        wiki = {k: [dict(id=k+'0', details='x ' * 1000), annotated(k)]
                for k in ('model', 'harness', 'intervention')}
        data, audit = build_pack('s', dict(evidence=dict(global_lessons=dict(wiki=wiki),
                                                         problems=[])), 1000)
        self.assertFalse(audit['over_budget'])
        self.assertCountEqual(audit['visible_interpreted_c4_ids'], wiki.keys())
        for key in wiki:
            self.assertIn(annotated(key), data['evidence']['global_lessons']['wiki'][key])

    def test_audit_distinguishes_absent_over_cap_and_total_pressure(self):
        request = dict(evidence=dict(problems=[], global_lessons={}))
        _, empty = build_pack('s', request, 24000)
        self.assertEqual(empty['input_retrieval_ids'], [])
        self.assertEqual(empty['dropped_retrieval_ids'], [])
        request['evidence']['global_lessons']['retrieved_knowledge'] = [
            dict(id='large', mechanism='x ' * 4000), dict(id='fits', principle='check')]
        _, limited = build_pack('s', request, 24000)
        self.assertEqual(limited['retrieval_over_cap_ids'], ['large'])
        self.assertEqual(limited['visible_retrieval_ids'], ['fits'])
        self.assertEqual(limited['dropped_retrieval_ids'], ['large'])
        request['resources'] = dict(prompt='large ' * 25000)
        request['evidence']['global_lessons']['wiki'] = dict(model=[annotated('m')])
        data, tiny = build_pack('s', request, 24000)
        self.assertTrue(tiny['over_budget'])
        self.assertEqual(data['resources'], request['resources'])
        self.assertEqual(tiny['dropped_interpreted_c4_ids'], ['m'])
        self.assertEqual(tiny['dropped_retrieval_ids'], ['large', 'fits'])
