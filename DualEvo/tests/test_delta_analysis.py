import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from dual_evo import interventions as bank
from dual_evo.evidence_pack import organize
from dual_evo.proposal_wiki import intervention_pages
from dual_evo.stream_memory import StreamMemory


class PairedExperience(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.model = NS(model='fixture', api_key='', base_url='local')
        self.edit = dict(component='hooks', rationale='Verify outputs')
        self.parent, self.child = [NS(candidate_id=k, bundle_digest=k, draft=NS(parts={'hooks': None}),
                                      changed_modules=[dict(path='hooks/stopGate', op='removed'),
                                                       dict(path='tool/diagnostic/diag_check', op='added')])
                                   for k in ('H0', 'H1')]

    def archive(self, phase, child, extra=False):
        rev = self.child if child else self.parent
        path = self.home / (phase + rev.candidate_id + '.jsonl')
        number = int(phase == 'stream') + int(child)
        results, lines = [], []
        for i, passed in enumerate(([True, False, True, False, False] if child else
                                    [False, True, True, False, False]) + ([True] if extra else [])):
            tid = 'SECRET_TASK_' + str(i)
            result = dict(task_id=tid, run_id='SECRET_RUN_' + rev.candidate_id + tid, passed=passed)
            results.append(NS(**result))
            steps = [dict(tool='diag_check', is_error=i == 1, output_excerpt='SECRET_TEXT',
                          target_hint={'file': 'SECRET_ARGUMENT'})] if child and i < 2 else []
            lines.append(json.dumps(dict(
                phase=phase, round_idx=number, candidate_id=rev.candidate_id, bundle_digest=rev.bundle_digest,
                task=dict(task_id=tid, split='val' if phase == 'pareto' else 'train', prompt='SECRET_PROMPT'),
                eval_result=result, parsed=dict(steps=steps, verifier_summary='SECRET_GRADE' + str(child and i == 3)),
                raw_trajectory=[] if child or i else [dict(event=dict(type='user/message',
                                                       data=dict(source=dict(plugin='hook-stop-gate'))))])))
        path.write_text('\n'.join(lines))
        if phase == 'pareto':
            rev.pareto_archive = path
            rev.pareto_summary = NS(results=results)
        return path

    def test_two_sources_one_analysis_replay_and_redaction(self):
        self.archive('pareto', False)
        self.archive('pareto', True)
        a, b = self.archive('stream', False), self.archive('stream', True)
        response = dict(summary='Mixed results.', evidence=['E1'], counterevidence=['E2'],
                        modules=[dict(path=m['path'], summary='Co-edited.') for m in self.child.changed_modules])
        with patch('dual_evo.delta_analysis._ask', return_value=response) as ask:
            for _ in range(2):
                bank.record_round(self.home, 1, self.parent, [(self.child, self.edit)], self.model)
                bank.record_stream(self.home, 2, a, b, self.parent, self.child, self.edit, self.model)
            self.assertEqual(ask.call_count, 2)
            self.assertEqual(ask.call_args_list[0].args[1], ask.call_args_list[1].args[1])
            self.assertNotIn('SECRET_', str(ask.call_args_list))
        self.assertFalse(bank.recall(self.home, 1))
        screen, stream = bank.recall(self.home, 2)
        self.assertNotIn('SECRET_', json.dumps(screen))
        self.assertEqual([stream], bank.recall(self.home, 2, pareto_feedback=False))
        self.assertNotEqual(screen['delta_id'], stream['delta_id'])
        for rec in (screen, stream):
            self.assertEqual([rec[k] for k in ('gains', 'losses', 'stable_success', 'changed_failure',
                                               'unchanged_failure')], [1] * 5)
            self.assertEqual(rec['llm_summary']['mode'], 'model')
            removed, added = rec['module_effects']
            self.assertEqual(removed['activation']['side'], 'parent')
            self.assertEqual(removed['activation']['gains'], 1)
            self.assertEqual(added['activation']['tasks'], 2)
            self.assertEqual(added['activation']['successful_calls_on_tasks'], 1)
            self.assertEqual(added['attribution'], 'co_changed')
        self.assertEqual(len(intervention_pages([screen, stream])), 4)
        packet = organize(dict(stream_delta=[stream], pareto_delta=[screen],
                               comparison=[dict(task_id='x', outcome='failure', steps=[])],
                               c4_wiki=dict(failure_patterns=[dict(task_ids=['x'], analyses=[
                                   dict(task_ids=['x'], trigger='x', difference='x', limits='x',
                                        lessons={stream['delta_id']: 'Stream only.'})])])))
        self.assertEqual(packet['problems'][0]['historical_attempts'][0]['dimension'], 'stream_delta')
        self.assertEqual(packet['global_lessons']['historical_attempts'][0]['dimension'], 'pareto_delta')

    def test_partial_stream_bad_evidence_and_duplicate_rejection(self):
        a, b = self.archive('stream', False), self.archive('stream', True, extra=True)
        with patch('dual_evo.delta_analysis._ask', return_value=dict(summary='do not propagate', modules=[],
                                                                    evidence=['E99'], counterevidence=[])):
            bank.record_stream(self.home, 2, a, b, self.parent, self.child, self.edit, self.model)
        rec, = bank.recall(self.home, 2)
        self.assertEqual((rec['n'], rec['unmatched_child'], rec['net']), (5, 1, 0))
        self.assertEqual(rec['llm_summary']['mode'], 'statistics')
        self.assertEqual(rec['llm_summary']['fallback'], 'ValueError')
        b.write_text(b.read_text() + '\n' + b.read_text().splitlines()[0])
        with self.assertRaises(ValueError):
            bank.record_stream(self.home, 2, a, b, self.parent, self.child, self.edit)
        bank.record_stream(self.home, 3, a, b, self.child, self.child, {})
        self.assertFalse((self.home / 'stream_delta/round_03.json').exists())

    def test_no_pareto_feedback_keeps_stream_parent_on_resume(self):
        with patch('dual_evo.stream_memory.require_dsh_complex', return_value=self.home):
            memory = StreamMemory(self.home, self.model, internal_memory_mode='in_domain_full', pareto_feedback=False,
                                  evolution_wiki=False)
        memory.files.append(str(self.archive('stream', False)))
        memory.record_screen(1, self.parent, [(self.child, self.edit)])
        self.child.draft.editable = ('hooks',)
        self.child.step_mutated_components = ['hooks']
        self.child.rationale = 'Verify outputs'
        snapshot = dict(round_id=2, groups=[], wiki={'pages': {}}, overview=[])
        with patch.object(memory.store, '_read', return_value=snapshot), patch(
                'dual_evo.delta_analysis._ask', side_effect=TimeoutError):
            _, report = memory.plan(self.archive('stream', True), self.model, self.child, 'fixture', 1)
        rec, = report['groups']
        self.assertEqual(rec['dimension'], 'stream_delta')
        self.assertEqual(rec['mechanism'], self.edit['rationale'])
        self.assertEqual(rec['llm_summary']['fallback'], 'TimeoutError')
        self.assertFalse((memory.home / 'pareto_delta').exists())

    def test_workflow_and_guard_observability(self):
        def event(kind, **data):
            return dict(event=dict(type=kind, data=data))
        parts = dict(workflow=dict(start='inspect', phases=dict(inspect=dict(onSuccess=dict(read='submit')),
                                                              submit={})))
        raw = [event('turn/start'), event('tool/call', callId='x', name='read'),
               event('tool/result', message=dict(content=[dict(toolCallId='x', isError=False)]))]
        _, events = bank._activity(dict(parsed=dict(steps=[]), raw_trajectory=raw), parts)
        self.assertEqual(events['workflow/phase/submit'], 1)
        self.assertEqual(events['workflow/phase/inspect'], 1)
        child = self.child
        self.archive('pareto', False)
        self.archive('pareto', True)
        child.changed_modules = [dict(path='hooks/stopGate', op='added'), dict(path='prompt', op='modified')]
        bank.record_round(self.home, 1, self.parent, [(child, self.edit)])
        rec, = bank.recall(self.home, 2)
        hook, prompt = rec['module_effects']
        self.assertEqual(hook['activation']['observed_tasks'], 0)
        self.assertIsNone(prompt['activation'])
        self.assertNotIn('no activation observed', [p['effect'] for p in intervention_pages([rec])])

    def test_legacy_pareto_fallback_and_no_double_count(self):
        p = self.home / 'pareto_interventions/round_01.json'
        p.parent.mkdir()
        p.write_text(json.dumps([dict(dimension='harness_intervention', source='D_pareto', round=1,
                                      candidate_id='legacy', pairs=[dict(task_id='SECRET')])]))
        rec, = bank.recall(self.home, 2)
        self.assertEqual(rec['dimension'], 'pareto_delta')
        self.assertNotIn('SECRET', str(rec))
        bank.record_round(self.home, 1, self.parent, [])
        self.assertEqual(bank.recall(self.home, 2), [])
