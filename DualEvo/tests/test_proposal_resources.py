import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from dual_evo import interventions
from dual_evo.dsh_backend import (COMPLEX_PARTS, NativeResources, Revision, DshRuntime, apply_resource_edit,
                                  _validate_capabilities, _check_reachability, propose)
from dual_evo.evidence_pack import build_pack
from dual_evo.proposal_wiki import build_routes, routed_evidence
from dual_evo.stream_memory import StreamMemory, default_dsh_complex_repo


class ProposalResources(TestCase):
    def test_independent_history_and_wiki_switches(self):
        model = NS(base_url='local', api_key='', model='fixture')
        parent = Revision('H0', 'seed', NativeResources(dict.fromkeys(COMPLEX_PARTS)), 'seed')
        def read(request):
            if 'prepared' in request:
                return {key: dict(comparison=[], wiki_pages=[{}]) for key in request['directions']}
            return dict(round_id=2, groups=[], wiki={'pages': {}},
                        overview=[dict(task_id='1', run_id='f', outcome='failure', group='g')])
        history = [dict(dimension='pareto_delta', delta_id='pareto_delta:1:old', candidate_id='old', component='prompt', paths=['prompt'],
                        mechanism='check', net=0, gains=1, losses=1)]
        for full, wiki, feedback in [(False, True, True), (True, False, True),
                                     (True, True, False), (True, True, True)]:
            with self.subTest(full=full, wiki=wiki, feedback=feedback), TemporaryDirectory() as tmp:
                with patch('dual_evo.stream_memory.require_dsh_complex', return_value=Path(tmp)):
                    memory = StreamMemory(tmp, model, evolution_wiki=wiki, pareto_feedback=feedback,
                                          internal_memory_mode='in_domain_full' if full else 'none')
                with patch('dual_evo.wiki_synthesis._ask', return_value={'patterns': []}) as wiki_ask, patch.object(memory.store, '_read', side_effect=read), patch(
                        'dual_evo.interventions.recall', return_value=history if feedback else []) as recall:
                    _, report = memory.plan('train', model, parent, 'fixture', 1)
                packet, = report['directions'].values()
                self.assertEqual(wiki_ask.called, full and wiki)
                self.assertEqual(recall.called, full)
                self.assertEqual('pareto_delta' in packet, full and feedback)
                self.assertEqual('c3_summaries' in packet, full)
                self.assertEqual('wiki_pages' in packet, full and wiki)
                self.assertEqual('c4_wiki' in packet, full and wiki)
                if full and wiki:
                    self.assertEqual(bool(packet['c4_wiki']['intervention_lessons']), feedback)

    def test_joint_prompt_keeps_one_evidence_contract(self):
        parent = Revision('H0', 'seed', NativeResources(dict.fromkeys(COMPLEX_PARTS)), 'seed')
        for wiki, retrieval in [(False, False), (True, False), (True, True)]:
            packet = dict(proposal_mode='joint', comparison=[])
            if wiki:
                packet['c4_wiki'] = dict(knowledge={'global': {'task': []}})
            if retrieval:
                packet['retrieved_knowledge'] = {'P1': [dict(id='demo')]}
            with self.subTest(wiki=wiki, retrieval=retrieval), patch(
                    'dual_evo.dsh_backend._ask', return_value=dict(abstain=True, rationale='fixture')) as ask:
                propose(NS(), None, parent, None, packet, None, previous=[])
                prompt = ask.call_args.args[1]
                self.assertEqual(prompt.count('D_stream'), 1)
                self.assertEqual(prompt.count('D_pareto'), 1)
                self.assertEqual(prompt.count('evidence_refs'), 1)
                for field in ('domain_knowledge', 'transferable_patterns', 'external_knowledge'):
                    self.assertNotIn(field, prompt)
                self.assertEqual('wiki.intervention' in prompt, wiki)
                self.assertEqual('retrieved_knowledge' in prompt, retrieval)

    def test_repair_and_phase_visibility(self):
        repo = default_dsh_complex_repo()
        if not (repo / 'cli.mjs').is_file():
            self.skipTest('Native DSH checkout required')
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = DshRuntime(repo, root, None, 30, None)
            seed = repo / 'examples/h0'
            parent = Revision('H0', runtime.publish(seed), NativeResources.load(seed), 'seed')
            packet = dict(proposal_mode='joint', round_overview=[],
                          comparison=[dict(outcome='failure', steps=[{'ref': 'f'}])])
            answer = dict(direction='trim', rationale='reduce clutter', mechanism='cut output',
                          component='policy', path=['pruning', 'thresholdChars'], value=1024, evidence_refs=['f'])
            with patch('dual_evo.dsh_backend._ask', side_effect=[
                dict(answer, component='policy/pruning'), answer, dict(answer, value=5000)
            ]) as ask:
                child, result = propose(runtime, None, parent, None, packet, root / 'edited', previous=[])
            self.assertEqual(len(result['repair_errors']), 2)
            self.assertIn('headChars', ask.call_args.args[2]['repair_feedback']['error'])
            self.assertEqual(child.draft.parts['policy']['pruning']['thresholdChars'], 5000)
            self.assertEqual(parent.draft.parts['policy']['pruning']['thresholdChars'], 6000)
            runtime.retrieval_mode = 'offline'
            dormant = dict(answer, path=['retrieval', 'autoStepRecall'], value=True)
            with patch('dual_evo.dsh_backend._ask', side_effect=[dormant, dict(abstain=True, rationale='offline')]) as ask:
                child, _ = propose(runtime, None, parent, None, packet, root / 'unused', previous=[])
                self.assertIsNone(child)
                self.assertIn('offline mode', ask.call_args.args[2]['repair_feedback']['error'])
            parent.draft.parts['workflow']['phases']['solve']['allow'] = ['read']
            change = dict(path=['note'], value={'text': 'Remember'})
            hidden = apply_resource_edit(parent.draft, 'memory', change)
            with self.assertRaisesRegex(ValueError, 'res_memory'):
                _check_reachability(hidden, parent.draft.parts)
            enabled = apply_resource_edit(parent.draft, 'memory', dict(change, enable_in_phases={'solve': ['res_memory']}))
            _check_reachability(enabled, parent.draft.parts)

    def test_trigger_index_and_unknown_tool(self):
        original = NativeResources({'hooks': {'postToolTriggers': [{'onTools': ['run_python']}]} })
        current = apply_resource_edit(original, 'hooks',
                                      dict(path=['postToolTriggers', '0', 'onTools', '0'], value='unknown'))
        current.update(memory={}, workflow=None, subagents={}, tool=dict(lookups={}, guidance={}))
        with self.assertRaisesRegex(ValueError, 'unknown'):
            _validate_capabilities(current, dict(tools=['run_python'], diagnostics=True, subagents=True))
        self.assertEqual(original.parts['hooks']['postToolTriggers'][0]['onTools'], ['run_python'])

    def test_paired_history_has_round_cutoff_and_excludes_test(self):
        with TemporaryDirectory() as temp:
            home = Path(temp)
            def revision(label, number, passed):
                path = home / (label + '.jsonl')
                result = dict(task_id='p', run_id=label, passed=passed)
                row = dict(phase='pareto', round_idx=number, candidate_id=label, bundle_digest=label,
                           task={'task_id': 'p', 'split': 'val'}, eval_result=result, parsed={'steps': []},
                           raw_trajectory=[{'event': {'type': 'user/message', 'data': {
                               'source': {'plugin': 'hook-stop-gate'}}}}] if number else [])
                path.write_text(json.dumps(row))
                return NS(candidate_id=label, bundle_digest=label, pareto_archive=path,
                          pareto_summary=NS(results=[NS(**result)]), draft=NativeResources({'hooks': None}),
                          changed_modules=[{'path': 'hooks/stopGate'}, {'path': 'hooks/trigger/check'}])
            parent, child = revision('H0', 0, False), revision('H1', 1, True)
            evaluated = [(child, dict(component='hooks', mechanism='check submission'))]
            for _ in range(2):
                interventions.record_round(home, 1, parent, evaluated)
            self.assertEqual(interventions.recall(home, 1), [])
            record, = interventions.recall(home, 2)
            self.assertEqual(record['net'], 1)
            self.assertEqual(record['activation']['by_path']['hooks/trigger/check']['tasks'], 0)
            self.assertEqual(record['activation']['by_path']['hooks/stopGate']['gains'], 1)
            self.assertNotIn('pairs', record)
            self.assertEqual(record['after']['tasks_with_event']['hooks/stopGate'], 1)
            row = json.loads(child.pareto_archive.read_text())
            row['task']['split'] = 'test'
            child.pareto_archive.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                interventions.record_round(home, 1, parent, evaluated)

    def test_wiki_routing_and_budget_preserve_citations(self):
        report = dict(round_id=1, overview=[
            dict(task_id=str(i), outcome='failure' if i < 4 else 'success', group=str(i % 2),
                 verifier='ValueError: invalid unit' if i % 2 else 'No Python submission',
                 key_step={'ref': f'step{i}', 'action': 'run'}, goal='calculate')
            for i in range(6)
        ], wiki={'pages': {'p': dict(task_ids=['0', '2', '4'], status='verified',
                                     problem_signature='Python submission')}})
        routes = build_routes(report, [], 2)
        self.assertEqual(len(routes), 2)
        first = next(r for r in routes if '0' in r['task_ids'])
        self.assertEqual(first['task_ids'], ['0', '2'])
        self.assertEqual(first['protect_task_ids'][0], '4')
        wiki = routed_evidence(report['wiki'], first)
        self.assertEqual(wiki['contrastive_cases'][0]['success'], '4')
        packet = dict(round_overview=report['overview'] * 34, c4_wiki=wiki,
                      comparison=[dict(task_id=str(i), outcome='failure' if i < 6 else 'success',
                                       steps=[dict(ref=f'{i}/{j}', action='print(x) ' * 22,
                                                   observation='sample output ' * 35, error=j==4) for j in range(12)])
                                  for i in range(9)])
        request, audit = build_pack('system', dict(resources={}, evidence=packet), 24000)
        self.assertGreater(audit['original'], 24000)
        self.assertLessEqual(audit['estimate'], 24000)
        self.assertIn('failure_mechanism', request['evidence']['problems'][0])
        self.assertEqual(len(packet['round_overview']), 204)
        from dual_evo.evidence_pack import cases
        self.assertEqual(len(list(cases(request['evidence']))), 9)
        for row in cases(request['evidence']):
            self.assertIn(row['task_id']+'/4', [s['ref'] for s in row['steps']])
