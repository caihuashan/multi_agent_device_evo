"""Standalone memory tests. Run from dsh_complex with python3 -B -m unittest discover -s test."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

from dsh_memory import Analyzer, ExperienceMemory, organize
from dsh_memory.wiki_synthesis import synthesis


class MemoryTest(unittest.TestCase):
    def test_five_dimensions_without_evolution_engine(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Only the model's task/round/harness response is stubbed. Real Node indexing,
            # prefetch, snapshots, deltas and packet retrieval run from this checkout.
            reader = root / 'induction.mjs'
            reader.write_text("""
                export async function induce({dimension, value}, runs) {
                  if (![...runs].length) throw Error("empty group");
                  return {id: dimension + value, summary: "training lesson", findings: []};
                }
            """)
            config = NS(base_url='http://localhost.invalid', api_key='', model='fixture')

            def analyze(prompt, data, tokens):
                self.assertNotIn('DEV_PRIVATE', json.dumps(data))
                self.assertIn('Analyze paired harness runs', prompt)
                return dict(summary='Observed paired behavior.', evidence=['E1'], counterevidence=[],
                            modules=[dict(path='prompt', summary='Exposure uncertain.')])

            def memory():
                store = ExperienceMemory(root, config, analyzer=Analyzer('fixture', analyze),
                                         internal_memory_mode='in_domain_full', evolution_wiki=False,
                                         pareto_feedback=True, web_search_mode='none')
                store.reader = reader
                return store

            def revision(name):
                return NS(candidate_id=name, bundle_digest=name, draft=NS(parts={'prompt': name, 'policy': None}),
                          changed_modules=[{'path': 'prompt', 'op': 'modified'}])

            def archive(rev, phase, number):
                dev = phase == 'pareto'
                tid = 'DEV_PRIVATE' if dev else 'train-id'
                result = dict(task_id=tid, passed=dev and rev.candidate_id == 'H1',
                              run_id=f'{phase}-{number}-{tid}', score=0)
                task = dict(task_id=tid, domain='demo', prompt='Read the identifier', split='val' if dev else 'train')
                row = dict(schema='dualevo.trajectory_record/v1', backend='dsh', phase=phase, round_idx=number,
                           candidate_id=rev.candidate_id, bundle_digest=rev.bundle_digest, task=task,
                           eval_result=result, parsed=dict(steps=[], verifier_summary='Mismatch', final_assistant_text=''),
                           raw_trajectory=[])
                path = root / (result['run_id'] + '.jsonl')
                path.write_text(json.dumps(row) + '\n')
                if dev:
                    rev.pareto_summary = NS(results=[NS(**result)])
                    rev.pareto_archive = path
                return path

            h0, h1 = revision('H0'), revision('H1')
            store = memory()
            first = archive(h0, 'stream', 1)
            with store.prefetch(first):
                store.ingest(first)
            prepared = store.prepare(first, h0, 'demo', 1)
            store.materialize(prepared, dict(proposal_mode='joint', selected=[]))
            store.commit(prepared, h0)
            self.assertEqual(len(list(store.recall(phase='stream'))), 1)
            before = archive(h0, 'pareto', 0)
            after = archive(h1, 'pareto', 1)
            store = memory()
            with self.assertRaises(ValueError):
                store.resume(after)
            store.resume(first)
            store.ingest(before)
            store.ingest(after)
            store.record_screen(1, h0, [(h1, dict(component='prompt', value='Check the identifier'))])
            second = archive(h1, 'stream', 2)
            store.ingest(second)
            prepared = store.prepare(second, h1, 'demo', 1)
            selected = [dict(direction_id='a', task_ids=['train-id'], protect_task_ids=[])]
            report = store.materialize(prepared, dict(proposal_mode='joint', selected=selected))
            store.commit(prepared, h1)
            self.assertEqual(set(report['memory_audit']['c3_counts']),
                             {'task', 'round', 'harness', 'stream_delta', 'pareto_delta'})
            packet = report['directions']['a']
            self.assertNotIn('DEV_PRIVATE', json.dumps(packet))
            self.assertNotIn('c4_wiki', packet)
            attempts = organize(packet)['global_lessons']['historical_attempts']
            self.assertEqual({a['source']: a['net'] for a in attempts}, {'D_stream': 0, 'D_pareto': 1})
            self.assertEqual(len(list(store.recall())), 4)
            with self.assertRaises(ValueError):
                store.commit(prepared, h1)

    def test_wiki_receives_native_c3_fields(self):
        finding = dict(claim='Identifiers lost leading zeros', when_to_apply='reading CSV',
                       action='read as text', stop_condition='IDs match', target_component='tool',
                       confidence='high', evidence=['trace/1'], counterevidence=['trace/2'])
        report = dict(overview=[dict(task_id='f')], wiki={'pages': {}}, groups=[
            dict(dimension='task', value='f', llm_summary={'findings': [finding]})])
        def check(prompt, payload, tokens):
            self.assertEqual(payload['failures'][0]['findings'], [finding])
            return {'patterns': []}
        synthesis(report, [], Analyzer('fixture', check), {'g': ['f']}, [], lambda t, s: 0)
        self.assertEqual(report['wiki']['synthesis_audit']['fallback_batches'], 0)
