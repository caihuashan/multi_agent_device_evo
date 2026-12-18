import json
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from dual_evo.dsh_backend import _check_edit, NativeResources, Revision
from dual_evo.evidence_pack import build_pack, cases
from dual_evo.proposal_wiki import build_routes, routed_evidence


def report(n=10):
    return dict(round_id=2, groups=[], wiki={'pages': {}}, overview=[
        dict(task_id=str(i), outcome='failure' if i<n else 'success', goal='Export values',
             verifier='Bad output', group='records', key_step=dict(ref=f'step{i}',action='read'))
        for i in range(n+1)])


def pattern(ids, control, attempts=None):
    return dict(mechanism='identifier conversion ' + ids[0], trigger='Reading the source',
                failures=ids, controls=[control], difference='Success preserved the raw value',
                limits='Only for identifiers', attempts=attempts or [])


def packet(snapshot, window, history):
    rows = [dict(task_id=t, run_id='r-'+t, outcome=outcome, steps=[dict(ref='step'+t)])
            for outcome,key in [('failure','task_ids'),('success','protect_task_ids')]
            for t in window[key]]
    return dict(round_statistics=dict(total=len(snapshot['overview'])), route=window['route'],
                c4_wiki=routed_evidence(snapshot['wiki'], window), comparison=rows,
                c3_interventions=history, c3_summaries=[dict(dimension='task_id',value=window['task_ids'][0],summary='Typed IDs')],
                evidence={'failures':['RAW-NEVER-SEND']}, round_overview=snapshot['overview'])


class ProblemPackets(TestCase):
    def test_retrieval_budget_keeps_highest_ranked_whole_cards_per_problem(self):
        problems = [dict(problem_id=str(i), failure_cases=[], success_cases=[],
                         retrieved_knowledge=[dict(id=f"{i}-{j}", mechanism="verify " * 500) for j in range(3)])
                    for i in range(2)]
        data, audit = build_pack("system", dict(resources={}, evidence=dict(
            problems=problems, global_lessons={})), 24000)
        self.assertLessEqual(audit["fields"]["retrieved_knowledge"], 3000)
        self.assertEqual(audit["visible_retrieval_ids"], ["0-0", "1-0"])
        for i, problem in enumerate(data["evidence"]["problems"]):
            self.assertEqual(problem["retrieved_knowledge"], problems[i]["retrieved_knowledge"][:1])

    def test_visible_r1_sources_follow_final_budget(self):
        cards = [dict(id=kind, mechanism="Independent check", sources=[
            dict(route="R1", id="source-"+kind, source_kind=kind, card_id="card-"+kind, snapshot="frozen")
        ]) for kind in ("K1", "K2", "K3", "K4")]
        cards[-1]["mechanism"] *= 2000
        packet = dict(problems=[dict(problem_id="P1", failure_cases=[], success_cases=[],
                                     retrieved_knowledge=cards)], global_lessons={})
        _, audit = build_pack("system", dict(evidence=packet), 24000)
        self.assertEqual([s["source_kind"] for s in audit["visible_r1_sources"]], ["K1", "K2", "K3"])

    def test_retrieval_pack_never_cuts_counterexamples(self):
        limit = "Limited coverage. " * 15 + "One intervention regressed."
        card = dict(id="example", principle="Check outputs.", applicability="When files are written.",
                    mechanism="Compare outputs. " * 1500, verification="Read the artifact.", limitations=limit,
                    sources=[dict(route="R2", id="ref", url="https://example.org")])
        packet = dict(problems=[dict(problem_id="P1", failure_cases=[], success_cases=[],
                                     retrieved_knowledge=[card])], global_lessons={})
        data, audit = build_pack("system", dict(evidence=packet), 24000)
        short, = data["evidence"]["problems"][0]["retrieved_knowledge"]
        self.assertEqual(short, {k:v for k,v in card.items() if k != "mechanism"})
        self.assertEqual(audit["compacted_retrieval_ids"], ["example"])
        self.assertIn("mechanism", card)

    def test_shared_c4_allowance_keeps_intact_cards_and_steps(self):
        kinds = ('task', 'model', 'harness', 'intervention')
        wiki = {k: [dict(id=k+str(i), knowledge='text ' * 950) for i in range(9)] for k in kinds}
        case = dict(task_id='1', outcome='failure', steps=[dict(ref='intact')])
        evidence = dict(problems=[dict(failure_cases=[case], success_cases=[])], global_lessons=dict(wiki=wiki))
        data, audit = build_pack('system', dict(resources={}, evidence=evidence), 24000)
        self.assertGreater(audit['original'], 24000)
        self.assertFalse(audit['over_budget'])
        self.assertEqual(set(audit['visible_c4_ids']), set(kinds))
        self.assertTrue(all(ids[0] == k+'0' for k, ids in audit['visible_c4_ids'].items()))
        self.assertEqual(next(cases(data['evidence']))['steps'], case['steps'])
        self.assertEqual(len(wiki['model']), 9)

    def test_six_routes_and_shared_history(self):
        r = report()
        hist = [dict(candidate_id='old', paths=['prompt'], component='prompt', net=0, gains=0, losses=0,
                     mechanism='insist on retries', source='D_pareto')]
        attempt = dict(id='old', lesson='Retrying cannot detect a silent formatting error.')
        patterns = [pattern(ids,'10',[attempt] if i==0 else []) for i,ids in enumerate([
                    ['0','1','2','3'],['4','5','6'],['7','8'],['9']])]
        with patch('dual_evo.wiki_synthesis._ask',return_value={'patterns': patterns}) as ask:
            routes = build_routes(r, hist, 6, NS(model='gpt-6.2-sol'))
        ask.assert_called_once()
        self.assertEqual([w['route'] for w in routes], ['focus']*4 + ['alternative','cross_problem'])
        self.assertEqual(len(set(w['task_ids'][0] for w in routes[:4])), 4)
        self.assertEqual(routes[4]['task_ids'], routes[0]['task_ids'])
        p = packet(r, routes[-1], hist)
        data, audit = build_pack('system', dict(resources={},evidence=p),24000)
        wire = data['evidence']
        self.assertFalse(audit['over_budget'])
        self.assertEqual(len(wire['problems']), 4)
        self.assertEqual(len(list(cases(wire))), 5)
        self.assertEqual(sum(len(item['success_cases']) for item in wire['problems']),1)
        first = wire['problems'][0]
        self.assertEqual(first['affected_tasks']['count'],4)
        self.assertEqual(first['historical_attempts'][0]['interpretations'][0]['lesson'],attempt['lesson'])
        self.assertEqual(first['failure_cases'][0]['task_summary'], 'Typed IDs')
        self.assertNotIn('RAW-NEVER-SEND',json.dumps(wire))
        self.assertNotIn('round_overview',wire)
        self.assertNotIn('comparison',wire)
        self.assertNotIn('task_summary',p['comparison'][0])

    def test_bad_synthesis_cannot_inject_or_drop_tasks(self):
        for bad in (pattern(['0'],'unknown'),pattern(['2'],'2'),pattern(['1'],'2',[dict(id='test',lesson='bad')]),
                    pattern(['0','0'],'2')):
            r = report(2)
            with patch('dual_evo.wiki_synthesis._ask',return_value={'patterns':[bad]}):
                routes = build_routes(r, [], 1, NS(model='fixture'))
            self.assertCountEqual(routes[0]['task_ids'],['0','1'])
            self.assertEqual(r['wiki']['synthesis_audit']['fallback_batches'],1)
            self.assertEqual(r['wiki']['synthesis_audit']['fallback_failures'],2)
            self.assertNotIn('bad',json.dumps(r['wiki']['failure_patterns']))

    def test_batches_merge_and_preserve_coverage(self):
        r = report(199)
        def synth(model,instruction,payload,tokens):
            self.assertLessEqual(len(payload['failures']),12)
            row = pattern([c['id'] for c in payload['failures']],'199')
            row['mechanism'] = 'Implicit conversion'
            return {'patterns':[row]}
        with patch('dual_evo.wiki_synthesis._ask',side_effect=synth) as ask:
            routes = build_routes(r, [], 6, NS(model='fixture'))
        self.assertEqual(ask.call_count,17)
        self.assertEqual(r['wiki']['failure_patterns'][0]['count'],199)
        self.assertEqual(len({t for window in routes for t in window['task_ids']}),36)
        self.assertTrue(all(len(w['task_ids'])<=6 for w in routes))

    def test_tied_matches_allow_alternative_positive_case(self):
        r = report(2)
        r['overview'].append(dict(r['overview'][-1], task_id='3'))
        with patch('dual_evo.wiki_synthesis._ask', return_value={'patterns':[pattern(['0','1'],'3')]}) as ask:
            routes = build_routes(r, [], 1, NS(model='fixture'))
        self.assertEqual({row['id'] for row in ask.call_args.args[2]['successes']}, {'2','3'})
        self.assertEqual(routes[0]['protect_task_ids'][0], '3')
        self.assertEqual(r['wiki']['synthesis_audit']['fallback_batches'], 0)

    def test_cite_only_visible_steps(self):
        parent = Revision('H0','seed',NativeResources({'prompt':'old'}),'seed')
        evidence = dict(comparison=[dict(task_id='f',outcome='failure',steps=[{'ref':'f'}]),
                                   dict(task_id='s',outcome='success',steps=[{'ref':'s'}])],
                        round_overview=[dict(outcome='failure',key_step={'ref':'hidden'})])
        data,_ = build_pack('system',dict(resources={},evidence=evidence),24000)
        answer = dict(component='prompt',direction='verify',rationale='protect success',value='new')
        for refs in (['f'],['hidden','s'],['f','s','unknown']):
            with self.assertRaisesRegex(ValueError,'Cite a step'):
                _check_edit(parent,dict(answer,evidence_refs=refs),data['evidence'],True)
        _check_edit(parent,dict(answer,evidence_refs=['f','s']),data['evidence'],True)

