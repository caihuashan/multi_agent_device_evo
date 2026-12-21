import unittest
from types import SimpleNamespace as S
from dual_evo.dsh_screening import (
    UpstreamFailure, confirm_accuracy, distinct_proposal, failure_kind, paired_results,
    proposal_slots, retry_infrastructure, screen_candidate,
)
from dual_evo.pareto import MonotonicHoldoutGate


def version(marks, tokens):
    rows = [S(task_id=str(i), passed=b) for i, b in enumerate(marks)]
    return S(known_usage=True, pareto_summary=S(results=rows, mean_instance_score=sum(marks)/len(marks),
                                               mean_total_tokens=tokens))


class ScreeningTest(unittest.TestCase):
    def test_robot_cost_breaks_delivery_ties_without_token_comparison(self):
        seed = version([True, False], 5)
        seed.pareto_telemetry = {'mean_cost_cny': 1200}
        child = version([True, False], 8)
        child.known_usage = False
        for cost, accepted in ((1170, True), (1200, False), (None, False)):
            child.pareto_telemetry = {'mean_cost_cny': cost}
            decision = screen_candidate(MonotonicHoldoutGate(), child, seed, seed)
            self.assertEqual(decision['advance_to_next_round'], accepted)
        child = version([False, False], 1)
        child.pareto_telemetry = {'mean_cost_cny': 1000}
        self.assertFalse(screen_candidate(MonotonicHoldoutGate(), child, seed, seed)['advance_to_next_round'])

    def test_recovery_is_distinct_from_seed_gain(self):
        seed = version([True, True, False], 9)
        candidate = version([True, True, False], 7)
        decision = screen_candidate(MonotonicHoldoutGate(), candidate, version([True, False, False], 9), seed)
        self.assertTrue(decision["advance_to_next_round"])
        self.assertFalse(decision["needs_confirmation"])
        self.assertFalse(decision["accuracy_gain_vs_h0"])
        self.assertTrue(screen_candidate(MonotonicHoldoutGate(), candidate, seed, seed)["efficiency_gain"])
        with self.assertRaises(ValueError):
            paired_results(candidate, version([True], 1))

    def test_three_replicates(self):
        self.assertTrue(confirm_accuracy([{"net":1},{"net":0},{"net":2}]))
        self.assertFalse(confirm_accuracy([{"net":1},{"net":0},{"net":0}]))

    def test_errors_and_retry(self):
        event = {"event":{"type":"turn/end","data":{"reason":{"kind":"error","error":{
            "code":"SERVER","message":"OpenAI API error (502): service unavailable"}}}}}
        self.assertEqual(failure_kind([event]),"infra_error")
        self.assertEqual(failure_kind([event],timeout=True),"task_timeout")
        calls = []
        def run():
            calls.append(1)
            if len(calls) == 1:
                raise UpstreamFailure("bad gateway")
            return 31
        self.assertEqual(retry_infrastructure(run, pause=lambda _:None),31)
        self.assertEqual(len(calls),2)

    def test_spare_slots_and_duplicate_rejection(self):
        self.assertEqual(list(proposal_slots(["a","b"],4)),
                         [("a",""),("b",""),("a","_alt2"),("b","_alt2")])
        prior = {"component":"skill","value":{"a":"b"},"mechanism":"verify source"}
        def ask(*args):
            return dict(prior)
        self.assertTrue(distinct_proposal(ask,None,"",{},[prior])["abstain"])
