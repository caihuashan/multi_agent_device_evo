import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from dual_evo.cli import _default_lily_repo, run_mock_domain


SIGNATURE = {"roles": ["stored_record"], "goals": ["persist_change"],
             "observations": ["ack_without_readback"], "operations": ["verify_state"],
             "failures": ["missing_confirmation"], "acceptance": ["state_readback"]}


def task_findings(items):
    ref = next((item["run"] for item in items if "run" in item), None)
    if ref is None:
        return items[0]["findings"]
    return [{"claim": "Confirm the requested state.", "when_to_apply": "After an operation",
             "action": "Reread persisted state.", "stop_condition": "Expected state is visible.",
             "target_component": "workflow", "confidence": "medium",
             "evidence": [ref], "counterevidence": []}]


def wiki_answer(items):
    ids = [item["id"] for item in items]
    if len({item.get("task_id") for item in items}) < 2 and not any(item.get("kind") == "compact_page" for item in items):
        return {"topics": [], "pending": ids}
    return {"topics": [{"members": ids, "title": "When should results be reread?",
             "applicable_conditions": "State can be inspected.", "observed_approaches": "Read operation result.",
             "problem_signature": "Return value alone may be partial.",
             "acceptance_conditions": "Inspect persisted state.", "limits": "State must be readable."}],
            "pending": []}


class StreamMemoryLoopTest(unittest.TestCase):
    def test_two_rounds_through_native_executor_and_gate(self):
        proposals = []
        plans = []
        dimensions = []
        wiki_calls = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                messages = body["messages"]
                if len(messages) == 2:
                    group = json.loads(messages[1]["content"])
                    if "evidence" in group and "parent" in group:
                        plans.append(group)
                        current = [card["stream"] for card in group["evidence"] if "stream" in card]
                        failures = [r["task_id"] for r in current if r["outcome"] == "failure"]
                        passed = [r["task_id"] for r in current if r["outcome"] == "success"]
                        answer = {"directions": [{"title": "Check persisted state", "rationale": "Readback gap",
                                                  "task_ids": failures[:1], "protect_task_ids": passed[:1]}]}
                    elif "claim" in group or "problem_signature" in group:
                        answer = SIGNATURE
                    elif "items" in group and "index" in group["items"][0]:
                        answer = {"items": [{"index": d["index"], **SIGNATURE} for d in group["items"]]}
                    elif "counterexample_candidates" in group:
                        wiki_calls.append(group)
                        answer = wiki_answer(group["items"])
                    else:
                        dimensions.append(group["dimension"])
                        findings = []
                        if group["dimension"] == "task_id":
                            findings = task_findings(group["items"])
                        answer = {"summary": "Read source observations before finalizing.", "findings": findings}
                else:
                    proposals.append(messages[0]["content"])
                    packet = json.loads(next(line for line in proposals[-1].splitlines()
                                             if line.startswith('{"failure_run_ids"')))
                    refs = [run["steps"][-1]["ref"] for run in packet["comparison"] if run["steps"]]
                    answer = {"evidence_refs": refs, "rationale": "Check the result before completing.",
                              "prompt_section": "Verify the requested outcome before reporting completion."}
                content = json.dumps({"choices": [{"message": {"content": json.dumps(answer)}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, tempfile.TemporaryDirectory() as tmp:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(server.shutdown)
            root = Path(tmp)
            index = root / "foreign.json"
            index.write_text(json.dumps({"schema": "wiki-structure/v1", "domain": "source",
                "entries": [{"topic_id": "foreign-topic", "task_ids": ["alpha", "beta"],
                    "families": ["alpha", "beta"], "signature": SIGNATURE, "title": "Persistent state",
                    "observed_approaches": "Reopened an artifact", "acceptance_conditions": "Read back",
                    "limits": "Observable state only", "example_refs": ["trace/foreign/1"], "counterevidence_refs": []}]}))
            url = f"http://127.0.0.1:{server.server_port}/v1"
            # Use one deterministic provider on both sides of the real Node/Python boundary.
            with patch.dict(os.environ, DSH_CROSS_DOMAIN_INDEXES=json.dumps([str(index)]), DSH_SUMMARY_BASE_URL=url, DSH_SUMMARY_MODEL="test",
                            DSH_SUMMARY_API="chat/completions", DSH_SUMMARY_API_KEY=""):
                report = run_mock_domain(
                    domain="dbbench", layer_mode="C0+C1", consolidation_mode="stream_memory",
                    rounds=2, proposals_per_round=2, output_dir=root,
                    lily_repo=_default_lily_repo(), proposer_base_url=url, proposer_api_key="dummy",
                )
            server.shutdown()
            thread.join()
            from dual_evo.trajectory_bank import recall
            archive = report["trajectory_archive"]
            bank_path = Path(archive["memory_bank"])
            expected_ids = []
            for sweep in archive["sweeps"]:
                source = Path(archive["trajectories_dir"]) / sweep["file"]
                for line in source.read_text().splitlines():
                    row = json.loads(line)
                    result = row["eval_result"]
                    rid = result["run_id"]
                    expected_ids.append(rid)
                    found, = recall(bank_path, phase=row["phase"], round_id=row["round_idx"],
                                    task_id=row["task"]["task_id"], harness_id=row["bundle_digest"],
                                    run_id=rid, outcome="success" if result["passed"] else "failure", full=True)
                    self.assertEqual(found["record"], row)
            self.assertCountEqual([r["run_id"] for r in recall(bank_path)], expected_ids)
            self.assertTrue(list(recall(bank_path, phase="pareto", round_id=0, candidate_id="phi_0_seed")))
            for log in report["round_logs"]:
                for gate in log["gate_decisions"]:
                    self.assertTrue(list(recall(bank_path, phase="pareto", round_id=log["round_idx"],
                                                candidate_id=gate["candidate_id"])))
            logs = report["round_logs"]
            self.assertEqual(len(logs), 2)
            self.assertTrue(any(log["gate_decisions"] for log in logs))
            decisions = [p for log in logs for p in log["stream_proposal_decisions"] if p["components"]]
            self.assertTrue(decisions)
            self.assertTrue(all(p["components"] == ["P"] and p["step_refs"] for p in decisions))
            self.assertEqual(logs[1]["mounted_base_before_round"], logs[0]["mounted_base_after_round"])
            self.assertEqual(len(plans), len(proposals))
            self.assertTrue(proposals)
            self.assertTrue(wiki_calls)
            self.assertTrue(any('"cross_domain_pages"' in p and "foreign-topic" in p for p in proposals))
            self.assertTrue(any('"wiki_pages"' in p for p in proposals))
            self.assertTrue(all("Current stream failure trajectories" in prompt for prompt in proposals))
            self.assertTrue({"task_id", "harness_version"}.issubset(dimensions))
            prior_ids = set()
            for idx, log in enumerate(logs, 1):
                rows = [json.loads(s) for s in Path(log["stream_trajectory_file"]).read_text().splitlines()]
                self.assertEqual({r["candidate_id"] for r in rows}, {log["mounted_base_before_round"]})
                ids = {r["eval_result"]["run_id"] for r in rows}
                failures = {r["eval_result"]["run_id"] for r in rows if not r["eval_result"]["passed"]}
                report = json.loads(Path(log["stream_memory_file"]).read_text())
                self.assertEqual(report["round_id"], idx)
                bank_ids = {i for g in report["groups"] for i in g["run_ids"]}
                self.assertEqual(bank_ids, prior_ids | ids)
                self.assertTrue(report["wiki"]["pages"])
                self.assertEqual(report["wiki"]["domain"], "dbbench")
                for packet in report["directions"].values():
                    [match] = packet["cross_domain_pages"]
                    self.assertEqual(match["source_domain"], "source")
                    self.assertIn(match["target_refs"][0].split("/")[1], bank_ids)
                for clue in report["wiki"]["clues"].values():
                    self.assertTrue(all(ref.split("/")[1] in bank_ids for ref in clue["evidence"]))
                prior_ids = bank_ids
                seen = [i for p in report["directions"].values() for i in p["failure_run_ids"]]
                self.assertEqual(set(report["planning"]["selected"][0]["task_ids"]),
                                 {r["task"]["task_id"] for r in rows if r["eval_result"]["run_id"] in seen})
                self.assertEqual(len(seen), min(1, len(failures)))
                cards = plans[idx - 1]["evidence"]
                self.assertEqual({c["stream"]["run_id"] for c in cards if "stream" in c}, ids)
                self.assertTrue(any("wiki" in c for c in cards))
                self.assertTrue(any("harness" in c for c in cards))
                self.assertTrue(all("task_memory" in c for c in cards if "stream" in c))
                for packet in report["directions"].values():
                    self.assertTrue(packet["two_stage"])
                    expected = set(ids) - failures
                    if expected:
                        self.assertTrue(expected.intersection(packet["success_run_ids"]))
                    self.assertTrue(all(run["run_id"] in bank_ids for run in packet["comparison"]))
                self.assertFalse(log["orthogonal_directions"][0]["target_components"])
                self.assertIsNone(log["merge_audit"])
                if failures:
                    self.assertTrue(log["gate_decisions"] or log["validation_errors"])

    def test_per_task_summaries_stream_concurrently_with_d_stream_and_skip_duplicate_calls(self):
        from collections import Counter as CallCounter
        from dual_evo.benchmarks.dbbench.evaluator import DBBenchEvaluator
        from dual_evo.stream_memory import StreamMemory

        state_lock = threading.Lock()
        first_summary_seen = {1: threading.Event(), 2: threading.Event()}
        arrivals_by_round = CallCounter()
        in_flight_by_round = CallCounter()
        overlap_verified = {}
        in_formal_plan = {"value": False}
        task_calls_in_prefetch = CallCounter()
        task_calls_in_formal_plan = CallCounter()
        harness_calls_in_formal_plan = CallCounter()
        wiki_calls_in_formal_plan = CallCounter()
        post_stream_violations = []
        active_round = {"value": 0}


        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                messages = body["messages"]
                if len(messages) == 2:
                    group = json.loads(messages[1]["content"])
                    if "evidence" in group and "parent" in group:
                        current = [card["stream"] for card in group["evidence"] if "stream" in card]
                        failures = [r["task_id"] for r in current if r["outcome"] == "failure"]
                        passed = [r["task_id"] for r in current if r["outcome"] == "success"]
                        answer = {"directions": [{"title": "Check persisted state", "rationale": "Readback gap",
                                                  "task_ids": failures[:1], "protect_task_ids": passed[:1]}]}
                    elif "claim" in group or "problem_signature" in group:
                        answer = SIGNATURE
                    elif "items" in group and "index" in group["items"][0]:
                        answer = {"items": [{"index": d["index"], **SIGNATURE} for d in group["items"]]}
                    elif "counterexample_candidates" in group:
                        with state_lock:
                            r_now = active_round["value"]
                            if in_flight_by_round[r_now] > 0 or not in_formal_plan["value"]:
                                post_stream_violations.append(("wiki_before_stream_end", r_now))
                            wiki_calls_in_formal_plan[r_now] += 1
                        answer = wiki_answer(group["items"])
                    else:
                        dim = group["dimension"]
                        max_round = max(
                            (i["round"] for i in group["items"] if "round" in i),
                            default=0,
                        )
                        if dim == "task_id":
                            with state_lock:
                                r_now = max_round or active_round["value"]
                                if in_formal_plan["value"]:
                                    task_calls_in_formal_plan[(r_now, group["value"])] += 1
                                else:
                                    task_calls_in_prefetch[(r_now, group["value"])] += 1
                            if max_round in first_summary_seen:
                                first_summary_seen[max_round].set()
                        elif dim == "harness_version":
                            with state_lock:
                                r_now = max_round or active_round["value"]
                                if in_flight_by_round[r_now] > 0 or not in_formal_plan["value"]:
                                    post_stream_violations.append(("harness_before_stream_end", r_now))
                                harness_calls_in_formal_plan[r_now] += 1
                        findings = []
                        if dim == "task_id":
                            findings = task_findings(group["items"])
                        answer = {"summary": "Read source observations before finalizing.", "findings": findings}
                else:
                    packet = json.loads(next(line for line in messages[0]["content"].splitlines()
                                             if line.startswith('{"failure_run_ids"')))
                    refs = [run["steps"][-1]["ref"] for run in packet["comparison"] if run["steps"]]
                    answer = {"evidence_refs": refs, "rationale": "Check the result before completing.",
                              "prompt_section": "Verify the requested outcome before reporting completion."}
                content = json.dumps({"choices": [{"message": {"content": json.dumps(answer)}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)

        orig_eval_single = DBBenchEvaluator.evaluate_single_task

        def wrapped_eval_single(ev_self, task, *, bundle_digest, bundle_resolver=None):
            round_id = (task.metadata or {}).get("round")
            is_d_stream = task.split == "train" and round_id in (1, 2)
            order = -1
            if is_d_stream:
                with state_lock:
                    active_round["value"] = round_id
                    order = arrivals_by_round[round_id]
                    arrivals_by_round[round_id] += 1
                    in_flight_by_round[round_id] += 1
            try:
                out = orig_eval_single(ev_self, task, bundle_digest=bundle_digest, bundle_resolver=bundle_resolver)
                # Hold exactly one D_stream task per round until an earlier sibling's summary request hits the LLM server.
                if is_d_stream and order == 1:
                    saw_live_summary = first_summary_seen[round_id].wait(timeout=10.0)
                    with state_lock:
                        overlap_verified[round_id] = saw_live_summary
                return out
            finally:
                if is_d_stream:
                    with state_lock:
                        in_flight_by_round[round_id] -= 1

        orig_plan = StreamMemory.plan

        def wrapped_plan(mem_self, *p_args, **p_kwargs):
            with state_lock:
                in_formal_plan["value"] = True
            try:
                return orig_plan(mem_self, *p_args, **p_kwargs)
            finally:
                with state_lock:
                    in_formal_plan["value"] = False

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, tempfile.TemporaryDirectory() as tmp:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(server.shutdown)
            root = Path(tmp)
            url = f"http://127.0.0.1:{server.server_port}/v1"
            with (
                patch.object(DBBenchEvaluator, "evaluate_single_task", wrapped_eval_single),
                patch.object(StreamMemory, "plan", wrapped_plan),
                patch.dict(
                    os.environ,
                    DSH_CROSS_DOMAIN_INDEXES="[]",
                    DSH_SUMMARY_BASE_URL=url,
                    DSH_SUMMARY_MODEL="test",
                    DSH_SUMMARY_API="chat/completions",
                    DSH_SUMMARY_API_KEY="",
                ),
            ):
                run_mock_domain(
                    domain="dbbench", layer_mode="C0+C1", consolidation_mode="stream_memory",
                    rounds=2, proposals_per_round=2, concurrency=4, output_dir=root,
                    lily_repo=_default_lily_repo(), proposer_base_url=url, proposer_api_key="dummy",
                )
            server.shutdown()
            thread.join()

        self.assertEqual(overlap_verified, {1: True, 2: True})
        self.assertEqual(post_stream_violations, [])
        self.assertTrue(task_calls_in_prefetch)
        self.assertEqual(dict(task_calls_in_formal_plan), {})
        self.assertEqual(set(harness_calls_in_formal_plan.keys()), {1, 2})
        self.assertTrue(wiki_calls_in_formal_plan)


class PlanningBoundaryTest(unittest.TestCase):
    def test_all_pass_abstention_and_training_id_validation(self):
        from types import SimpleNamespace
        from dual_evo.stream_planning import select_directions
        from dual_evo.types import BundleDraft

        parent = SimpleNamespace(candidate_id="H0", bundle_digest="h0", draft=BundleDraft(),
                                 rationale="seed", step_mutated_components=[])
        overview = [{"task_id": "task1", "run_id": "first", "group": "g", "outcome": "success"}]
        report = {"overview": overview, "round_id": 1, "wiki": {"pages": {}}, "groups": [{
            "dimension": "task_id", "value": "task1",
            "llm_summary": {"id": "s1", "summary": "state", "findings": []}}]}
        with patch("dual_evo.stream_planning._ask") as model:
            self.assertFalse(select_directions(model, report, parent, "dbbench", 2)[0])
            model.assert_not_called()
            overview[0]["outcome"] = "failure"
            model.return_value = {"directions": []}
            self.assertFalse(select_directions(model, report, parent, "dbbench", 2)[0])
            model.return_value = {"directions": [dict(title="Repair", rationale="Contrast outcomes",
                                                      task_ids=["held-out"], protect_task_ids=[])]}
            with self.assertRaisesRegex(ValueError, "task_ids"):
                select_directions(model, report, parent, "dbbench", 2)

    def test_large_sweep_reviews_every_case_before_global_selection(self):
        from types import SimpleNamespace
        from dual_evo.stream_planning import select_directions
        from dual_evo.types import BundleDraft

        rows = [dict(task_id=str(i), run_id=f"r{i}", group="g", outcome="failure" if i == 4 else "success",
                     goal="x" * 300) for i in range(25)]
        report = {"overview": rows, "round_id": 1, "wiki": {"pages": {}}, "groups": [
            {"dimension": "task_id", "value": r["task_id"],
             "llm_summary": {"id": "s"+r["task_id"], "summary": "Result", "findings": []}} for r in rows]}
        parent = SimpleNamespace(candidate_id="inc", bundle_digest="h", draft=BundleDraft(),
                                 rationale="previous edit", step_mutated_components=["U"])
        seen = []
        def answer(proposer, instruction, payload, tokens):
            if isinstance(payload, list):
                seen.extend(c["stream"]["run_id"] for c in payload)
                return {"review": "Failure on task 4, protect passing task 7"}
            self.assertTrue(all("review" in c for c in payload["evidence"]))
            return {"directions": [dict(title="Recovery", rationale="Protect known working decisions",
                                        task_ids=["4"], protect_task_ids=["7"])]}
        with patch("dual_evo.stream_planning._ask", side_effect=answer):
            directions, audit = select_directions(None, report, parent, "coding", 1, budget=4000)
        self.assertCountEqual(seen, [r["run_id"] for r in rows])
        self.assertEqual(directions[0].target_components, [])
        self.assertEqual(audit["selected"][0]["protect_task_ids"], ["7"])
