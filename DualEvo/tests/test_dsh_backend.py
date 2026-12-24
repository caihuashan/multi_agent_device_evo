"""Native DSH execution with local scripted model endpoints. Set DSH_SMOKE_OUTPUT to keep the run."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from dual_evo.cli import main
from dual_evo.trajectory_bank import recall
from dual_evo.dsh_backend import (COMPLEX_EDIT, DshRuntime, NativeResources, Revision,
                                  apply_resource_edit, propose, project)


STRUCTURAL_SIGNATURE = {
    "roles": ["source_record"], "goals": ["preserve_representation"],
    "observations": ["leading_zero_loss"], "operations": ["compare_values"],
    "failures": ["lossy_conversion"], "acceptance": ["verbatim_match"],
}
TASK_DECISION = {
    "claim": "Preserve the observed identifier.", "when_to_apply": "Reading a record",
    "action": "Inspect the source identifier.", "stop_condition": "Exact source match",
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/responses" and "tools" in body:
            query = body["input"][-1]["content"]
            self.server.search_queries.append(query)
            layer = "structure" if query.startswith("software engineering verification pattern") else "content"
            result = {"results": [{"url": f"https://docs.example.test/{layer}",
                                   "snippet": "Compare the complete literal representation before accepting it."}]}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())
            return
        messages = body["messages"]
        if body["model"] == "native-executor-fixture":
            observed = [m for m in messages if m["role"] == "tool"]
            tools = {t["function"]["name"] for t in body.get("tools", [])}
            if 'marsi_read' in tools:
                self.server.designer_tools.append(tools)
                actions = [('marsi_read', {'key': 'design'})]
                from dual_evo.physical import ROOT
                hardware = json.loads((ROOT/'examples/example.json').read_text())
                if 'Audit the bill' in str(messages[0]):
                    hardware['cars'][0]['sensor_on'] = None
                actions.append(('marsi_edit', {'changes': json.dumps({'hardware': hardware})}))
                if 'trial required' in str(messages):
                    actions.append(('marsi_test', {'profile': 'flat'}))
                actions.append(('marsi_submit', {'note': 'Ready'}))
                if len(observed) < len(actions):
                    name, args = actions[len(observed)]
                    delta = {'tool_calls': [{'index': 0, 'id': f'marsi-{len(observed)}', 'type': 'function',
                                             'function': {'name': name, 'arguments': json.dumps(args)}}]}
                else:
                    delta = {'content': 'Finished'}
            elif "diag_identifier" in tools and not observed:
                delta = {"tool_calls": [{"index": 0, "id": "diag-1", "type": "function",
                         "function": {"name": "diag_identifier", "arguments": "{}"}}]}
            elif not observed:
                delta = {"tool_calls": [{"index": 0, "id": "read-1", "type": "function",
                         "function": {"name": "read", "arguments": '{"file_path":"record.txt"}'}}]}
            else:
                import re
                value = re.search(r"VALUE=([a-zA-Z0-9]+)", json.dumps(observed[-1])).group(1)
                system = str(messages[0]["content"]).lower()
                if value.isnumeric() and "leading zero" not in system and "diag_identifier" not in tools:
                    value = str(int(value))
                if value.isalpha() and "case" not in system:
                    value = value.lower()
                delta = {"content": value}
            self.send_response(200)
            self.send_header("Content-type", "text/event-stream")
            self.end_headers()
            for part, reason in [(dict(role="assistant", **delta), None), ({}, "tool_calls" if "tool_calls" in delta else "stop")]:
                packet = {"id": "fixture", "model": body["model"], "object": "chat.completion.chunk",
                          "created": 1, "choices": [{"index": 0, "delta": part, "finish_reason": reason}]}
                self.wfile.write(("data: " + json.dumps(packet) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return
        payload = json.loads(messages[1]["content"])
        system = messages[0]["content"]
        if "Identify unresolved knowledge gaps" in system:
            reply = dict(gaps=[dict(problem_id="P1", unknown="How to check fidelity?",
                                    concrete="String representation", description="Lossy conversion",
                                    signature=STRUCTURAL_SIGNATURE)])
        elif "Form targeted technical search queries" in system:
            reply = dict(queries=[dict(problem_id="P1", R2="representation conversion verification")])
        elif "Verify and merge retrieval evidence" in system:
            reply = dict(cards=[dict(refs=[payload["results"][0]["id"]], knowledge_type=["K1"],
                                     principle="Preserve representation", applicability="Literal identifiers",
                                     mechanism="Compare original and converted text", verification="Check equality",
                                     limitations="Only for text")])
        elif "Encode a decision description" in system:
            self.server.profile_inputs.append(payload)
            reply = STRUCTURAL_SIGNATURE
        elif "technical documentation search query" in system:
            self.server.content_inputs.append(payload)
            reply = {"query": "string identifier conversion leading zeros"}
        elif "technical clue" in system:
            reply = {"claim": "String conversion may drop leading zeros.", "precondition": "Converting a literal token",
                     "verification": "Compare the source spelling.", "source_urls": [payload["hits"][0]["url"]]}
        elif "verification mechanism" in system:
            reply = {"mechanism": "Compare representation before acceptance.", "observable_trigger": "Token conversion",
                     "closure_check": "Verify character equality.", "source_urls": [payload["hits"][0]["url"]]}
        elif "Analyze paired harness runs" in messages[0]["content"]:
            reply = dict(summary="Observed the paired changes.",
                         modules=[dict(path=m["path"], summary="Observed module effect.") for m in payload["modules"]],
                         evidence=["E1"], counterevidence=[])
        elif "Interpret C4 profiles" in messages[0]["content"]:
            card = payload["cards"][0]
            reply = dict(interpretations=[dict(id=card["id"], finding="Observed behavior.",
                limit="Training cases only.", evidence=card["evidence"][:1], counterevidence=[])])
        elif "Compile failure mechanisms" in messages[0]["content"]:
            reply = {"patterns": [dict(failures=[r["id"] for r in payload["failures"]],
                                        controls=[r["id"] for r in payload["successes"]],
                                        mechanism="Representation loss", trigger="Reading an identifier",
                                        difference="A literal copy preserved formatting.", limits="Text values only",
                                        attempts=[])]}
        elif "resources" in payload:
            self.server.edit_prompts.append(system)
            self.server.proposal_packets.append(payload["evidence"])
            parent = payload["resources"]
            refs = [r["steps"][0]["ref"] for p in payload["evidence"]["problems"] for r in p["failure_cases"] + p["success_cases"]]
            if not parent["prompt"]:
                component, value = "prompt", "Preserve case when copying literal identifiers."
            elif "policy" in parent:
                component, value = "tool", {"description": "Read the literal record identifier",
                    "parameters": {}, "timeoutSec": 5, "pythonCode": "print(open('record.txt').read())"}
            else:
                component, value = "tool", {"guidance": {"read": "Preserve leading zeros in digit identifiers."}, "lookups": {}}
            reply = dict(direction="Preserve literal identifier representation", component=component, value=value, evidence_refs=refs, rationale="Preserve verbatim identifiers.")
            if "policy" in parent and component == "tool":
                reply.update(path=["diagnostics", "diag_identifier"], enable_in_phases={"copy": ["diag_identifier"]})
            if 'robot designer' in parent['prompt']:
                reply = dict(direction='Check submissions', component='prompt', evidence_refs=refs,
                             value=parent['prompt']+' Audit the bill before submitting.', rationale='Avoid incomplete designs.')
        elif "parent" in payload:
            raise AssertionError("Native evolution must not issue a separate direction-planning request")
        elif payload.get("dimension") == "harness_module":
            run = payload["items"][0]["run"]
            ref = run if isinstance(run, str) else run["ref"]
            reply = {"summary": "The changed module may have helped preserve identifiers.",
                     "evidence": [ref], "counterevidence": []}
        elif "round_context" in payload:
            cards = payload.get("cards", payload.get("items"))
            self.server.wiki_contexts.append(payload["round_context"])
            reply = {"pages" if "cards" in payload else "topics": [], "pending": [c["id"] for c in cards]}
        elif payload.get("dimension") == "task_id":
            run = payload["items"][0]["run"]
            ref = run if isinstance(run, str) else run["ref"]
            finding = {"evidence": [ref], "counterevidence": [], "action": "Inspect the source identifier."}
            if isinstance(run, str):
                finding.update(TASK_DECISION, confidence="medium", target_component="skill")
            else:
                finding.update(goal="Copy an identifier", trigger="Reading a record", attempt_result="Read a value",
                               stop_or_skip="Exact source match", component="skill", change="Read source",
                               test="Compare source and output")
            reply = {"summary": "Copy the observed identifier.", "findings": [finding]}
        elif "cards" in payload:
            reply = {"pages": [], "pending": [c["id"] for c in payload["cards"]]}
        else:
            reply = {"summary": "Compare the copied identifier with its observed representation.", "findings": []}
        response = json.dumps({"choices": [{"message": {"content": json.dumps(reply)}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(response)


class DshBackendTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('MARSI_E2E'), 'requires Linux, seccomp and OpenCV')
    def test_physical_python_devices(self):
        from contextlib import ExitStack
        from dual_evo.physical import ROOT
        import numpy as np
        with patch.object(sys, 'path', [str(ROOT), *sys.path]):
            from marsi.python_devices import CAT, ProgramError, PythonDevices, Worker

        design = json.loads((ROOT/'designer/initial.json').read_text())
        design['camera.py'] = '''import numpy as np
import cv2
def step(rgb, time_s):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return np.mean(gray), rgb[0, 0, 0], rgb[0, 0, 2], time_s
'''
        design['car_a.py'] = design['car_b.py'] = '''class Controller:
    def __init__(self):
        self.count = 0
    def step(self, time_s, message, age_s, force_n):
        self.count += 1
        return self.count, force_n if force_n is not None else -1
step = Controller().step
'''
        camera = CAT['cameras']['pi2']
        rgb = np.zeros((*camera['render_px'][::-1], 3), dtype=np.uint8)
        rgb[:, :, 0] = 255
        with PythonDevices(camera, 'box', design) as devices:
            self.assertEqual(devices.observe(rgb, 500)[1], (76, 255, 0, .5))
            self.assertEqual(devices.drive(0, None, None, 0), (1, -1))
            self.assertEqual(devices.drive(0, None, 8, 50), (2, 4))
            self.assertEqual(devices.drive(1, None, 1, 50), (1, 1))
            self.assertEqual(devices.drive(1, None, -8, 100), (2, -4))
        for body in ('return 1, 2, 3', 'return float("nan"), 1', 'while True: pass',
                     'open("/dev/null"); return 0, 0'):
            with self.subTest(body=body), ExitStack() as stack:
                worker = Worker(stack, 'car_a.py', 'def step(*args):\n    '+body)
                with self.assertRaises(ProgramError):
                    worker.step([0, None, None, None])

    def test_physical_case_isolation(self):
        from dual_evo.physical import ROOT, validate_tasks
        tasks = json.loads((ROOT/'designer/tasks.json').read_text())
        validate_tasks(tasks)
        cases = tasks['pareto'][0]['grade']
        self.assertEqual(len(cases), 36)
        self.assertEqual(len({case[1] for case in cases}), 36)
        for profile in ('flat', 'loose', 'offcenter', 'carton'):
            for level in ('L1', 'L2', 'L3'):
                self.assertEqual(sum(case[0] == profile and case[2] == level for case in cases), 3)
        with patch.dict(tasks['pareto'][0], grade=[['carton', 500, -1]]):
            with self.assertRaisesRegex(ValueError, 'mass'):
                validate_tasks(tasks)
        tasks['pareto'][0]['grade'] = tasks['stream'][0]['dev']
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            validate_tasks(tasks)

    @unittest.skipUnless(os.environ.get('MARSI_E2E'), 'requires MuJoCo and OpenCV')
    def test_physical_submission_limits(self):
        from dual_evo.physical import DesignerRuntime
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            def call(action, payload):
                return DesignerRuntime.bridge(SimpleNamespace(timeout=30, root=DesignerRuntime.root), Path(tmp), action, payload)

            call('init', dict(trials=0, budget_cny=1200, dev=[['flat', 1]]))
            initial = call('read', 'design')
            for edit in ({'car_a.py': 'import os'}, {'total_cny': 0}):
                with self.assertRaises(RuntimeError):
                    call('edit', json.dumps(edit))
            self.assertEqual(initial, call('read', 'design'))
            self.assertIsNone(initial['design']['hardware'])
            self.assertIsNone(initial['bill'])
            self.assertEqual(initial['design']['detector'], {})
            with self.assertRaisesRegex(RuntimeError, 'hardware'):
                call('submit', 'blank')
            hardware = json.loads((DesignerRuntime.root/'examples/example.json').read_text())
            for car in hardware['cars']:
                car.update(parts=[dict(material='fr4', size_mm=[2, 64, 24], center_mm=[41, 0, 13])], sensor_on=None)
            quote = call('edit', json.dumps({'hardware': hardware}))
            self.assertIs(quote['within_budget'], True)
            self.assertEqual(quote['bill']['total_cny'], 1153.97)
            with self.assertRaisesRegex(RuntimeError, 'budget exhausted'):
                call('test', 'flat')
            call('submit', 'initial')
            with self.assertRaisesRegex(RuntimeError, 'Already submitted'):
                call('edit', json.dumps({'car_a.py': 'left = 0\nright = 0'}))

    @unittest.skipUnless(os.environ.get('MARSI_E2E'), 'requires MuJoCo, EGL and native DSH')
    def test_physical_designer(self):
        from dual_evo.physical import ROOT
        with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
            server.designer_tools, server.wiki_contexts, server.edit_prompts, server.proposal_packets = [], [], [], []
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.shutdown)
            work = Path(tmp)
            endpoint = f'http://127.0.0.1:{server.server_port}/v1'
            model = 'native-executor-fixture'
            config = json.loads((ROOT.parents[1]/'dsh_complex/examples/patches/vllm_qwen35_4b_nothink.json').read_text())
            config[0]['config']['model'] = model
            provider = config[1]['config']['providers']['vllm-local']
            provider.update(baseURL=endpoint, apiKeyEnv='DSH_TEST_TOKEN')
            provider['models'][0].update(id=model, name=model)
            (work/'model.json').write_text(json.dumps(config))
            tasks = {'domain': 'cooperative_transport'}
            for index, phase in enumerate(('stream', 'pareto')):
                tasks[phase] = [dict(task_id=phase, prompt='trial required' if index == 0 else 'Submit a robot',
                                     trials=1, budget_cny=1200, dev=[['flat', 10+index]], grade=[['flat', 1000+index]])]
            (work/'tasks.json').write_text(json.dumps(tasks))
            output = Path(os.environ.get('MARSI_TEST_OUTPUT', work/'experiment'))
            with patch.dict(os.environ, DSH_TEST_TOKEN='offline-test', DSH_SUMMARY_BASE_URL=endpoint,
                            DSH_SUMMARY_MODEL='summary-fixture', DSH_SUMMARY_API='chat/completions'):
                main(['evolve-dsh', '--dsh-tasks', str(work/'tasks.json'), '--executor-patch', str(work/'model.json'),
                      '--output-dir', str(output), '--rounds', '1', '--proposals-per-round', '1', '--timeout', '180',
                      '--proposer-base-url', endpoint, '--proposer-model', 'repair-fixture', '--proposer-web-search', 'none',
                      '--proposer-expert-prior', str(ROOT/'designer/prior.txt')])
            report = json.loads((output/'dualevo_report.json').read_text())
            self.assertTrue(server.designer_tools)
            self.assertFalse({'bash','read','write'} & set.union(*server.designer_tools))
            self.assertNotEqual(report['seed'], report['final_revision'], report['rounds'][0]['candidates'])
            self.assertEqual(len(list((output/'robots').glob('*/submission.json'))), 3)
            self.assertEqual(len(list((output/'robots').glob('*/test_0/report.json'))), 1)
            self.assertEqual(report['rounds'][0]['candidates'][0]['gate_runtime_telemetry']['mean_cost_cny'], 1156.85)

    def test_rejects_incomplete_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            seed = Path(tmp)
            for name in ("prompt", "skill", "tool", "workflow", "memory"):
                (seed / f"{name}.json").write_text("null")
            with self.assertRaisesRegex(ValueError, "hooks, subagents, policy"):
                NativeResources.load(seed)

    def test_complex_rounds(self):
        repo = Path(os.environ.get("DSH_COMPLEX_REPO", Path(__file__).resolve().parents[3] / "harness_v/dsh_complex"))
        self.run_native_rounds(repo, complex_bundle=True)

    def test_complex_rounds_general_c5(self):
        repo = Path(os.environ.get("DSH_COMPLEX_REPO", Path(__file__).resolve().parents[3] / "harness_v/dsh_complex"))
        self.run_native_rounds(repo, complex_bundle=True, general_c5=True)

    def test_fixed_structural_search_in_proposal(self):
        repo = Path(os.environ.get("DSH_COMPLEX_REPO", Path(__file__).resolve().parents[3] / "harness_v/dsh_complex"))
        self.run_native_rounds(repo, complex_bundle=True, retrieval=True)

    def run_native_rounds(self, repo, complex_bundle=False, general_c5=False, retrieval=False):
        with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            server.wiki_contexts = []
            server.search_queries = []
            server.profile_inputs = []
            server.content_inputs = []
            server.proposal_packets = []
            server.edit_prompts = []
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.shutdown)
            work = Path(tmp)
            output = work / "experiment" if complex_bundle else Path(os.environ.get("DSH_SMOKE_OUTPUT", work / "experiment"))
            endpoint = f"http://127.0.0.1:{server.server_port}/v1"
            tasks = {"domain": "records"}
            for phase, values in (("stream", ["ready", "MkQ", "007"]), ("pareto", ["open", "YrA", "003"])):
                tasks[phase] = [dict(task_id=f"{phase}-{i}", group_key="records", expected=v,
                                    files={"record.txt": "VALUE="+v+"\n"},
                                    prompt="Read record.txt. Return the exact identifier after VALUE=, and nothing else.")
                                for i, v in enumerate(values)]
            (work / "tasks.json").write_text(json.dumps(tasks))
            model = "native-executor-fixture"
            config = [{"id":"agent-default-model","config":{"provider":"localtest","model":model}},
                      {"id":"llm-pi-ai","config":{"providers":{"localtest":{
                       "displayName":"test","apiKeyEnv":"DSH_TEST_TOKEN","api":"openai-completions",
                       "baseURL":endpoint,"models":[{"id":model,"name":model,"contextWindow":65536,"maxTokens":256}]}}}},
                      {"id":"session-title-llm","disabled":True},{"id":"agent-instructions","disabled":True}]
            (work / "model.yml").write_text(json.dumps(config))
            live = not complex_bundle and bool(os.environ.get("DSH_SMOKE_LIVE_PROPOSER"))
            proposer_flags = [] if live else ["--proposer-base-url", endpoint, "--proposer-model", "repair-fixture"]
            env = {"DSH_TEST_TOKEN":"offline-test"}
            if not live:
                env.update(DSH_SUMMARY_BASE_URL=endpoint, DSH_SUMMARY_MODEL="summary-fixture", DSH_SUMMARY_API="chat/completions")
            if general_c5:
                proposer_flags.append("--general-c5")
            seed_flags = []
            if complex_bundle:
                proposer_flags.extend(["--ablation", "C3+C4+R2"] if retrieval else ["--proposer-web-search", "dual"])
                proposer_flags.extend(["--proposer-web-search-provider", "responses-web",
                                       "--proposer-web-search-url", endpoint])
                seed = work / "complex-seed"
                shutil.copytree(repo / "examples/h0", seed)
                for name, value in {"prompt": "", "hooks": None, "workflow": {"start": "copy",
                        "maxContinuations": 1, "phases": {"copy": {"instruction": "Read the record",
                        "canStop": True, "allow": ["read"]}}}}.items():
                    (seed / f"{name}.json").write_text(json.dumps(value))
                seed_flags = ["--seed-bundle", str(seed)]
            with patch.dict(os.environ, env):
                main(["evolve-dsh","--dsh-repo",str(repo),"--dsh-tasks",str(work/"tasks.json"),
                      "--executor-patch",str(work/"model.yml"),"--output-dir",str(output),
                      "--rounds","1" if retrieval else "3" if complex_bundle else "2",
                      "--proposals-per-round","1",*seed_flags,*proposer_flags])
            report = json.loads((output/"dualevo_report.json").read_text())
            bank = report["trajectory_bank"]
            logs = report["rounds"]
            if retrieval:
                self.assertEqual(report["epistemic_config"]["retrieval"]["routes"], ["R2"])
                self.assertEqual(report["executor_config"]["retrieval_mode"], "offline")
                self.assertEqual(server.search_queries, ["representation conversion verification"])
                packet, = server.proposal_packets
                problem, = packet["problems"]
                card, = problem["retrieved_knowledge"]
                self.assertEqual(card["sources"][0]["route"], "R2")
                self.assertNotIn("external_knowledge", problem)
                audit = logs[0]["candidates"][0]["evidence_budget"][-1]
                self.assertEqual(audit["visible_retrieval_ids"], [card["id"]])
                self.assertLessEqual(audit["fields"]["retrieved_knowledge"], 3000)
                self.assertFalse(audit["over_budget"])
                return
            if complex_bundle:
                self.assertTrue(server.profile_inputs)
                self.assertTrue(server.content_inputs)
                for decision in server.profile_inputs + server.content_inputs:
                    self.assertEqual(decision, TASK_DECISION)
                self.assertEqual(len(server.proposal_packets), 2)
                self.assertEqual((output / "stream_memory/expert_prior.txt").is_file(), general_c5)
                from dual_evo.expert_prior import GENERAL_C5_PATH
                for packet, instruction, log in zip(server.proposal_packets, server.edit_prompts, logs):
                    self.assertEqual(instruction.endswith(GENERAL_C5_PATH.read_text()), general_c5)
                    self.assertEqual(packet["round_summary"]["total"], 3)
                    self.assertNotIn("round_overview", packet)
                    self.assertNotIn("comparison", packet)
                    views = [packet["global_lessons"], *packet["problems"]]
                    kinds = {k for view in views for k in view.get("wiki", {})}
                    self.assertTrue({"task", "model", "harness"} <= kinds)
                    self.assertEqual("intervention" in kinds, packet["round_summary"]["round_id"] > 1)
                    self.assertIn("wiki.intervention", instruction)
                    self.assertIn("interpretations as hypotheses", instruction)
                    interpreted = [card for view in views for cards in view.get("wiki", {}).values()
                                   for card in cards if "interpretation" in card]
                    self.assertTrue(interpreted)
                    self.assertTrue(all("statistics" in card for card in interpreted))
                    budget = log["candidates"][0]["evidence_budget"][-1]
                    self.assertCountEqual(budget["visible_interpreted_c4_ids"], [c["id"] for c in interpreted])
                    self.assertIn("behavioral_difference", packet["problems"][0])
                    self.assertEqual(log["candidates"][0]["direction"], "Preserve literal identifier representation")
                    self.assertNotIn("expert_prior", packet)
                    self.assertNotIn("expert_prior_sha256", packet)
                    candidate, = log["candidates"]
                    if general_c5:
                        self.assertEqual(candidate["expert_prior_sha256"], report["epistemic_config"]["expert_prior_sha256"])
                    self.assertNotIn("expert_prior_ids", candidate["proposal"])
                    content, = packet["problems"][0]["external_knowledge"]["web_content_clues"]
                    pattern, = packet["problems"][0]["external_knowledge"]["web_structural_patterns"]
                    self.assertEqual(content["anchor_kind"], "task_finding")
                    self.assertEqual(content["source_urls"], ["https://docs.example.test/content"])
                    self.assertEqual(pattern["source_urls"], ["https://docs.example.test/structure"])
                    self.assertEqual(pattern["signature"], STRUCTURAL_SIGNATURE)
                    for tags in STRUCTURAL_SIGNATURE.values():
                        self.assertIn(tags[0].replace("_", " "), pattern["query"])
                    for card in (content, pattern):
                        self.assertIn(card["query"], server.search_queries)
                        self.assertEqual(card["status"], "unverified_external_hypothesis")
                    candidate, = log["candidates"]
                    self.assertEqual(candidate["web_structural_pattern_ids"], [pattern["id"]])
                    self.assertEqual(candidate["web_content_clue_ids"], [content["id"]])
            self.assertEqual(len(logs), 3 if complex_bundle else 2)
            self.assertEqual(logs[1]["incumbent"], logs[0]["selected"])
            rows = list(recall(bank))
            self.assertEqual(len(rows), len({r["run_id"] for r in rows}))
            self.assertEqual({r["outcome"] for r in rows}, {"success","failure"})
            sources = [json.loads(line) for path in (output/"trajectories").glob("*.jsonl")
                       for line in path.read_text().splitlines()]
            self.assertEqual(len(rows), len(sources))
            if not live:
                self.assertTrue(server.wiki_contexts)
                for context in server.wiki_contexts:
                    self.assertEqual({entry["dimension"] for entry in context["summaries"]},
                                     {"round", "harness", "stream_delta"} if context["module_changes"]
                                     else {"round", "harness"})
            for number in range(1, len(logs) + 1):
                snapshot = json.loads((output / "stream_memory" / f"round_{number:02d}.json").read_text())
                self.assertTrue(snapshot["memory_audit"]["pareto_feedback"])
                self.assertEqual(snapshot["c4"]["schema"], "dsh.c4/v1")
                self.assertEqual(len(snapshot["c4"]["profiles"]), number)
                if not live:
                    audit = snapshot["c4"]["audit"]
                    self.assertEqual(audit["failed_batches"], 0)
                    self.assertEqual(audit["interpreted"], len(audit["batches"]))
                    self.assertGreaterEqual(audit["interpreted"], 3)
                groups = snapshot["groups"]
                pareto = [g for g in groups if g["dimension"] == "pareto_delta"]
                deltas = [g for g in groups if g["dimension"] == "stream_delta"]
                self.assertEqual(len(pareto), number - 1)
                self.assertEqual(len(deltas), sum(logs[i]["incumbent"] != logs[i-1]["incumbent"] for i in range(1, number)))
                self.assertEqual(len({g["delta_id"] for g in pareto + deltas}), len(pareto + deltas))
                for record in pareto + deltas:
                    self.assertNotIn("pairs", record)
                    self.assertGreater(record["n"], 0)
                    if not live:
                        self.assertEqual(record["llm_summary"]["mode"], "model")
                for record in pareto:
                    self.assertLess(record["round"], number)
                    self.assertEqual(record["source"], "D_pareto")
                    self.assertFalse(record["run_ids"])
                for packet in snapshot["directions"].values():
                    self.assertIn("c4_wiki", packet)
                    self.assertEqual(packet.get("pareto_delta", []), pareto)
                    self.assertEqual(packet.get("stream_delta", []), deltas)
                    self.assertIn("c3_summaries", packet)
                dimensions = {g["dimension"] for g in groups}
                expected = {"task", "round", "harness"}
                if pareto:
                    expected.add("pareto_delta")
                if deltas:
                    expected.add("stream_delta")
                self.assertEqual(dimensions, expected)
                stream = [r for r in sources if r["phase"] == "stream" and r["round_idx"] <= number]
                valid = {r["eval_result"]["run_id"] for r in stream}
                for group in groups:
                    self.assertTrue(set(group["run_ids"]).issubset(valid))
                    self.assertTrue(set(group.get("baseline_run_ids", [])).issubset(valid))
                current_round, = [g for g in groups if g["dimension"] == "round"]
                self.assertEqual(current_round["value"], number)
                self.assertEqual(set(current_round["run_ids"]),
                                 {r["eval_result"]["run_id"] for r in stream if r["round_idx"] == number})
                ctx = snapshot["wiki"]["round_context"]
                current = [g for g in deltas if g["round"] == number]
                self.assertEqual({g["dimension"] for g in ctx["summaries"]},
                                 {"round", "harness"} | ({"stream_delta"} if current else set()))
                paths = {change["path"] for change in ctx["module_changes"]}
                self.assertEqual(paths, {m["path"] for g in current for m in g["module_effects"]})
                if not live:
                    expected_paths = [set(), {"prompt"}, {"tool/diagnostic/diag_identifier", "workflow/phase/copy"}]
                    self.assertEqual(paths, expected_paths[number-1])
                refs = {g["llm_summary"]["id"] for g in groups if g["dimension"] in ("round", "stream_delta", "pareto_delta")}
                for packet in snapshot["directions"].values():
                    self.assertTrue(refs.issubset(packet["summary_ids"]))
            for source in sources:
                rid = source["eval_result"]["run_id"]
                hit, = recall(bank, task_id=source["task"]["task_id"], round_id=source["round_idx"],
                              harness_id=source["bundle_digest"], run_id=rid, full=True)
                self.assertEqual(hit["record"], source)
                header = source["raw_trajectory"][0]
                native = header.get("data", header)
                self.assertEqual((native["id"],native.get("task",native.get("task_id")),native["round"],native["revision"],native["outcome"]),
                                 (rid,hit["task_id"],hit["round_id"],hit["harness_id"],hit["outcome"]))
                self.assertTrue(source["parsed"]["steps"])
                self.assertIsNotNone(source["parsed"]["steps"][0]["result_seq"])
            runtime = DshRuntime(repo, output, None, 120, None)
            native_ids = set()
            for experiment in {s["experiment"] for s in sources}:
                listed = runtime.command("trajectories","--experiment",experiment)
                native_ids.update(json.loads(line)["id"] for line in listed.splitlines())
            self.assertEqual(native_ids,{r["run_id"] for r in rows})
            if not live:
                if complex_bundle:
                    self.assertEqual(set(logs[1]["candidates"][0]["changed_components"]), {"tool", "workflow"})
                    self.assertEqual(logs[2]["incumbent"], logs[1]["selected"])
                    last_stream = [r for r in sources if r["round_idx"] == 3 and r["phase"] == "stream"]
                    self.assertEqual(len(last_stream), 3)
                    for row in last_stream:
                        step = row["parsed"]["steps"][0]
                        self.assertEqual(step["tool"], "diag_identifier")
                        self.assertFalse(step["is_error"])
                        self.assertIn("VALUE=", step["output_excerpt"])
                        self.assertTrue(row["eval_result"]["passed"])
                self.assertEqual(len(rows), 18 if complex_bundle else 15)
                self.assertEqual([log["candidates"][0]["proposal"]["component"] for log in logs[:2]], ["prompt","tool"])
                self.assertEqual([log["candidates"][0]["gate"]["pass_rate"] for log in logs[:2]], [0.6667,1.0])
            # Exercise the same publishing path for every supported native resource.
            from types import SimpleNamespace
            runtime = DshRuntime(repo, work/"component-check", None, 120, None)
            self.assertEqual(runtime.publish(output/"candidates/H0"), report["seed"])
            parent = Revision("H0", report["seed"], NativeResources.load(output/"candidates/H0"), "Seed")
            edits = (("prompt","Check the record."),("skill",{"review":{"description":"Review","body":"Read before answering."}}),
                  ("tool",{"guidance":{"read":"Read the record."},"lookups":{}}),
                  ("workflow",{"start":"inspect","maxContinuations":1,"phases":{"inspect":{"instruction":"Inspect the record.","canStop":True}}}))
            if complex_bundle:
                self.assertEqual(len(parent.draft.editable), 8)
                edits += (("memory", {"record": {"text": "Keep the original spelling"}}),
                          ("subagents", {"reviewer": {"description": "Review a record", "mode": "spawn",
                              "persona": "Check the recorded identifier.", "maxDepth": 1}}),
                          ("hooks", {"preToolGuards": {}}), ("policy", None))
            for component, value in edits:
                answer = dict(component=component,value=value,rationale="Check record",evidence_refs=["fail-step","pass-step"])
                with patch("dual_evo.dsh_backend._ask",return_value=answer):
                    child, _ = propose(runtime,None,parent,SimpleNamespace(to_dict=lambda: {}),
                        {"comparison":[{"outcome":out,"steps":[{"ref":ref}]} for out,ref in
                                       [("failure","fail-step"),("success","pass-step")]]},work/component)
                self.assertEqual(json.loads(runtime.command("diff",parent.bundle_digest,child.bundle_digest)),[component])
            if complex_bundle:
                self.assertIsNone(parent.draft.parts["hooks"])
                path_hook = dict(component="hooks", path=["preToolGuards", "bash"],
                                 value={"message": "Avoid destructive flags", "forbidArgRegex": {"command": "rm -rf"}},
                                 rationale="Guard bash", evidence_refs=["fail-step", "pass-step"])
                with patch("dual_evo.dsh_backend._ask", return_value=path_hook):
                    child, _ = propose(runtime, None, parent, SimpleNamespace(to_dict=lambda: {}),
                        {"comparison": [{"outcome": out, "steps": [{"ref": ref}]} for out, ref in
                                        [("failure", "fail-step"), ("success", "pass-step")]]}, work / "hooks-path")
                self.assertEqual(json.loads(runtime.command("diff", parent.bundle_digest, child.bundle_digest)), ["hooks"])


    def test_apply_resource_edit_null_paths_and_complex_edit_schema(self):
        draft = NativeResources({
            "prompt": "", "skill": {}, "memory": {}, "tool": {"guidance": {}, "lookups": {}, "diagnostics": {}},
            "workflow": None, "hooks": None, "subagents": {}, "policy": None,
        })
        updated = apply_resource_edit(draft, "hooks", {
            "path": ["preToolGuards", "bash"],
            "value": {"message": "Block", "forbidArgRegex": {"command": "rm -rf"}},
        })
        self.assertEqual(updated["hooks"], {
            "preToolGuards": {"bash": {"message": "Block", "forbidArgRegex": {"command": "rm -rf"}}},
        })
        nested = apply_resource_edit(NativeResources({**updated, "hooks": {**updated["hooks"], "postToolTriggers": [], "stopGates": None}}),
                                     "hooks", {"path": ["stopGates", "rejectMessage"], "value": "Check output first"})
        self.assertEqual(nested["hooks"]["stopGates"], {"rejectMessage": "Check output first"})
        with self.assertRaisesRegex(ValueError, "descend through resource objects"):
            apply_resource_edit(draft, "hooks", {"path": ["preToolGuards", "bash"], "remove": True})
        with self.assertRaisesRegex(ValueError, "descend through resource objects"):
            apply_resource_edit(draft, "prompt", {"path": ["sub"], "value": "text"})
        with self.assertRaisesRegex(ValueError, "descend through resource objects"):
            apply_resource_edit(NativeResources({**draft.parts, "hooks": {"postToolTriggers": []}}),
                                "hooks", {"path": ["postToolTriggers", "0"], "value": {}})
        for token in ("forbidArgRegex", "steerMessage", "rejectMessage", "thresholdChars", "autoStepRecall", "externalTriggerMode"):
            self.assertIn(token, COMPLEX_EDIT)


    def test_complex_fork_keeps_root_answer_and_skips_inherited_usage(self):
        def row(session, seq, kind, data):
            return {"kind": "event", "session_id": session, "event": {"seq": seq, "type": kind, "data": data}}
        def message(text):
            return {"message": {"content": [{"type": "text", "text": text}]},
                    "usage": {"inputTokens": 2, "outputTokens": 1}}
        rows = [row("root", 0, "assistant/message", message("root answer")),
                row("root", 1, "turn/end", {"reason": {"kind": "completed"}}),
                row("child", 0, "assistant/message", message("inherited")),
                row("child", 1, "subagent/descriptor", {}),
                row("child", 2, "assistant/message", message("child answer")),
                row("child", 3, "turn/end", {"reason": {"kind": "error"}})]
        self.assertEqual(project(rows), ([], "root answer", "completed", 6))
