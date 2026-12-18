"""Exercise the model-visible retrieval surface through the real dsh_complex CLI."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from urllib.parse import parse_qs, urlsplit

from dual_evo.dsh_backend import DshRuntime, NativeResources, executor_provenance, summarize_runtime_row, validate_snapshot
from dual_evo.stream_memory import default_dsh_complex_repo


class ScriptedServer(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        query = parse_qs(urlsplit(self.path).query)
        self.server.searches.append(query)
        keyword = query["q"][0]
        self.send_response(503 if keyword == "unavailable" else 200)
        self.end_headers()
        hits = [{"id": f"external-{i}", "snippet": keyword} for i in range(5)]
        self.wfile.write(json.dumps({"results": [] if keyword == "empty" else hits}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.requests.append(body)
        step = len(self.server.requests) - 1
        if step < len(self.server.script):
            name, args = self.server.script[step]
            delta = {"role": "assistant", "tool_calls": [{"index": 0, "id": f"call_{step}",
                     "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
            finish = "tool_calls"
        else:
            delta, finish = {"role": "assistant", "content": "OK"}, "stop"
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for chunk, reason in [(delta, None), ({}, finish)]:
            msg = {"id": "local", "object": "chat.completion.chunk", "created": 1, "model": body["model"],
                   "choices": [{"index": 0, "delta": chunk, "finish_reason": reason}]}
            self.wfile.write(("data: " + json.dumps(msg) + "\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")


class ExecutorRetrievalTest(unittest.TestCase):
    def test_frozen_history_offline_hooks_and_external_budget(self):
        repo = default_dsh_complex_repo()
        with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), ScriptedServer) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                self.exercise(repo, Path(tmp), server)
            finally:
                server.shutdown()

    def exercise(self, repo, work, server):
        endpoint = f"http://127.0.0.1:{server.server_port}"
        server.searches = []
        patch = json.loads((repo / "examples/patches/vllm_qwen35_4b_nothink.json").read_text())
        patch[1]["config"]["providers"]["vllm-local"]["baseURL"] = endpoint + "/v1"
        model = work / "model.json"
        model.write_text(json.dumps(patch))
        def runtime(**options):
            rt = DshRuntime(repo, work, model, 45, None, **options)
            rt.env.update(OPENAI_API_KEY="fixture", DSH_TELEMETRY_DISABLED="1")
            return rt
        offline = runtime(no_search=True)
        parts = NativeResources.load(repo / "examples/h0").parts
        parts["memory"] = {"static_note": {"text": "STATIC_SENTINEL"}}
        parts["hooks"]["preToolGuards"]["bash"] = {
            "forbidArgRegex": {"command": "BLOCK_MARKER"}, "message": "Guard rejected marker"}
        seed = work / "seed"
        seed.mkdir()
        for name, value in parts.items():
            (seed / f"{name}.json").write_text(json.dumps(value))
        candidate = SimpleNamespace(bundle_digest=offline.publish(seed), candidate_id="H0")

        def run(rt, label, number, script, phase="pareto"):
            server.script, server.requests = script, []
            directory = work / f"{label}-{number}"
            directory.mkdir()
            task = {"task_id": label, "group_key": "g", "prompt": label, "expected": "OK"}
            row, result = rt.execute(task, phase, number, candidate, "records", directory)
            self.assertTrue(result.passed, row["parsed"])
            names = [t["function"]["name"] for t in server.requests[0]["tools"]]
            messages = server.requests[-1]["messages"]
            outputs = [str(m["content"]) for m in messages if m["role"] == "tool"]
            self.assertEqual(len(outputs), len(script))
            return row, names, outputs

        listing = ("res_memory", {"id": "*"})
        training, _, _ = run(offline, "TRAINING_SENTINEL", 1, [], "stream")
        ref = "trace/" + training["eval_result"]["run_id"]
        _, names, outputs = run(offline, "OFFLINE_SENTINEL", 2, [
            listing, ("res_memory", {"id": ref}), ("res_memory", {"id": "static_note"}),
            ("bash", {"command": "printf BLOCK_MARKER"}), ("bash", {"command": "printf ALLOW_MARKER"})], "stream")
        self.assertNotIn("res_search", names)
        self.assertNotIn("summarize_trajectories", names)
        self.assertEqual(outputs[0], "static_note")
        self.assertIn("disabled", outputs[1])
        self.assertIn("STATIC_SENTINEL", outputs[2])
        self.assertIn("Guard rejected marker", outputs[3])
        self.assertIn("ALLOW_MARKER", outputs[4])
        run(offline, "EARLY_HOLDOUT", 3, [])
        snapshot = work / "train.sqlite"
        offline.command("freeze-retrieval", snapshot, "--domain", "records")
        validate_snapshot(snapshot, "records", {"EARLY_HOLDOUT"})
        with self.assertRaisesRegex(ValueError, "domain mismatch"):
            validate_snapshot(snapshot, "different", set())
        with self.assertRaisesRegex(ValueError, "holdout task"):
            validate_snapshot(snapshot, "records", {"TRAINING_SENTINEL"})
        with self.assertRaisesRegex(ValueError, "requires an executor search URL"):
            runtime(retrieval_mode="dual", snapshot=snapshot)
        metadata = work / "declared.json"
        metadata.write_text(json.dumps({"enable_thinking": False, "temperature": 0.0}))
        args = SimpleNamespace(executor_patch=model, executor_serving_metadata=metadata)
        manifest = executor_provenance(args, offline)
        self.assertEqual(manifest["serving_declared"]["temperature"], 0.0)
        self.assertIs(manifest["serving_declared"]["enable_thinking"], False)
        self.assertIsNone(manifest["serving_declared"]["checkpoint_revision"])
        self.assertEqual(manifest["model"], "Qwen/Qwen3.5-4B")
        self.assertEqual(manifest["max_output_tokens"], 4096)
        self.assertEqual(len(manifest["patch_sha256"]), 64)
        self.assertNotIn("Bearer", json.dumps(manifest))
        internal = runtime(retrieval_mode="internal", snapshot=snapshot)
        frozen = snapshot.read_bytes()
        seen = {}
        for n, label in enumerate(("A", "B", "B", "A"), 4):
            _, names, outputs = run(internal, label, n, [listing,
                ("res_memory", {"id": ref}), ("res_search", {"query": "TRAINING_SENTINEL"})])
            self.assertIn("res_search", names)
            self.assertNotIn("summarize_trajectories", names)
            self.assertIn(ref, outputs[0])
            self.assertEqual(outputs[0].count("trace/"), 2)
            self.assertIn("TRAINING_SENTINEL", outputs[1])
            self.assertIn(ref, outputs[2])
            self.assertEqual(outputs, seen.setdefault(label, outputs))
        self.assertEqual(server.searches, [])
        dual = runtime(retrieval_mode="dual", snapshot=snapshot, search_url=endpoint + "/search")
        row, _, outputs = run(dual, "DUAL", 8, [
            ("res_search", {"query": keyword}) for keyword in ("sample", "empty", "unavailable")])
        self.assertIn("external-2", outputs[0])
        self.assertNotIn("external-3", outputs[0])
        self.assertEqual([q["limit"] for q in server.searches], [["3"]] * 3)
        totals = summarize_runtime_row(row)
        for outcome in ("hit", "empty", "error"):
            self.assertEqual(totals[f"external_{outcome}_requests"], 1)
        self.assertEqual(frozen, snapshot.read_bytes())
