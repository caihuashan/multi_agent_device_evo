from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from maevo.agent import Runtime
from maevo.artifacts import Store
from maevo.backends import ServiceError
from maevo.common import digest
from maevo.context import Limits, Limit, build
from maevo.dag import validate, run_dag, review_view
from maevo.evolve import Experiment, active_change
from maevo.local import Local


def pair(**opt):
    return {"nodes": {"a": "extract", "b": "judge"}, "edges": [dict(source="a", target="b", **opt)]}


class GraphTests(unittest.TestCase):
    def test_normalization_and_review(self):
        t = pair(fields=["summary"])
        self.assertEqual(validate(t), validate(dict(t, edges=[["a", "b"]])))
        self.assertEqual(review_view(pair(final=["items"])), validate(t))

    def test_invalid(self):
        for edges in [
            [["a", "b"], ["b", "a"]],
            [["b", "b"]],
            [["a", "x"]],
            [["a", "b"], ["a", "b"]],
            [{"source": "a", "target": "b", "required": 1}],
            pair(allow_partial=True, final=["x"])["edges"],
        ]:
            with self.subTest(edges=edges), self.assertRaises(ValueError):
                run_dag(
                    dict(pair(), edges=edges),
                    {},
                    lambda *args: self.fail("invoked before validation"),
                )
        with self.assertRaises(ValueError):
            validate({"nodes": {"Root": "fake"}, "edges": []})

    def test_empty(self):
        self.assertEqual(run_dag({"nodes": {}, "edges": []}, {}, None), ({}, {}))

    def test_fork_join_and_isolation(self):
        seen = {}

        def call(node, role, task, inbox, contract):
            self.assertNotIn("poison", task)
            task["poison"] = True
            seen[node] = inbox
            return dict(status="SUCCESS", fields=dict(summary=node, hidden=2))

        team = {
            "nodes": dict.fromkeys("abcd", "work"),
            "edges": [["a", "b"], ["a", "c"], ["b", "d"], ["c", "d"]],
        }
        exports, _ = run_dag(team, {}, call)
        self.assertEqual(set(exports), {"d"})
        self.assertEqual(set(seen["d"]), {"b", "c"})
        self.assertEqual(seen["c"]["a"]["fields"], {"summary": "a"})

    def test_partial_and_missing(self):
        for allow, required, status in [
            (True, True, "SUCCESS"),
            (False, True, "SKIPPED"),
            (False, False, "SUCCESS"),
        ]:

            def call(v, role, task, inbox, contract):
                if v == "a":
                    return dict(status="PARTIAL", intermediate={"rows": {"ref": "r"}})
                self.assertEqual(inbox["a"]["missing"], not allow)
                return dict(status="SUCCESS")

            team = pair(intermediate=["rows"], required=required, allow_partial=allow)
            self.assertEqual(run_dag(team, {}, call)[1]["b"], status)

    def test_cascade(self):
        t = {"nodes": dict.fromkeys("abcd", "work"), "edges": [["a", "b"], ["b", "c"]]}
        _, status = run_dag(t, {}, lambda n, *_: {"status": "TIMEOUT" if n == "a" else "SUCCESS"})
        self.assertEqual(status, dict(a="TIMEOUT", b="SKIPPED", c="SKIPPED", d="SUCCESS"))

    def test_no_activation(self):
        self.assertFalse(
            active_change(validate(pair()), validate(pair(fields=["summary"])), [{}], [{}])
        )


class Script:
    def __init__(self, *items):
        self.items = iter(items)
        self.inputs = []

    def generate(self, payload, *_):
        self.inputs.append(payload)
        return next(self.items), 10


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)

    def test_committed_grants_only(self):
        s = Store(self.tmp, "r")
        obj = s.stage("a/1", "final", "data", [1, 2])
        inbox = {"a": {"final": {"data": obj}}}
        with self.assertRaises(ValueError):
            s.grant("b/1", inbox)
        s.commit("a/1", inbox["a"] | {"intermediate": {}})
        s.grant("b/1", inbox)
        ref = obj["ref"]
        self.assertEqual(s.read("b/1", ref, limit=2)["next"], 2)
        for reader in ("b/2", "c/1"):
            with self.assertRaises(ValueError):
                s.read(reader, ref)
        with self.assertRaises(ValueError):
            Store(self.tmp, "other").grant("b/1", inbox)
        (self.tmp / ref).write_text("changed")
        with self.assertRaises(ValueError):
            s.read("b/1", ref)

    def test_uncommitted_retry_cannot_leak(self):
        s = Store(self.tmp, "r")
        old = s.stage("a/1", "intermediate", "items", [])
        new = s.stage("a/2", "intermediate", "items", [])
        s.commit("a/2", {"intermediate": {"items": new}}, partial=True)
        with self.assertRaises(ValueError):
            s.grant("b/1", {"a": {"intermediate": {"items": old}}})

    def test_tool_errors_and_gate_repair(self):
        model = Script(
            {"tool": "read", "ref": "not_granted"}, {"fields": {}}, {"fields": {"summary": "ok"}}
        )
        rt = Runtime(model, self.tmp, "m")
        result = rt.invoke("solve", "a", "role", {})
        self.assertEqual(result["status"], "SUCCESS")
        self.assertIn("error", model.inputs[1]["history"][0]["observation"])
        self.assertIn("repair", model.inputs[2]["history"][1])

    def test_gate_rejection(self):
        rt = Runtime(Script({}, {}), self.tmp, "m")
        self.assertEqual(rt.invoke("solve", "a", "role", {})["error"], "INVALID_OUTPUT")

    def test_partial_only_snapshot(self):
        model = Script(
            *[
                dict(tool="publish", stage=k, name="data", content=[])
                for k in ("final", "intermediate")
            ]
        )
        rt = Runtime(model, self.tmp, "s", Limits(turns=2))
        r = rt.invoke("solve", "a", "role", {})
        self.assertEqual(r["status"], "PARTIAL")
        self.assertNotIn("final", r)
        self.assertEqual(len(rt.store.active["a"]), 1)

    def test_stall_retry_is_bounded(self):
        model = Script(*[{"tool": "unavailable"}] * 8)
        r = Runtime(model, self.tmp, "s").invoke("solve", "a", "role", {})
        self.assertEqual(r["error"], "NO_PROGRESS")
        self.assertEqual(r["usage"]["calls"], 8)
        self.assertEqual(model.inputs[4]["history"], [])

    def test_context_budget(self):
        base = dict(mode="solve", task="protected")
        last = {"action": "read", "observation": "ok"}
        bounded = build(base, [{"text": "v" * 20000}, last], Limits(window=5000))
        self.assertEqual(bounded["task"], "protected")
        self.assertEqual(bounded["history"], [last])
        with self.assertRaises(Limit):
            build(base, [{"text": "v" * 20000}], Limits(window=5000))

    def test_root_reservation(self):
        model = Script({"fields": {"summary": "ok", "ids": [], "count": 0}})
        rt = Runtime(model, self.tmp, "b", Limits(budget=5000, root_reserve=4500))
        self.assertEqual(rt.invoke("solve", "a", "role", {})["error"], "TEAM_BUDGET")
        self.assertEqual(rt.invoke("final", "root", "role", {})["status"], "SUCCESS")

    def test_provider_failure_not_graded(self):
        class Broken:
            def generate(self, *_):
                raise ServiceError("unavailable")

        with self.assertRaises(ServiceError):
            Runtime(Broken(), self.tmp, "b").invoke("solve", "a", "role", {})

    def test_complete_recursion(self):
        path = self.tmp / "run"
        exp = Experiment(path, Local(), jobs=3)
        with redirect_stdout(StringIO()):
            report = exp.run(5, 8, 8, 8)
        self.assertEqual(report["held_out"]["winner"]["passed"], 8)
        self.assertEqual(report["accepted"], 4)
        self.assertFalse(exp.history[-1]["accepted"])
        self.assertEqual(exp.history[-1]["parent"], report["winner"])
        self.assertEqual(digest(json.loads((path / "frozen.json").read_text())), report["winner"])
        self.assertEqual(json.loads((path / "current.json").read_text())["id"], report["winner"])
        logs = [
            json.loads(line) for line in (path / "traces/g02-review.jsonl").read_text().splitlines()
        ]
        self.assertEqual(logs[-1]["team_id"], exp.history[0]["child"])
        self.assertIn(exp.history[0]["diff"]["added"][0], logs[-1]["activity"])
        for f in (path / "traces").glob("*-review.jsonl"):
            self.assertNotIn("selection-", f.read_text())
            self.assertNotIn("test-", f.read_text())
        self.assertEqual(
            sum(json.loads(x)["calls"] for x in (path / "usage.jsonl").read_text().splitlines()),
            report["total"]["calls"],
        )
        with self.assertRaises(FileExistsError):
            Experiment(path, Local())


class ProtocolTests(unittest.TestCase):
    def test_flag_only_requires_observed_change(self):
        a = validate(pair(required=True, fields=["summary"]))
        b = validate(pair(required=False, fields=["summary"]))
        seen = [{"b": {"inbox": {"a": {"fields": ["summary"], "final": [], "intermediate": []}}}}]
        self.assertFalse(active_change(a, b, seen, seen))
        self.assertTrue(active_change(a, b, [{}], [{"b": {"inbox": {}}}]))

    def test_single_outer_brace_recovery(self):
        from maevo.backends import parse_reply

        good = '{"fields":{"summary":"ok"}}'
        self.assertEqual(parse_reply(good)["fields"]["summary"], "ok")
        for raw in (good + "}", good[:-1] + " \n "):
            self.assertEqual(parse_reply(raw)["_wire_repair"], "outer brace")
        for raw in (good + "!!!", good[:-3], "{}{}", '{"tool":"read"'):
            self.assertIn("malformed", parse_reply(raw))

    def test_rejected_candidate_cannot_overwrite(self):
        class BrokenChild(Local):
            def respond(self, p):
                if p["mode"] == "revise":
                    return {
                        "fields": {
                            "summary": "unsafe",
                            "expected_change": "bad graph",
                            "team": {"nodes": {"root": "override"}, "edges": []},
                        }
                    }
                return super().respond(p)

        with TemporaryDirectory() as d, redirect_stdout(StringIO()):
            root = Path(d) / "experiment"
            report = Experiment(root, BrokenChild()).run(1, 2, 2, 2)
            self.assertEqual(report["initial"], report["winner"])
            self.assertEqual(report["accepted"], 0)

    def test_report_audit(self):
        from maevo.report import inspect

        with TemporaryDirectory() as d, redirect_stdout(StringIO()):
            root = Path(d) / "experiment"
            Experiment(root, Local()).run(1, 2, 2, 2)
            self.assertTrue(inspect(root).exists())
            (root / "current.json").write_text('{"id":"wrong"}')
            with self.assertRaises(ValueError):
                inspect(root)


class HandoffTests(unittest.TestCase):
    def test_real_views_in_isolated_branches(self):
        class Views:
            def generate(self, p, limit, timeout):
                from maevo.backends import file_instruction

                if p["mode"] == "solve":
                    instruction = file_instruction(p)
                    if "exactly this JSON object: " in instruction:
                        return json.loads(instruction.split("exactly this JSON object: ")[1]), 20
                    return {"fields": {"summary": "reviewed"}}, 12
                return {"fields": {"summary": "done", "ids": ["user1", "user3"], "count": 2}}, 20

        with TemporaryDirectory() as d:
            base = Path(__file__).resolve().parents[1] / "examples"
            task = json.loads((base / "task.json").read_text())
            team = validate(json.loads((base / "team.json").read_text()))
            rt, result, status = Experiment(Path(d) / "files", Views()).solve(team, task, "test")
            self.assertEqual(set(status.values()), {"SUCCESS"})
            audit = rt.activity["audit"]["read"][0]
            count = rt.activity["counter"]["read"][0]
            self.assertEqual(json.loads(rt.store.read("audit/1", audit)["text"]), [["OK", "-"]])
            self.assertEqual(
                json.loads(rt.store.read("counter/1", count)["text"]),
                ["User1", "-", "user1 ", " User3"],
            )
            with self.assertRaises(ValueError):
                rt.store.read("audit/1", count)

    def test_missing_mandatory_sink(self):
        team = {"nodes": {"a": "bad", "b": "ok"}, "edges": []}
        script = Script(
            {},
            {},
            {"fields": {"summary": "ok"}},
            {"fields": {"summary": "done", "ids": [], "count": 0}},
        )
        with TemporaryDirectory() as d:
            rt, r, status = Experiment(Path(d) / "run", script).solve(team, {}, "test")
            self.assertEqual(r["status"], "PARTIAL")
