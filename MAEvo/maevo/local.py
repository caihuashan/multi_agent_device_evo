"""Offline reference agents. A small grammar of operations, no labels or generation counter.

This demonstrates structural search and failure recovery, not LLM performance.
"""
import json
from .common import encode
from .dag import validate

OPS = ("casefold", "trim", "nonempty")


def apply(values, ops):
    for op in ops:
        if op == "casefold":
            values = [x.casefold() for x in values]
        elif op == "trim":
            values = [x.strip() for x in values]
        elif op == "nonempty":
            values = [x for x in values if x and x != "-"]
        else:
            raise ValueError("unknown local operation")
    return values


def pipeline(groups):
    """Compile a distribution of primitives between independently invoked workers."""
    nodes, edges = {}, []
    for i, group in enumerate(groups):
        name = "select" if i == 0 else "normalize_" + group[0]
        nodes[name] = ("select" if i == 0 else "transform") + (
            ":" + ",".join(group) if group else ""
        )
    nodes["unique"] = "distinct"
    for u, v in zip(nodes, list(nodes)[1:]):
        edges.append({"source": u, "target": v, "fields": ["summary"], "final": ["rows"]})
    return validate({"nodes": nodes, "edges": edges})


def stages(team):
    if not team["nodes"]:
        return [[]]
    successor = {e["source"]: e["target"] for e in team["edges"]}
    v = "select"
    result = []
    while v != "unique":
        result.append(list(filter(None, team["nodes"][v].partition(":")[2].split(","))))
        v = successor[v]
    return result


def finish(summary, **data):
    return {"fields": {"summary": summary, **data}}


class Local:
    name = "local"
    model = "diagnostic-grammar-v1"

    def generate(self, payload, limit, timeout):
        reply = self.respond(payload)
        cost = (len(encode(payload).encode()) + len(encode(reply).encode()) + 3) // 4
        return reply, cost

    def respond(self, p):
        mode, t, inbox = p["mode"], p["task"], p["inbox"]
        if mode == "seed":
            return finish("Separate event selection from unique counting.", team=pipeline([[]]))
        if mode == "diagnose":
            failed = [x for x in t["evidence"] if not x["passed"]]
            if not failed:
                return finish(
                    "All training cases passed.", issue="Reduce handoffs and verify necessity."
                )
            return finish(
                "Errors in normalized outputs.",
                issue="Find the most frequent public ID rule violation among failed outputs.",
            )
        if mode == "review":
            # Each worker considers the outputs in the failed training trace. Suggestions
            # propagate through the parent DAG; only the terminal advice reaches Root.
            votes = {}
            for msg in inbox.values():
                if not msg["missing"]:
                    votes.update(json.loads(msg["fields"]["summary"])["votes"])
            if p["role"].startswith("select"):
                votes["nonempty"] = self.violations(t, "nonempty")
            elif p["role"] == "distinct":
                for op in ("trim", "casefold"):
                    votes[op] = self.violations(t, op)
            else:
                for op in p["role"].partition(":")[2].split(","):
                    votes.pop(op, None)
            return finish(encode({"votes": votes}))
        if mode == "revise":
            groups = stages(t["team"])
            used = {op for g in groups for op in g}
            votes = {}
            for packet in t["advice"].values():
                votes.update(json.loads(packet["fields"]["summary"])["votes"])
            proposals = [(score, op) for op, score in votes.items() if op not in used and score]
            if proposals:
                score, op = max(proposals)
                change = f"Correct {op} violations seen on {score} failed examples"
                if len(groups) < 3:
                    groups.append([op])
                else:
                    groups[-1].append(op)
            elif len(groups) > 1:
                # Coalesce stages once training failures have disappeared.
                groups = [[op for g in groups for op in g]]
                change = "Fuse transforms into selector to save model calls"
            elif groups[0]:
                op = groups[0].pop()
                change = f"Ablate {op} and test whether still necessary"
            else:
                return finish("No change", team=t["team"], expected_change="No change")
            return finish(change, team=pipeline(groups), expected_change=change)
        if mode == "final":
            if not inbox:
                ids = sorted({x for status, x in t["rows"] if status == "OK"})
            else:
                report = inbox["unique"]
                if report["status"] != "SUCCESS":
                    return {"status": "PARTIAL", "fields": {"summary": "count missing"}}
                ids = report["fields"]["ids"]
            return finish("Submitted distinct IDs.", ids=ids, count=len(ids))
        return self.worker(p)

    @staticmethod
    def violations(task, op):
        return sum(
            apply(case["answer"].get("ids", []), [op]) != case["answer"].get("ids", [])
            for case in task["evidence"]
            if not case["passed"]
        )

    @staticmethod
    def worker(p):
        role, _, ops = p["role"].partition(":")
        if role == "select":
            values = [x for status, x in p["task"]["rows"] if status == "OK"]
        else:
            packet = next(iter(p["inbox"].values()))
            ref = packet["final"]["rows"]["ref"]
            reads = [
                h["observation"] for h in p["history"] if h.get("action", {}).get("tool") == "read"
            ]
            if not reads:
                return {"tool": "read", "ref": ref}
            values = json.loads(reads[-1]["text"])
        if role == "distinct":
            ids = sorted(set(values))
            return finish(f"{len(ids)} unique IDs", ids=ids, count=len(ids))
        if "rows" not in p["staged"]["final"]:
            data = apply(values, ops.split(",") if ops else [])
            return {"tool": "publish", "stage": "final", "name": "rows", "content": data}
        return finish(f"Processed {len(values)} records")
