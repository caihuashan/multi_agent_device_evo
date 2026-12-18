"""External evolution controller. Parent and child never receive selection labels."""
from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .bench import RULE, dataset, grade
from .agent import Runtime
from .common import append, digest, save
from .context import Limits
from .dag import review_view, run_dag, validate


def changes(a, b):
    def pairs(t):
        return {(e["source"], e["target"]): e for e in t["edges"]}

    before, after = pairs(a), pairs(b)
    return dict(
        added=sorted(b["nodes"].keys() - a["nodes"].keys()),
        removed=sorted(a["nodes"].keys() - b["nodes"].keys()),
        roles=sorted(n for n, p in b["nodes"].items() if n in a["nodes"] and a["nodes"][n] != p),
        edges=[
            list(pair)
            for pair in sorted(before.keys() | after.keys())
            if before.get(pair) != after.get(pair)
        ],
    )


def active_change(a, b, old, new):
    """Require an observed role/edge change, not just a different config hash."""
    diff = changes(a, b)

    def active(team, logs, node):
        return any(
            node in x
            and x[node]["status"] == "SUCCESS"
            and x[node]["role"] == digest(team["nodes"][node])
            for x in logs
        )

    def delivered(team, logs, u, v):
        edge = next((e for e in team["edges"] if (e["source"], e["target"]) == (u, v)), None)
        if edge is None:
            return all(u not in x.get(v, {}).get("inbox", {}) for x in logs)
        expected = {k: edge[k] for k in ("fields", "intermediate", "final")}
        return any(x.get(v, {}).get("inbox", {}).get(u) == expected for x in logs)

    def observed(u, v):
        # A flag-only edit changes behavior only if a message is delivered or
        # skipped differently for the same paired example.
        def selector(team):
            for e in team["edges"]:
                if e["source"] == u and e["target"] == v:
                    return [e[k] for k in ("fields", "intermediate", "final")]
            return None

        if selector(a) == selector(b):

            def signature(row):
                return (v in row, u in row.get(v, {}).get("inbox", {}))

            return any(signature(x) != signature(y) for x, y in zip(old, new))
        return delivered(a, old, u, v) and delivered(b, new, u, v)

    return (
        any(diff.values())
        and all(active(a, old, n) for n in diff["removed"] + diff["roles"])
        and all(active(b, new, n) for n in diff["added"] + diff["roles"])
        and all(observed(u, v) for u, v in diff["edges"])
    )


def scores(records):
    return dict(
        tasks=len(records),
        passed=sum(r["passed"] for r in records),
        tokens=sum(r["tokens"] for r in records),
        calls=sum(r["calls"] for r in records),
    )


def prefer(p, c):
    return (c["passed"], -c["tokens"]) > (p["passed"], -p["tokens"])


class Experiment:
    def __init__(self, path, backend, limits=Limits(), jobs=1):
        self.jobs = jobs
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=False)
        self.backend, self.limits = backend, limits
        self.history = []
        self.total = dict(tokens=0, calls=0)

    def archive(self, team, adopt=False):
        key = digest(team)
        path = self.path / "teams" / (key + ".json")
        if not path.exists():
            save(path, team)
        if adopt:
            save(self.path / "current.json", {"id": key})
        return key

    def account(self, rt):
        item = dict(run=rt.run_id, tokens=rt.budget.used, calls=rt.budget.calls)
        append(self.path / "usage.jsonl", item)
        for k in self.total:
            self.total[k] += item[k]

    def control(self, mode, task, tag):
        rt = Runtime(self.backend, self.path, tag, self.limits)
        result = rt.invoke(mode, "meta" if mode == "diagnose" else "root", mode, task)
        self.account(rt)
        if result["status"] != "SUCCESS":
            raise ValueError(f"{mode} failed: {result.get('error')}")
        return result["fields"]

    def dispatch(self, team, task, tag, review=False):
        rt = Runtime(self.backend, self.path, tag, self.limits)
        mode = "review" if review else "solve"

        def worker(node, role, task, inbox, contract):
            return rt.invoke(mode, node, role, task, inbox, contract)

        exports, status = run_dag(review_view(team) if review else team, task, worker)
        rt.log("graph", team_id=digest(team), mode=mode, status=status, activity=rt.activity)
        return rt, exports, status

    def solve(self, team, public, tag):
        rt, exports, status = self.dispatch(team, public, tag)
        if exports and not any(x["status"] == "SUCCESS" for x in exports.values()):
            result = dict(status="FAILED", error="no completed sink")
            rt.log("abort", error=result["error"])
        else:
            result = rt.invoke("final", "root", "finalize", {**public, "status": status}, exports)
        if result["status"] == "SUCCESS" and any(
            x["status"] != "SUCCESS" for x in exports.values()
        ):
            result = {**result, "status": "PARTIAL", "error": "incomplete sink"}
            rt.log("partial", error=result["error"])
        return rt, result, status

    def evaluate(self, team, tasks, tag):
        # A task owns its complete DAG, store, budget and trace. Commit metrics in input order.
        def one(task):
            public = {"prompt": task["prompt"], "rows": task["rows"]}
            rt, result, status = self.solve(team, public, tag + "-" + task["id"])
            row = dict(
                run=rt.run_id,
                team=digest(team),
                passed=grade(task, result),
                answer=result.get("fields", {}),
                final_status=result["status"],
                status=status,
                activity=rt.activity,
                tokens=rt.budget.used,
                calls=rt.budget.calls,
                errors=rt.events,
            )
            return rt, row

        records = []
        with ThreadPoolExecutor(max_workers=self.jobs) as pool:
            for rt, row in pool.map(one, tasks):
                self.account(rt)
                append(self.path / "evaluations.jsonl", row)
                records.append(row)
        return records

    def propose(self, parent, train, results, tag):
        # Only public training inputs, grades, visible outputs & execution metadata.
        evidence = [
            dict(
                rows=t["rows"],
                answer=r["answer"],
                passed=r["passed"],
                status=r["status"],
                errors=r["errors"][:2],
            )
            for t, r in zip(train, results)
        ]
        failures = [e for e in evidence if not e["passed"]]
        successes = [e for e in evidence if e["passed"]]
        brief = dict(
            rule=RULE,
            team=parent,
            training=scores(results),
            objective="repair observed errors"
            if failures
            else "reduce total calls with unchanged correctness",
            evidence=(failures[:12] + successes[:2]) if failures else [],
            recent=[
                {k: r.get(k) for k in ("change", "reason", "accepted")} for r in self.history[-3:]
            ],
        )
        issue = self.control("diagnose", brief, tag + "-meta")["issue"]
        if issue.strip().upper() == "STOP":
            return None, issue, None
        if not failures:
            issue = (
                "No failed training tasks. Optimize cost only. Treat suggestions as hypotheses. "
                + issue
            )
        rt, advice, status = self.dispatch(parent, {**brief, "issue": issue}, tag + "-review", True)
        self.account(rt)
        if parent["nodes"] and not any(x["status"] == "SUCCESS" for x in advice.values()):
            raise ValueError("parent team produced no usable advice")
        child = self.control(
            "revise",
            dict(
                team=parent,
                rule=RULE,
                issue=issue,
                objective=brief["objective"],
                advice=advice,
                status=status,
            ),
            tag + "-revise",
        )
        return child["team"], issue, child["expected_change"]

    def record(self, row):
        self.history.append(row)
        append(self.path / "history.jsonl", row)
        print("round", row["round"], row["reason"], row.get("change", ""), flush=True)

    def run(self, rounds=5, train=20, selection=20, test=40, seed=42):
        if min(train, selection, test, rounds) < 1:
            raise ValueError("positive dataset sizes and rounds required")
        train_set, selection_set, test_set = (
            dataset(seed, k, n)
            for k, n in [("train", train), ("selection", selection), ("test", test)]
        )
        splits = [
            set(digest(t["rows"]) for t in part) for part in (train_set, selection_set, test_set)
        ]
        if len(set.union(*splits)) != train + selection + test:
            raise ValueError("overlapping tasks")
        save(
            self.path / "settings.json",
            dict(
                backend=self.backend.name,
                model=self.backend.model,
                seed=seed,
                jobs=self.jobs,
                train=train,
                selection=selection,
                test=test,
                rounds=rounds,
                limits=asdict(self.limits),
                data_hash=digest([train_set, selection_set, test_set]),
            ),
        )
        initial = self.control(
            "seed", dict(rule=RULE, examples=[t["rows"] for t in train_set[:2]]), "seed"
        )["team"]
        parent = initial
        self.archive(parent, True)
        for i in range(1, rounds + 1):
            tag = f"g{i:02}"
            results = self.evaluate(parent, train_set, tag + "-train")
            row = dict(round=i, parent=digest(parent), train=scores(results), accepted=False)
            try:
                child, issue, change = self.propose(parent, train_set, results, tag)
            except ValueError as exc:
                self.record(dict(row, reason=str(exc)))
                continue
            row.update(issue=issue, change=change)
            if child is None or child == parent:
                self.record(dict(row, reason="stop" if child is None else "unchanged"))
                if child is None:
                    break
                continue
            row.update(child=self.archive(child), diff=changes(parent, child))
            old = self.evaluate(parent, selection_set, tag + "-parent")
            new = self.evaluate(child, selection_set, tag + "-child")
            active = active_change(
                parent, child, [x["activity"] for x in old], [x["activity"] for x in new]
            )
            p, c = scores(old), scores(new)
            row.update(before=p, after=c, active=active)
            if active and prefer(p, c):
                parent = child
                self.archive(parent, True)
                row.update(
                    accepted=True,
                    reason="higher score" if c["passed"] > p["passed"] else "lower cost",
                )
            else:
                row["reason"] = "inactive" if not active else "no improvement"
            self.record(row)
        # The test stream starts only after the last adoption decision.
        save(self.path / "frozen.json", parent)
        search_usage = self.total.copy()
        held_out = {}
        for label, team in [
            ("root", validate({"nodes": {}, "edges": []})),
            ("seed", initial),
            ("winner", parent),
        ]:
            self.archive(team)
            held_out[label] = scores(self.evaluate(team, test_set, "test-" + label))
        report = dict(
            backend=self.backend.name,
            model=self.backend.model,
            initial=digest(initial),
            winner=digest(parent),
            rounds=len(self.history),
            accepted=sum(x["accepted"] for x in self.history),
            held_out=held_out,
            development=search_usage,
            total=self.total,
        )
        save(self.path / "report.json", report)
        return report
