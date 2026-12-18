"""A team is pure data. Only direct producers can contribute to an inbox."""
from copy import deepcopy
from graphlib import TopologicalSorter

PARTS = ("fields", "intermediate", "final")
STATUSES = {"SUCCESS", "PARTIAL", "FAILED", "TIMEOUT", "SKIPPED"}
RESERVED = {"root", "meta", "evaluator"}


def normalize(raw):
    if isinstance(raw, list) and len(raw) == 2:
        raw = {"source": raw[0], "target": raw[1], "fields": ["summary"]}
    allowed = {"source", "target", "required", "allow_partial", *PARTS}
    if not isinstance(raw, dict) or set(raw) - allowed:
        raise ValueError("unknown edge key")
    edge = {"required": True, "allow_partial": False, **raw}
    if not all(isinstance(edge.get(k), str) for k in ("source", "target")):
        raise ValueError("bad endpoint")
    if not all(isinstance(edge[k], bool) for k in ("required", "allow_partial")):
        raise ValueError("edge flags must be booleans")
    for k in PARTS:
        names = edge.get(k, [])
        if (
            not isinstance(names, list)
            or len(names) > 12
            or not all(isinstance(x, str) and x.isidentifier() and len(x) <= 64 for x in names)
            or len(names) != len(set(names))
        ):
            raise ValueError("invalid or duplicate selector")
        edge[k] = sorted(names)
    if edge["allow_partial"] and edge["final"]:
        raise ValueError("partial cannot promise a final artifact")
    return edge


def compile_team(team, limit=4):
    if not isinstance(team, dict) or set(team) != {"nodes", "edges"}:
        raise ValueError("team must have nodes and edges")
    nodes, raw_edges = team["nodes"], team["edges"]
    if not isinstance(nodes, dict) or len(nodes) > limit or not isinstance(raw_edges, list):
        raise ValueError("bad graph size or type")
    for node, prompt in nodes.items():
        if (
            not isinstance(node, str)
            or not node.isidentifier()
            or len(node) > 64
            or node.lower() in RESERVED
            or not isinstance(prompt, str)
            or not prompt.strip()
            or len(prompt) > 1500
        ):
            raise ValueError("invalid name or role")
    parents = {v: {} for v in sorted(nodes)}
    contracts = {v: {part: set() for part in PARTS} for v in nodes}
    for raw in raw_edges:
        e = normalize(raw)
        u, v = e["source"], e["target"]
        if u not in nodes or v not in nodes or u == v or u in parents[v]:
            raise ValueError("unknown node, self-loop or duplicate edge")
        parents[v][u] = e
        for part in PARTS:
            contracts[u][part].update(e[part])
    order = list(TopologicalSorter({v: sorted(ps) for v, ps in parents.items()}).static_order())
    edges = [parents[v][u] for v in parents for u in sorted(parents[v])]
    sinks = set(nodes) - {e["source"] for e in edges}
    for v in nodes:
        contracts[v]["fields"].add("summary")
        contracts[v] = {k: sorted(val) for k, val in contracts[v].items()}
    spec = {"nodes": dict(sorted(nodes.items())), "edges": edges}
    return spec, order, parents, contracts, sorted(sinks)


def validate(team):
    return compile_team(team)[0]


def review_view(team):
    return validate(
        {
            "nodes": team["nodes"],
            "edges": [
                {
                    "source": e["source"],
                    "target": e["target"],
                    "required": e["required"],
                    "fields": ["summary"],
                }
                for e in validate(team)["edges"]
            ],
        }
    )


def project(result, edge):
    status = result["status"]
    missing = {"status": status, "missing": True}
    if status != "SUCCESS" and not (status == "PARTIAL" and edge["allow_partial"]):
        return missing
    packet = {"status": status, "missing": False}
    for k in PARTS:
        data = result.get(k, {})
        if any(data.get(name) is None for name in edge[k]):
            return missing
        packet[k] = {name: deepcopy(data[name]) for name in edge[k]}
    return packet


def run_dag(team, task, invoke):
    spec, order, parents, contracts, sinks = compile_team(team)
    out = {}
    for v in order:
        inbox = {u: project(out[u], e) for u, e in sorted(parents[v].items())}
        if any(e["required"] and inbox[u]["missing"] for u, e in parents[v].items()):
            out[v] = {"status": "SKIPPED", "error": "missing_dependency"}
            continue
        result = invoke(v, spec["nodes"][v], deepcopy(task), inbox, contracts[v])
        if result["status"] not in STATUSES:
            raise ValueError("bad runtime result")
        out[v] = result
    exports = {}
    for v in sinks:
        r = out[v]
        packet = {"status": r["status"]}
        if r["status"] in {"SUCCESS", "PARTIAL"}:
            packet["fields"] = deepcopy(r.get("fields", {}))
        if r["status"] == "SUCCESS":
            packet["final"] = deepcopy(r.get("final", {}))
        exports[v] = packet
    return exports, {v: r["status"] for v, r in out.items()}
