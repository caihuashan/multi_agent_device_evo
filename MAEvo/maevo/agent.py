"""All agent and control calls go through the same bounded loop."""
import time
from .artifacts import Store
from .tools import project_rows
from .backends import Transient
from .common import append, digest, encode
from .context import Budget, Limit, Limits, build
from .dag import PARTS, validate


def gate(mode, reply, contract, manifest):
    fields = reply.get("fields")
    if (
        not isinstance(fields, dict)
        or not isinstance(fields.get("summary"), str)
        or not fields["summary"].strip()
    ):
        raise ValueError("submit fields with nonempty summary")
    if len(encode(fields)) > 12000:
        raise ValueError("shorten the report")
    if mode in ("seed", "revise"):
        team = validate(fields.get("team"))
        if mode == "seed" and not team["nodes"]:
            raise ValueError("seed requires a worker")
        if mode == "revise" and not isinstance(fields.get("expected_change"), str):
            raise ValueError("include expected_change")
        fields["team"] = team
    if mode == "diagnose" and not isinstance(fields.get("issue"), str):
        raise ValueError("include issue")
    if mode == "final":
        ids = fields.get("ids")
        if (
            not isinstance(ids, list)
            or not all(isinstance(i, str) for i in ids)
            or type(fields.get("count")) is not int
            or len(ids) != fields["count"]
        ):
            raise ValueError("submit array ids and consistent integer count")
    for k in PARTS:
        data = fields if k == "fields" else manifest[k]
        missing = [n for n in contract.get(k, []) if data.get(n) is None]
        if missing:
            raise ValueError(f"missing {k}: {missing}")
    return fields


class Runtime:
    def __init__(self, backend, directory, run_id, limits=Limits()):
        self.backend, self.run_id, self.limits = backend, run_id, limits
        self.store = Store(directory / "artifacts" / run_id, run_id)
        self.path = directory / "traces" / (run_id + ".jsonl")
        self.budget = Budget(limits)
        self.activity, self.events = {}, []

    def log(self, kind, **values):
        record = {"event": kind, **values}
        append(self.path, record)
        if kind in ("error", "retry", "trim"):
            self.events.append(record)

    def _model(self, payload, root, deadline, owner):
        for attempt in range(3):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if attempt:
                    raise Transient("service retry deadline")
                raise Limit("TIMEOUT")
            reserved = self.budget.reserve(payload, root)
            try:
                reply, usage = self.backend.generate(payload, self.limits.output, remaining)
            except Transient as exc:
                self.log("retry", owner=owner, reason=str(exc), charged=reserved)
                if attempt == 2 or time.monotonic() >= deadline:
                    raise
                time.sleep(min(remaining, 0.3 * 2**attempt))
                continue
            self.budget.settle(reserved, usage)
            if time.monotonic() > deadline:
                raise Limit("TIMEOUT")
            self.log(
                "call", owner=owner, reply=reply, tokens=usage if usage is not None else reserved
            )
            return reply

    def _tool(self, mode, owner, call, manifest, task, contract):
        if call["tool"] == "read" and mode in ("solve", "final"):
            return self.store.read(
                owner, call.get("ref"), call.get("offset", 0), call.get("limit", 4096)
            )
        if call["tool"] in ("publish", "project") and mode == "solve":
            stage, name = call.get("stage"), call.get("name")
            if stage not in ("intermediate", "final") or not isinstance(name, str):
                raise ValueError("invalid output slot")
            if call["tool"] == "project":
                if name not in contract.get(stage, []):
                    raise ValueError("view not requested by an outgoing edge")
                content = project_rows(task, name)
            else:
                if name in task.get("views", {}):
                    raise ValueError("use project to publish this named view")
                content = call.get("content")
            item = self.store.stage(owner, stage, name, content)
            manifest[stage][name] = item
            return item
        raise ValueError("unsupported action for this mode")

    def invoke(self, mode, node, role, task, inbox=None, contract=None):
        """Retry only a stalled worker, with new history and entirely new staging."""
        inbox, contract = inbox or {}, contract or {}
        start, start_calls = self.budget.used, self.budget.calls
        deadline = time.monotonic() + self.limits.seconds
        for attempt in (1, 2):
            owner = f"{node}/{attempt}"
            result = self._attempt(mode, owner, role, task, inbox, contract, deadline)
            if not (
                mode == "solve"
                and attempt == 1
                and result.get("error") == "NO_PROGRESS"
                and result["status"] == "FAILED"
            ):
                break
            self.log("retry", owner=owner, reason="fresh attempt")
        result["trace_id"] = self.run_id + "/" + owner
        result["usage"] = dict(
            tokens=self.budget.used - start, calls=self.budget.calls - start_calls
        )
        if mode in ("solve", "review"):
            self.activity[node] = {
                "role": digest(role),
                "status": result["status"],
                "inbox": {
                    u: {k: sorted(p.get(k, {})) for k in PARTS}
                    for u, p in inbox.items()
                    if not p["missing"]
                },
                "read": result["reads"],
            }
        self.log("result", owner=owner, result=result)
        return result

    def _attempt(self, mode, owner, role, task, inbox, contract, deadline):
        self.store.grant(owner, inbox)
        base = dict(mode=mode, role=role, task=task, inbox=inbox, contract=contract)
        self.log("start", owner=owner, **base)
        manifest = {"intermediate": {}, "final": {}}
        history, reads = [], []
        correction = tools = streak = 0
        last = None
        error = "TURNS_EXHAUSTED"
        partial_fields = {}
        try:
            for _ in range(self.limits.turns):
                payload = build({**base, "staged": manifest}, history, self.limits)
                if payload["omitted_pairs"]:
                    self.log("trim", owner=owner, omitted=payload["omitted_pairs"])
                reply = self._model(payload, mode not in ("solve", "review"), deadline, owner)
                if not isinstance(reply, dict):
                    reply = {"invalid": True}
                if "tool" in reply:
                    tools += 1
                    if tools > self.limits.tools:
                        raise Limit("TOOL_BUDGET")
                    try:
                        obs = self._tool(mode, owner, reply, manifest, task, contract)
                        if reply["tool"] == "read":
                            reads.append(reply["ref"])
                    except ValueError as exc:
                        obs = {"error": str(exc)}
                    marker = digest([reply, obs])
                    streak = streak + 1 if marker == last else 1
                    last = marker
                    if streak >= 4:
                        raise Limit("NO_PROGRESS")
                    if streak == 3:
                        obs = {**obs, "warning": "no new evidence, change strategy"}
                    pair = {"call_id": tools, "action": reply, "observation": obs}
                    history.append(pair)
                    self.log("tool", owner=owner, **pair)
                    continue
                if reply.get("status") == "PARTIAL":
                    fields = reply.get("fields", {})
                    if isinstance(fields, dict) and isinstance(fields.get("summary"), str):
                        partial_fields = {"summary": fields["summary"][:2000]}
                    error = "INCOMPLETE"
                    break
                try:
                    if reply.get("status", "SUCCESS") != "SUCCESS":
                        raise ValueError("use SUCCESS or PARTIAL")
                    fields = gate(mode, reply, contract, manifest)
                except ValueError as exc:
                    self.log("error", owner=owner, reason=str(exc))
                    if correction:
                        raise Limit("INVALID_OUTPUT")
                    correction += 1
                    history.append({"reply": reply, "repair": str(exc)})
                    continue
                self.store.commit(owner, manifest)
                return dict(status="SUCCESS", fields=fields, reads=reads, **manifest)
        except Limit as exc:
            error = str(exc)
        self.log("error", owner=owner, reason=error)
        if manifest["intermediate"] or partial_fields:
            self.store.commit(owner, manifest, partial=True)
            return dict(
                status="PARTIAL",
                error=error,
                fields=partial_fields,
                reads=reads,
                intermediate=manifest["intermediate"],
            )
        return dict(status="TIMEOUT" if error == "TIMEOUT" else "FAILED", error=error, reads=reads)
