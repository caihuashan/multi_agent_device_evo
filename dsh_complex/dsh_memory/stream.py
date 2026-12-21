"""Accumulate the current experiment's stream sweeps and use DSH group induction."""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import tempfile

from . import interventions, knowledge
from .proposal_wiki import build_routes, routed_evidence
from .stream_prefetch import prefetch_stream
from .trajectory_bank import ingest_lines, ingest_archive, recall

MODULES = Path(__file__).resolve().parents[1] / "modules"


@dataclass
class PreparedRound:
    request: dict
    report: dict
    windows: list | None
    history: list
    incumbent: str
    domain: str


INTERNAL_MEMORY_MODES = ("none", "task_contrast", "in_domain_full", "cross_domain")
WEB_SEARCH_MODES = ("none", "content", "structure", "dual")


def _aggregate_web_audits(direction_audits: dict) -> dict:
    totals = {
        "content_anchors_considered": 0,
        "content_cache_hits": 0,
        "content_queries_skipped": 0,
        "content_queries_sanitized_empty": 0,
        "content_searches_executed": 0,
        "content_empty_hits": 0,
        "content_distill_abstained": 0,
        "content_clues_accepted": 0,
        "structural_signatures_considered": 0,
        "structural_cache_hits": 0,
        "structural_queries_empty": 0,
        "structural_searches_executed": 0,
        "structural_empty_hits": 0,
        "structural_distill_abstained": 0,
        "structural_patterns_accepted": 0,
    }
    mode = "none"
    provider = None
    for entry in direction_audits.values():
        web = (entry or {}).get("web_audit") or {}
        if web.get("mode") and web["mode"] != "none":
            mode = web["mode"]
        if web.get("provider"):
            provider = web["provider"]
        for key in totals:
            totals[key] += int(web.get(key, 0) or 0)
    return {"mode": mode, "provider": provider, **totals}


class ExperienceMemory:
    def __init__(
        self,
        output,
        proposer,
        *,
        analyzer,
        executor_model=None,
        retrieval_mode=None,
        retrieval_routes=(),
        retrieval_sources=(),
        r1_kinds=None,
        retrieval_search=None,
        internal_memory_mode=None,
        cross_domain_indexes=None,
        web_search_mode=None,
        web_search_provider=None,
        web_search_url=None,
        web_search_model=None,
        web_search_api_key=None,
        pareto_feedback=None,
        evolution_wiki=None,
        c4_interpretation=None,
        proposal_budget=None,
    ):
        self.home = Path(output) / "stream_memory"
        self.home.mkdir(exist_ok=True, parents=True)
        self.reader = MODULES / "induction.mjs"
        self.env = os.environ.copy()
        if not self.env.get("DSH_SUMMARY_BASE_URL"):
            self.env["DSH_SUMMARY_BASE_URL"] = proposer.base_url
            self.env.setdefault("DSH_SUMMARY_API_KEY", proposer.api_key)
        self.env.setdefault("DSH_SUMMARY_MODEL", proposer.model)
        if ":4141" in self.env["DSH_SUMMARY_BASE_URL"] and self.env["DSH_SUMMARY_MODEL"] in ("gpt-6.2-sol", "gpt-6.3-astra"):
            self.env.setdefault("DSH_SUMMARY_API", "responses")
        if cross_domain_indexes is not None:
            resolved_indexes = [str(Path(p).resolve()) for p in cross_domain_indexes]
            self.env["DSH_CROSS_DOMAIN_INDEXES"] = json.dumps(resolved_indexes)
        if internal_memory_mode is not None:
            norm_internal = str(internal_memory_mode).strip().lower()
            if norm_internal not in INTERNAL_MEMORY_MODES:
                raise ValueError(
                    f"Invalid internal_memory_mode={internal_memory_mode!r}; expected one of {INTERNAL_MEMORY_MODES}"
                )
            self.env["DSH_INTERNAL_MEMORY_MODE"] = norm_internal
        elif self.env.get("DSH_INTERNAL_MEMORY_MODE"):
            norm_internal = self.env["DSH_INTERNAL_MEMORY_MODE"].strip().lower()
            if norm_internal not in INTERNAL_MEMORY_MODES:
                raise ValueError(
                    f"Invalid DSH_INTERNAL_MEMORY_MODE={norm_internal!r}; expected one of {INTERNAL_MEMORY_MODES}"
                )
            self.env["DSH_INTERNAL_MEMORY_MODE"] = norm_internal
        if web_search_mode:
            norm_web = str(web_search_mode).strip().lower()
            if norm_web not in WEB_SEARCH_MODES:
                raise ValueError(f"Invalid web_search_mode={web_search_mode!r}; expected one of {WEB_SEARCH_MODES}")
            self.env["DSH_WEB_SEARCH_MODE"] = norm_web
        active_web_mode = self.env.get("DSH_WEB_SEARCH_MODE", "none").strip().lower() or "none"
        if active_web_mode != "none" or set(retrieval_routes) & {"R2", "R3"}:
            provider = web_search_provider or self.env.get("DSH_WEB_SEARCH_PROVIDER") or "responses-web"
            self.env["DSH_WEB_SEARCH_PROVIDER"] = provider
            if web_search_url:
                self.env["DSH_WEB_SEARCH_URL"] = str(web_search_url)
            elif provider == "responses-web" and not retrieval_routes:
                self.env.setdefault("DSH_WEB_SEARCH_URL", proposer.base_url or self.env["DSH_SUMMARY_BASE_URL"])
            if web_search_model:
                self.env["DSH_WEB_SEARCH_MODEL"] = str(web_search_model)
            else:
                self.env.setdefault("DSH_WEB_SEARCH_MODEL", proposer.model or self.env["DSH_SUMMARY_MODEL"])
            if web_search_api_key:
                self.env["DSH_WEB_SEARCH_API_KEY"] = str(web_search_api_key)
            elif not retrieval_routes and getattr(proposer, "api_key", None):
                self.env.setdefault("DSH_WEB_SEARCH_API_KEY", proposer.api_key)
        if evolution_wiki is not None:
            self.env["DSH_EVOLUTION_WIKI"] = "on" if evolution_wiki else "off"
        full_memory = self.effective_internal_memory_mode in ("in_domain_full", "cross_domain")
        self.wiki_enabled = full_memory and self.env.get("DSH_EVOLUTION_WIKI", "on") != "off"
        if c4_interpretation is None:
            c4_interpretation = self.env.get("DSH_C4_INTERPRETATION", "on")
        if isinstance(c4_interpretation, str):
            if c4_interpretation not in ("on", "off"):
                raise ValueError("Expected on/off for C4 interpretation")
            c4_interpretation = c4_interpretation == "on"
        if not isinstance(c4_interpretation, bool):
            raise ValueError("Expected a Boolean or on/off for C4 interpretation")
        self.c4_interpretation = self.wiki_enabled and c4_interpretation
        if pareto_feedback is None:
            pareto_feedback = self.env.get("DSH_PARETO_FEEDBACK", "on") != "off"
        self.pareto_feedback = full_memory and pareto_feedback
        self.proposal_budget = int(proposal_budget if proposal_budget is not None else
                                   self.env.get("DSH_PROPOSAL_BUDGET", "48000"))
        if self.proposal_budget < 1:
            raise ValueError("Proposal token budget must be positive")
        self.files = []
        self.full_memory = full_memory
        self.analyzer = analyzer
        self.executor_model = executor_model or self.env.get("DSH_EXECUTOR_MODEL") or "unreported"
        self.retrieval_mode = retrieval_mode or "unspecified"
        self._stream_parent = None
        self._proposals = {}
        self.retrieval = None
        if retrieval_routes or retrieval_sources or r1_kinds is not None or retrieval_search:
            from .retrieval import Retrieval
            if not self.wiki_enabled or self.effective_internal_memory_mode != "in_domain_full" or active_web_mode != "none":
                raise ValueError("Proposal retrieval requires C4 without legacy cross-domain or Web routing")
            self.retrieval = Retrieval(self.home, analyzer, retrieval_routes, retrieval_sources, self.env,
                                       r1_kinds=r1_kinds, search=retrieval_search)

    def _check_retrieval(self, snapshot):
        if "c4" in snapshot:
            # Before this switch, all C4 runs requested interpretation, including failed ones.
            enabled = snapshot["c4"].get("audit", {}).get("interpretation_enabled", True)
            if enabled != self.c4_interpretation:
                raise ValueError("C4 interpretation changed. Use a separate output directory.")
        expected = self.retrieval.config if self.retrieval else None
        if snapshot.get("retrieval", {}).get("config") != expected:
            raise ValueError("Retrieval routes or source snapshots changed. Use a separate output directory.")

    def record_screen(self, number, parent, evaluated):
        if not self.full_memory:
            return
        # Retain only edit metadata for the next training sweep, regardless of Pareto feedback.
        self._stream_parent = parent
        self._proposals = {child.candidate_id: proposal for child, proposal in evaluated}
        if self.pareto_feedback:
            interventions.record_round(self.home, number, parent, evaluated, self.analyzer)

    @property
    def effective_internal_memory_mode(self) -> str:
        explicit = self.env.get("DSH_INTERNAL_MEMORY_MODE", "").strip().lower()
        if explicit:
            return explicit
        try:
            cross = json.loads(self.env.get("DSH_CROSS_DOMAIN_INDEXES", "[]"))
        except json.JSONDecodeError:
            cross = []
        return "cross_domain" if cross else "in_domain_full"

    @property
    def effective_web_search_mode(self) -> str:
        return self.env.get("DSH_WEB_SEARCH_MODE", "none").strip().lower() or "none"

    def _read(self, request):
        proc = subprocess.run(
            ["node", str(MODULES / "stream_memory.mjs"), str(self.reader)],
            input=json.dumps(request), text=True, stdout=subprocess.PIPE, env=self.env, check=True,
        )
        return json.loads(proc.stdout)

    def prefetch(self, path):
        return prefetch_stream(self, path)

    @property
    def bank(self):
        return self.home / "trajectories.sqlite"

    def ingest(self, archive):
        return ingest_archive(self.bank, archive)

    def ingest_lines(self, lines, source):
        return ingest_lines(self.bank, lines, source)

    def recall(self, **filters):
        return recall(self.bank, **filters)

    def prepare(self, archive, parent, domain, limit, *, native_home=None, native=True):
        """Read C3 through the current sweep and, when enabled, compile Wiki evidence windows."""
        files = [*self.files, str(archive)]
        request = {"home": str(self.home), "files": files}
        if native:
            request["native"] = {"complex_bundle": "policy" in parent.draft.parts}
            if native_home is not None:
                request["native"]["home"] = str(native_home)
        if self.files:
            request["previous"] = str(self.home / f"round_{len(self.files):02d}.json")
        request["c3"] = native
        if native and self.wiki_enabled:
            scope = dict(executor=self.executor_model, domain=domain, retrieval_mode=self.retrieval_mode)
            previous = {}
            if request.get("previous"):
                prior = json.loads(Path(request["previous"]).read_text(encoding="utf-8"))
                self._check_retrieval(prior)
                previous = prior.get("c4", {})
            if previous and previous.get("scope") != scope:
                raise ValueError("C4 executor or domain changed. Use a separate output directory.")
        history = []
        current = None
        if native and self.full_memory:
            if self.files and self._stream_parent is not None:
                current = interventions.record_stream(
                    self.home, len(files), self.files[-1], archive, self._stream_parent, parent,
                    self._proposals.get(parent.candidate_id, {}), self.analyzer,
                )
            history = interventions.recall(self.home, len(files), pareto_feedback=self.pareto_feedback)
            for item in history:
                if item["dimension"] == "stream_delta" and item["round"] == len(files):
                    if item["candidate"] != parent.bundle_digest:
                        raise ValueError("Stale stream_delta for a different incumbent")
                    request["stream_delta"] = dict(changes=parent.changed_modules, value=item["delta_id"],
                                                   summary=item["llm_summary"], modules=item["module_effects"])
        report = self._read(request)
        windows = None
        if native:
            report["groups"].extend(history)
            if self.wiki_enabled:
                if current is None and Path(archive).is_file():
                    current = interventions._read(parent, "stream", archive)
                windows = build_routes(report, history, limit, self.analyzer)
                report["c4"] = knowledge.compile_knowledge(
                    self.home, report, history, current or {}, parent, scope, previous, self.analyzer,
                    interpretation=self.c4_interpretation,
                )
                report.setdefault("memory_audit", {})["c4"] = report["c4"]["audit"]
                report.setdefault("memory_audit", {})["wiki_synthesis"] = report["wiki"].get("synthesis_audit")
            report.setdefault("memory_audit", {}).update(
                pareto_feedback=self.pareto_feedback,
                c3_counts=dict(Counter(g["dimension"] for g in report["groups"])),
                evolution_wiki_enabled=self.wiki_enabled, proposal_budget=self.proposal_budget)
        return PreparedRound(request, report, windows, history, parent.bundle_digest, domain)

    def materialize(self, prepared, planning):
        """Retrieve the selected evidence without committing a partial round."""
        report, request, history = prepared.report, prepared.request, prepared.history
        report["planning"] = planning
        with tempfile.NamedTemporaryFile(dir=self.home, mode="w", encoding="utf-8", delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            temp.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
            selections = {d["direction_id"]: d for d in planning["selected"]}
            joint = planning.get("proposal_mode") == "joint"
            unique, aliases = {}, {}
            for key, item in selections.items():
                signature = (tuple(item["task_ids"]), tuple(item["protect_task_ids"])) if joint else key
                aliases[key] = unique.setdefault(signature, key)
            distinct = {k: selections[k] for k in unique.values()}
            raw = self._read({**request, "prepared": str(temp), "directions": distinct,
                              "joint": joint}) if distinct else {}
            if joint and self.retrieval:
                report["retrieval"] = self.retrieval.run(report, distinct.values())
                report["memory_audit"]["retrieval"] = report["retrieval"]["audit"]
            packets = {key: deepcopy(raw[src]) for key, src in aliases.items()}
            direction_audits = {}
            for dir_id, pkt in packets.items():
                audit_meta = pkt.pop("_audit", None)
                if audit_meta is not None:
                    direction_audits[dir_id] = audit_meta
            if planning.get("proposal_mode") == "joint":
                outcomes = Counter(row["outcome"] for row in report["overview"])
                counts = dict(total=len(report["overview"]), **outcomes)
                if self.wiki_enabled:
                    patterns = report["wiki"]["failure_patterns"]
                    counts["top_failure_patterns"] = [
                        dict(mechanism=p["mechanism"][:160], count=p["count"]) for p in patterns[:8]
                    ]
                for key, packet in packets.items():
                    packet.pop("two_stage", None)
                    packet["round_statistics"] = counts
                    packet["route"] = selections[key].get("route", "sample")
                    packet["_proposal_budget"] = self.proposal_budget
                    for dimension in ("stream_delta", "pareto_delta"):
                        records = [r for r in history if r["dimension"] == dimension]
                        if records:
                            packet[dimension] = records
                            packet.setdefault("summary_ids", []).extend(r["delta_id"] for r in records)
                    if self.effective_internal_memory_mode != "none":
                        chosen = set(selections[key]["task_ids"] + selections[key]["protect_task_ids"])
                        packet["c3_summaries"] = [
                            dict(dimension=g["dimension"], value=g["value"],
                                 summary=str(g["llm_summary"]["summary"])[:420])
                            for g in report["groups"]
                            if (g["dimension"] == "task" and g["value"] in chosen)
                            or (g["dimension"] == "round" and g["value"] == report["round_id"])
                            or (g["dimension"] == "harness" and g["value"] == prepared.incumbent)
                        ]
                    if self.wiki_enabled:
                        packet["c4_wiki"] = routed_evidence(report["wiki"], selections[key])
                        packet["c4_wiki"]["knowledge"] = knowledge.retrieve(
                            report["c4"], packet["c4_wiki"], packet.get("wiki_pages", []))
                        if self.retrieval:
                            retrieved = report["retrieval"]["problems"]
                            packet["retrieved_knowledge"] = {
                                p["problem_id"]: retrieved[p["problem_id"]]
                                for p in packet["c4_wiki"]["failure_patterns"] if p["problem_id"] in retrieved}
                        for page in packet.get("wiki_pages", []):
                            page["page_type"] = "domain_knowledge"
                    else:
                        packet.pop("wiki_pages", None)
                    if self.executor_model != "unreported":
                        packet["executor_model"] = self.executor_model
                    packet["proposal_mode"] = "joint"
                    packet["round_id"] = report["round_id"]
                    packet["domain"] = prepared.domain
            report["directions"] = packets
            report["direction_audits"] = direction_audits
            report["web_audit"] = _aggregate_web_audits({k:direction_audits[k] for k in distinct if k in direction_audits})
            return report
        finally:
            temp.unlink(missing_ok=True)

    def commit(self, prepared, parent):
        """Publish the complete snapshot atomically, then advance the chronological cutoff."""
        files = prepared.request["files"]
        if (files[:-1] != self.files or prepared.incumbent != parent.bundle_digest
                or "directions" not in prepared.report):
            raise ValueError("Stale or incomplete memory round")
        path = self.home / f"round_{len(files):02d}.json"
        with tempfile.NamedTemporaryFile(dir=self.home, mode="w", encoding="utf-8", delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            temp.write_text(json.dumps(prepared.report, ensure_ascii=False), encoding="utf-8")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        self.files = files
        self._stream_parent = parent

    def resume(self, archive):
        """Restore a committed training sweep. Replay record_screen before the next sweep."""
        number = len(self.files) + 1
        report = json.loads((self.home / f"round_{number:02d}.json").read_text(encoding="utf-8"))
        self._check_retrieval(report)
        if report.get("round_id") != number or not Path(archive).is_file():
            raise ValueError("Cannot resume mismatched stream round")
        expected = {(r["task_id"], r["run_id"]) for r in report["overview"]}
        observed = set()
        with Path(archive).open(encoding="utf-8") as rows:
            for line in rows:
                row = json.loads(line)
                if (row["phase"] != "stream" or row["task"]["split"] != "train"
                        or row["round_idx"] != number):
                    raise ValueError("Expected training stream for the saved round")
                observed.add((row["task"]["task_id"], row["eval_result"]["run_id"]))
        if expected != observed:
            raise ValueError("Saved memory and training archive differ")
        self.files.append(str(archive))
        return report
