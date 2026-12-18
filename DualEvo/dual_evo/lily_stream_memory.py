"""Native Lily MemoryBank backed cumulative stream planner & 2-stage evidence assembler for DualEvo.

Replaces the external DSH Node subprocess (`stream_memory.mjs` + `dsh/modules/induction.mjs`) when
`consolidation_mode == "stream_memory"` is paired with Lily's native 4-tier `MemoryBank`
(`trajectory` + multi-dimensional `episode` [`task`, `harness`, `round`] + `wiki` + `insight`).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dual_evo.lily_client import LilyClient
from dual_evo.stream_planning import _ask, select_directions
from dual_evo.types import DualEvoArchiveEntry, OrthogonalRepairDirection

_SECRET_KV_RE = re.compile(
    r"""((?:access_token|password|api_key|secret)["']?\s*[:=]\s*["']?)[^\s"',}]+""",
    flags=re.IGNORECASE,
)
_BEARER_RE = re.compile(r"(Bearer\s+)[^\s,\"']+", flags=re.IGNORECASE)
_TOKEN_WORD_RE = re.compile(r"[a-z0-9_]{3,}")


def _redact_text(value: Any) -> str:
    text = str(value or "")
    text = _BEARER_RE.sub(r"\1[redacted]", text)
    text = _SECRET_KV_RE.sub(r"\1[redacted]", text)
    return text


def _excerpt(value: Any, limit: int) -> str:
    text = _redact_text(value)
    if len(text) <= limit:
        return text
    half = max(1, limit // 2)
    return f"{text[:half]} […] {text[-half:]}"


def _redact_json_obj(obj: Any, key: str = "") -> Any:
    if key and re.match(r"^(?:authorization|api[_-]?key|access[_-]?token|password|secret)$", key, flags=re.IGNORECASE):
        return "[redacted]"
    if isinstance(obj, str):
        return _redact_text(obj)
    if isinstance(obj, list):
        return [_redact_json_obj(item) for item in obj]
    if isinstance(obj, dict):
        return {str(k): _redact_json_obj(v, str(k)) for k, v in obj.items()}
    return obj


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_WORD_RE.findall((text or "").lower()))


@dataclass
class _StreamRunRef:
    run_id: str
    task_id: str
    round_id: int
    candidate_id: str
    harness_version: str | None
    outcome: str
    score: float
    has_steps: bool
    path: Path
    offset: int
    length: int


def _step_view(run_id: str, step: dict[str, Any], fallback_idx: int = 0) -> dict[str, Any]:
    s_idx = step.get("step_index", fallback_idx)
    return {
        "ref": f"trace/{run_id}/steps/{s_idx}",
        "tool": str(step.get("tool") or "tool"),
        "action": _excerpt(step.get("target_hint", ""), 180),
        "observation": _excerpt(step.get("output_excerpt", ""), 260),
        "error": bool(step.get("is_error", False)),
        "blocked": bool(step.get("workflow_blocked", False)),
    }


def _read_row(run: _StreamRunRef) -> dict[str, Any]:
    with run.path.open("rb") as fh:
        fh.seek(run.offset)
        raw = fh.read(run.length)
    if len(raw) != run.length:
        raise RuntimeError(f"Incomplete archived stream row for run {run.run_id} in {run.path}")
    return json.loads(raw.decode("utf-8"))


def _build_comparison(run: _StreamRunRef, match: str) -> dict[str, Any]:
    row = _read_row(run)
    parsed = row.get("parsed") or {}
    steps = list(parsed.get("steps") or [])
    if not steps:
        synthetic_obs = parsed.get("final_assistant_text") or parsed.get("verifier_summary") or ""
        step_views = [
            {
                "ref": f"trace/{run.run_id}/steps/0",
                "tool": "assistant_turn",
                "action": "final_response",
                "observation": _excerpt(synthetic_obs, 260),
                "error": run.outcome == "failure",
                "blocked": False,
            }
        ]
    else:
        err_indices = [
            i for i, s in enumerate(steps)
            if s.get("is_error") or s.get("workflow_blocked")
        ]
        around = [j for i in err_indices[-2:] for j in (i - 1, i, i + 1)]
        if len(steps) <= 12:
            chosen = list(range(len(steps)))
        else:
            anchors = [0, 1, *(err_indices[:1]), *around, len(steps) // 2, len(steps) - 3, len(steps) - 2, len(steps) - 1]
            chosen = sorted({i for i in anchors if 0 <= i < len(steps)})
        step_views = [_step_view(run.run_id, steps[i], i) for i in chosen]

    return {
        "run_id": run.run_id,
        "task_id": run.task_id,
        "harness_version": run.harness_version or run.candidate_id,
        "round_id": run.round_id,
        "match": match,
        "outcome": run.outcome,
        "goal": _excerpt((row.get("task") or {}).get("prompt", ""), 500),
        "grade": _excerpt(parsed.get("verifier_summary", ""), 400),
        "final_answer": _excerpt(parsed.get("final_assistant_text", ""), 320),
        "official_checks": list(row.get("official_checks") or []),
        "total_steps": len(steps),
        "steps": step_views,
    }


def _hydrate_failure(run: _StreamRunRef) -> dict[str, Any]:
    row = _read_row(run)
    result = row.get("eval_result") or {}
    parsed = row.get("parsed") or {}
    ref = f"trace/{run.run_id}"
    raw_source = row.get("raw_trajectory") if row.get("raw_trajectory") is not None else parsed.get("steps")
    raw_str = json.dumps(_redact_json_obj(raw_source), ensure_ascii=False)
    attempts = [
        {"evidence": f"{ref}/raw/{pos}", "offset": pos, "text": raw_str[pos : pos + 6000]}
        for pos in range(0, max(1, len(raw_str)), 6000)
    ]
    return {
        "run_id": run.run_id,
        "task_id": run.task_id,
        "round_id": run.round_id,
        "harness_version": run.harness_version or run.candidate_id,
        "outcome": run.outcome,
        "grader": (row.get("task") or {}).get("domain"),
        "exit_code": result.get("verify_exit_code"),
        "capture_error": None if row.get("raw_trajectory") is not None else "No archived raw trajectory",
        "goals": [{"text": _redact_text((row.get("task") or {}).get("prompt", "")), "evidence": ref}],
        "attempts": attempts,
        "answers": [{"text": _redact_text(parsed.get("final_assistant_text", "")), "evidence": ref}],
        "endings": [
            {
                "grade": bool(result.get("passed", False)),
                "score": result.get("score"),
                "error": result.get("error"),
                "verifier": _redact_text(parsed.get("verifier_summary", "")),
                "evidence": ref,
            }
        ],
    }


def _evidence_refs_from_entry(entry: dict[str, Any], valid_run_ids: set[str], fallback_run_ids: list[str]) -> list[str]:
    refs: list[str] = []
    for ref_obj in entry.get("evidenceRefs") or []:
        if not isinstance(ref_obj, dict):
            continue
        rid = str(ref_obj.get("runId") or "")
        if not rid or rid not in valid_run_ids:
            continue
        step = ref_obj.get("step")
        ref_str = f"trace/{rid}/steps/{int(step)}" if isinstance(step, int) else f"trace/{rid}"
        if ref_str not in refs:
            refs.append(ref_str)
    if not refs:
        for rid in fallback_run_ids[:4]:
            if rid in valid_run_ids:
                refs.append(f"trace/{rid}")
    return refs


class LilyStreamMemory:
    """Cumulative `D_stream` planner & 2-stage direction evidence builder backed by Lily's native `MemoryBank`."""

    def __init__(self, client: LilyClient, *, bank_id: str, output_dir: Path) -> None:
        self.client = client
        self.bank_id = bank_id
        self.home = output_dir / "stream_memory"
        self.home.mkdir(parents=True, exist_ok=True)
        self.files: list[Path] = []

    def _index_stream_files(self, expected_domain: str) -> tuple[
        list[_StreamRunRef],
        dict[str, list[_StreamRunRef]],
        dict[str, _StreamRunRef],
        dict[str, str],
        list[dict[str, Any]],
    ]:
        all_runs: list[_StreamRunRef] = []
        by_task: dict[str, list[_StreamRunRef]] = {}
        current: dict[str, _StreamRunRef] = {}
        group_keys: dict[str, str] = {}
        overview: list[dict[str, Any]] = []
        latest_outcome: dict[str, str] = {}
        round_total = len(self.files)

        for idx, path in enumerate(self.files):
            offset = 0
            with path.open("rb") as fh:
                for line_no, raw_line in enumerate(fh, 1):
                    line_len = len(raw_line)
                    stripped = raw_line.rstrip(b"\r\n")
                    row = json.loads(stripped.decode("utf-8"))
                    task = row.get("task") or {}
                    if row.get("phase") != "stream" or task.get("split") != "train" or row.get("round_idx") != idx + 1:
                        raise RuntimeError("Expected a chronological training stream archive")
                    row_domain = str(task.get("domain") or "")
                    if not row_domain or row_domain != expected_domain:
                        raise RuntimeError(f"Expected stream domain {expected_domain!r}, got {row_domain!r}")
                    tid = str(task["task_id"])
                    gkey = str(task.get("group_key") or "")
                    if gkey:
                        group_keys[tid] = gkey
                    res = row.get("eval_result") or {}
                    parsed = row.get("parsed") or {}
                    steps = list(parsed.get("steps") or [])
                    rid = str(res.get("run_id") or f"round-{idx + 1}-row-{line_no}")
                    outcome = "success" if res.get("passed") else "failure"
                    run_ref = _StreamRunRef(
                        run_id=rid,
                        task_id=tid,
                        round_id=idx + 1,
                        candidate_id=str(row.get("candidate_id") or "incumbent"),
                        harness_version=row.get("bundle_digest"),
                        outcome=outcome,
                        score=float(res.get("score") or 0.0),
                        has_steps=bool(steps),
                        path=path,
                        offset=offset,
                        length=len(stripped),
                    )
                    if idx + 1 == round_total:
                        key_step = next(
                            (s for s in steps if s.get("is_error") or s.get("workflow_blocked")),
                            steps[-1] if steps else None,
                        )
                        overview.append(
                            {
                                "task_id": tid,
                                "run_id": rid,
                                "group": gkey,
                                "outcome": outcome,
                                "previous_outcome": latest_outcome.get(tid),
                                "score": run_ref.score,
                                "goal": _excerpt(task.get("prompt", ""), 320),
                                "verifier": _excerpt(parsed.get("verifier_summary", ""), 240),
                                "failed_checks": [
                                    c for c in (row.get("official_checks") or []) if c.get("status") == "Failed"
                                ][:3],
                                "key_step": _step_view(rid, key_step) if key_step else None,
                            }
                        )
                        current[tid] = run_ref
                    latest_outcome[tid] = outcome
                    offset += line_len
                    all_runs.append(run_ref)
                    by_task.setdefault(tid, []).append(run_ref)

        return all_runs, by_task, current, group_keys, overview

    def _compile_bank_state(
        self,
        *,
        domain: str,
        round_id: int,
        all_runs: list[_StreamRunRef],
        by_task: dict[str, list[_StreamRunRef]],
        group_keys: dict[str, str],
        overview: list[dict[str, Any]],
    ) -> dict[str, Any]:
        entries = self.client.get_memory_entries(self.bank_id, status="active")
        valid_run_ids = {r.run_id for r in all_runs}
        valid_task_ids = set(by_task.keys())

        dim_map = {
            "task": "task_id",
            "harness": "harness_id",
            "round": "round_id",
        }
        groups: list[dict[str, Any]] = []
        seen_task_values: set[str] = set()

        for entry in entries:
            if entry.get("layer") != "episode":
                continue
            entry_domain = str(entry.get("domain") or "")
            if entry_domain and entry_domain not in {domain, "general"}:
                continue
            raw_dim = str(entry.get("episodeDimension") or "task")
            mapped_dim = dim_map.get(raw_dim, "task_id")
            tids = [str(t) for t in (entry.get("taskIds") or []) if str(t) in valid_task_ids]
            cohort_key = str(entry.get("cohortKey") or "").strip()
            if mapped_dim == "task_id":
                value = cohort_key if cohort_key in valid_task_ids else (tids[0] if tids else "")
                if not value:
                    continue
                seen_task_values.add(value)
                fallback_runs = [r.run_id for r in by_task.get(value, [])]
            elif mapped_dim == "round_id":
                value = cohort_key or f"R{round_id}"
                m = re.match(r"^R?(\d+)$", value, flags=re.IGNORECASE)
                r_num = int(m.group(1)) if m else None
                fallback_runs = [r.run_id for r in all_runs if r_num is not None and r.round_id == r_num]
            else:
                value = cohort_key or str(entry.get("id") or "harness")
                fallback_runs = [
                    r.run_id
                    for r in all_runs
                    if value in {r.candidate_id, str(r.harness_version or "")}
                ]

            src_runs = [str(rid) for rid in (entry.get("sourceRunIds") or []) if str(rid) in valid_run_ids]
            run_ids = list(dict.fromkeys([*src_runs, *fallback_runs]))
            if not run_ids:
                continue

            ev_refs = _evidence_refs_from_entry(entry, valid_run_ids, run_ids)
            rules = [str(r).strip() for r in (entry.get("verifiedRulesOrWorkflow") or []) if str(r).strip()]
            goal_text = str(entry.get("goal") or "").strip()
            attempt_text = str(entry.get("attemptOutcome") or entry.get("summary") or "").strip()
            stop_text = str(entry.get("whenNotToApply") or "").strip()

            findings: list[dict[str, Any]] = []
            if rules:
                for rule in rules[:6]:
                    findings.append(
                        {
                            "goal": goal_text,
                            "trigger": str(entry.get("whenToApply") or ""),
                            "attempt_result": attempt_text or rule,
                            "action": rule,
                            "stop_or_skip": stop_text,
                            "evidence": ev_refs,
                            "counterevidence": [],
                        }
                    )
            elif attempt_text:
                findings.append(
                    {
                        "goal": goal_text,
                        "trigger": str(entry.get("whenToApply") or ""),
                        "attempt_result": attempt_text,
                        "action": str(entry.get("summary") or ""),
                        "stop_or_skip": stop_text,
                        "evidence": ev_refs,
                        "counterevidence": [],
                    }
                )

            groups.append(
                {
                    "dimension": mapped_dim,
                    "value": value,
                    "run_ids": run_ids,
                    "llm_summary": {
                        "id": str(entry.get("id") or f"{mapped_dim}_{value}"),
                        "verification": str(entry.get("verification") or "hypothesis"),
                        "summary": str(entry.get("summary") or attempt_text or entry.get("title") or ""),
                        "goal": goal_text,
                        "attempt_outcome": attempt_text,
                        "rules": rules,
                        "when_to_apply": str(entry.get("whenToApply") or ""),
                        "when_not_to_apply": stop_text,
                        "findings": findings,
                    },
                }
            )

        # Guarantee every stream task has a task_id group so no run is ever orphaned from planning.
        for tid, runs in by_task.items():
            if tid in seen_task_values:
                continue
            rids = [r.run_id for r in runs]
            outcomes = [f"R{r.round_id}:{r.outcome}" for r in runs]
            groups.append(
                {
                    "dimension": "task_id",
                    "value": tid,
                    "run_ids": rids,
                    "llm_summary": {
                        "id": f"stream_task_{tid}",
                        "verification": "verified" if any(r.outcome == "success" for r in runs) else "hypothesis",
                        "summary": f"Longitudinal outcomes on {tid}: {', '.join(outcomes)}.",
                        "goal": "",
                        "attempt_outcome": ", ".join(outcomes),
                        "rules": [],
                        "when_to_apply": "",
                        "when_not_to_apply": "",
                        "findings": [
                            {
                                "goal": "",
                                "trigger": "",
                                "attempt_result": ", ".join(outcomes),
                                "action": "",
                                "stop_or_skip": "",
                                "evidence": [f"trace/{rid}" for rid in rids[-4:]],
                                "counterevidence": [],
                            }
                        ],
                    },
                }
            )

        wiki_pages: dict[str, dict[str, Any]] = {}
        wiki_clues: dict[str, dict[str, Any]] = {}
        for entry in entries:
            if entry.get("layer") != "wiki":
                continue
            entry_domain = str(entry.get("domain") or "")
            if entry_domain and entry_domain not in {domain, "general"}:
                continue
            topic_id = str(entry.get("slug") or entry.get("id") or "").strip()
            if not topic_id:
                continue
            tids = [str(t) for t in (entry.get("taskIds") or []) if str(t) in valid_task_ids]
            src_runs = [str(rid) for rid in (entry.get("sourceRunIds") or []) if str(rid) in valid_run_ids]
            ev_refs = _evidence_refs_from_entry(entry, valid_run_ids, src_runs)
            member_ids: list[str] = []
            for idx_t, tid in enumerate(tids[:6]):
                cid = f"{topic_id}:clue:{idx_t}"
                task_run_ids = {r.run_id for r in by_task.get(tid, [])}
                clue_refs = [ref for ref in ev_refs if ref.split("/")[1] in task_run_ids]
                if not clue_refs:
                    clue_refs = [f"trace/{r.run_id}" for r in by_task.get(tid, [])[-2:]]
                if clue_refs:
                    wiki_clues[cid] = {
                        "task_id": tid,
                        "evidence": clue_refs,
                        "counterevidence": [],
                    }
                    member_ids.append(cid)
            rules = [str(r).strip() for r in (entry.get("verifiedRulesOrWorkflow") or []) if str(r).strip()]
            wiki_pages[topic_id] = {
                "topic_id": topic_id,
                "title": str(entry.get("title") or topic_id),
                "status": str(entry.get("verification") or "active"),
                "summary": str(entry.get("summary") or ""),
                "observation_gap": str(entry.get("attemptOutcome") or entry.get("summary") or ""),
                "acceptance_conditions": "; ".join(rules) or str(entry.get("whenToApply") or ""),
                "when_to_apply": str(entry.get("whenToApply") or ""),
                "limits": str(entry.get("whenNotToApply") or ""),
                "rules": rules,
                "task_ids": tids,
                "members": member_ids,
            }

        insights: list[dict[str, Any]] = []
        for entry in entries:
            if entry.get("layer") != "insight":
                continue
            topic_id = str(entry.get("slug") or entry.get("id") or "").strip()
            if not topic_id:
                continue
            src_domains = [
                str(d) for d in (entry.get("sourceDomains") or [entry.get("domain") or "general"]) if d
            ]
            rules = [str(r).strip() for r in (entry.get("verifiedRulesOrWorkflow") or []) if str(r).strip()]
            src_runs = [str(rid) for rid in (entry.get("sourceRunIds") or []) if str(rid) in valid_run_ids]
            ev_refs = _evidence_refs_from_entry(entry, valid_run_ids, src_runs)
            insights.append(
                {
                    "topic_id": topic_id,
                    "id": str(entry.get("id") or topic_id),
                    "source_domain": ",".join(src_domains) if src_domains else "general",
                    "source_domains": src_domains,
                    "title": str(entry.get("title") or topic_id),
                    "status": str(entry.get("verification") or "active"),
                    "summary": str(entry.get("summary") or ""),
                    "rules": rules,
                    "when_to_apply": str(entry.get("whenToApply") or ""),
                    "limits": str(entry.get("whenNotToApply") or ""),
                    "task_ids": [str(t) for t in (entry.get("taskIds") or []) if str(t) in valid_task_ids],
                    "evidence_refs": ev_refs,
                }
            )

        return {
            "round_id": round_id,
            "memory_backend": "lily",
            "bank_id": self.bank_id,
            "groups": groups,
            "wiki": {
                "domain": domain,
                "usage": "training_stream",
                "group_keys": group_keys,
                "pages": wiki_pages,
                "clues": wiki_clues,
            },
            "insights": insights,
            "overview": overview,
        }

    @staticmethod
    def _select_wiki_pages_for_direction(
        wiki: dict[str, Any],
        tasks: list[str],
        query_tokens: set[str],
        *,
        limit: int = 4,
    ) -> list[dict[str, Any]]:
        task_set = set(tasks)
        scored: list[tuple[tuple[int, int, int], dict[str, Any]]] = []
        for page in (wiki.get("pages") or {}).values():
            p_tasks = set(page.get("task_ids") or [])
            overlap_tasks = len(task_set & p_tasks)
            page_tokens = _tokenize(
                f"{page.get('title', '')} {page.get('summary', '')} "
                f"{page.get('when_to_apply', '')} {' '.join(page.get('rules') or [])}"
            )
            overlap_words = len(query_tokens & page_tokens)
            if overlap_tasks == 0 and overlap_words == 0:
                continue
            verified_bonus = 1 if page.get("status") == "verified" else 0
            scored.append(((overlap_tasks, verified_bonus, overlap_words), page))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "topic_id": p["topic_id"],
                "title": p["title"],
                "status": p["status"],
                "summary": p["summary"],
                "observation_gap": p["observation_gap"],
                "acceptance_conditions": p["acceptance_conditions"],
                "when_to_apply": p["when_to_apply"],
                "limits": p["limits"],
                "rules": list(p.get("rules") or [])[:4],
                "matched_task_ids": sorted(task_set & set(p.get("task_ids") or [])),
            }
            for _, p in scored[:limit]
        ]

    @staticmethod
    def _select_insights_for_direction(
        insights: list[dict[str, Any]],
        tasks: list[str],
        query_tokens: set[str],
        *,
        limit: int = 4,
    ) -> list[dict[str, Any]]:
        task_set = set(tasks)
        scored: list[tuple[tuple[int, int, int, int], dict[str, Any]]] = []
        for ins in insights:
            i_tasks = set(ins.get("task_ids") or [])
            overlap_tasks = len(task_set & i_tasks)
            ins_tokens = _tokenize(
                f"{ins.get('title', '')} {ins.get('summary', '')} "
                f"{ins.get('when_to_apply', '')} {' '.join(ins.get('rules') or [])}"
            )
            overlap_words = len(query_tokens & ins_tokens)
            cross_bonus = 1 if len(ins.get("source_domains") or []) >= 2 else 0
            verified_bonus = 1 if ins.get("status") == "verified" else 0
            scored.append(((overlap_tasks, cross_bonus, verified_bonus, overlap_words), ins))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "topic_id": ins["topic_id"],
                "source_domain": ins["source_domain"],
                "source_domains": ins["source_domains"],
                "title": ins["title"],
                "status": ins["status"],
                "summary": ins["summary"],
                "rules": list(ins.get("rules") or [])[:4],
                "when_to_apply": ins["when_to_apply"],
                "limits": ins["limits"],
                "target_refs": list(ins.get("evidence_refs") or [])[:4],
            }
            for _, ins in scored[:limit]
        ]

    @staticmethod
    def _review_large_direction(
        proposer: Any,
        direction: OrthogonalRepairDirection,
        lessons: list[dict[str, Any]],
        failures: list[dict[str, Any]],
    ) -> dict[str, Any]:
        chunks: list[dict[str, Any]] = [{"lessons": lessons}]
        for fail in failures:
            for att in fail.get("attempts") or []:
                chunks.append(
                    {
                        "run_id": fail["run_id"],
                        "task_id": fail["task_id"],
                        "goal": fail.get("goals", [{}])[0].get("text", ""),
                        "attempt_chunk": att,
                        "ending": fail.get("endings", [{}])[0],
                    }
                )
        partials: list[str] = []
        batch: list[dict[str, Any]] = []
        batch_chars = 0
        for item in chunks:
            item_len = len(json.dumps(item, ensure_ascii=False))
            if batch and batch_chars + item_len > 20000:
                res = _ask(
                    proposer,
                    "Review this slice of failure trajectory and MemoryBank evidence for repair direction "
                    f"{direction.title!r}. Preserve exact failure triggers, tool/API observations, "
                    "supporting run/step refs, and counterevidence. "
                    'Return JSON {"digest":"concise factual synthesis, up to 2400 characters"}.',
                    batch,
                    1200,
                )
                partials.append(str(res.get("digest") or ""))
                batch, batch_chars = [], 0
            batch.append(item)
            batch_chars += item_len
        if batch:
            res = _ask(
                proposer,
                "Review this slice of failure trajectory and MemoryBank evidence for repair direction "
                f"{direction.title!r}. Preserve exact failure triggers, tool/API observations, "
                "supporting run/step refs, and counterevidence. "
                'Return JSON {"digest":"concise factual synthesis, up to 2400 characters"}.',
                batch,
                1200,
            )
            partials.append(str(res.get("digest") or ""))
        return {
            "direction_id": direction.direction_id,
            "title": direction.title,
            "chunk_digests": partials,
        }

    def plan(
        self,
        stream_file: str | Path,
        proposer: Any,
        parent: DualEvoArchiveEntry,
        domain: str,
        limit: int,
    ) -> tuple[list[OrthogonalRepairDirection], dict[str, Any]]:
        self.files.append(Path(stream_file).resolve())
        round_id = len(self.files)
        all_runs, by_task, current, group_keys, overview = self._index_stream_files(domain)
        report = self._compile_bank_state(
            domain=domain,
            round_id=round_id,
            all_runs=all_runs,
            by_task=by_task,
            group_keys=group_keys,
            overview=overview,
        )

        directions, planning = select_directions(proposer, report, parent, domain, limit)
        report["planning"] = planning

        packets: dict[str, dict[str, Any]] = {}
        overview_by_task = {row["task_id"]: row for row in overview}
        for direction in directions:
            tasks = list(direction.task_ids)
            task_set = set(tasks)
            failures: list[_StreamRunRef] = []
            for tid in tasks:
                cur_run = current.get(tid)
                if cur_run is None or cur_run.outcome != "failure":
                    raise RuntimeError(f"Unexpected failure assignment in direction {direction.direction_id}: {tid}")
                failures.append(cur_run)

            target_task_runs = [r for r in all_runs if r.task_id in task_set]
            target_run_ids = {r.run_id for r in target_task_runs}
            failure_run_ids = [r.run_id for r in failures]
            harnesses = {
                val
                for r in target_task_runs
                for val in (r.candidate_id, str(r.harness_version or ""))
                if val
            }

            matched_groups = [
                g
                for g in report["groups"]
                if (
                    (g["dimension"] == "task_id" and g["value"] in task_set)
                    or (
                        g["dimension"] == "harness_id"
                        and (g["value"] in harnesses or bool(set(g["run_ids"]) & target_run_ids))
                    )
                    or (
                        g["dimension"] == "round_id"
                        and (g["value"] in {f"R{round_id}", str(round_id)} or bool(set(g["run_ids"]) & set(failure_run_ids)))
                    )
                )
            ]
            lessons = [
                {"dimension": g["dimension"], "value": g["value"], **g["llm_summary"]}
                for g in matched_groups
            ]

            successes: dict[str, tuple[_StreamRunRef, str]] = {}

            def _keep_success(cand: _StreamRunRef | None, match_kind: str) -> None:
                if cand is not None and cand.outcome == "success" and cand.run_id not in successes:
                    successes[cand.run_id] = (cand, match_kind)

            for fail in failures:
                past_passes = [r for r in by_task.get(fail.task_id, []) if r.outcome == "success"]
                past_passes.sort(
                    key=lambda r: (
                        int(r.has_steps),
                        int(r.harness_version == fail.harness_version),
                        r.round_id,
                    ),
                    reverse=True,
                )
                if past_passes:
                    _keep_success(past_passes[0], "same_task_history")

            protect_ids = next(
                (
                    s["protect_task_ids"]
                    for s in planning["selected"]
                    if s["direction_id"] == direction.direction_id
                ),
                [],
            )
            for pid in protect_ids:
                _keep_success(current.get(pid), "planner_selected_current")

            if not successes:
                families = {group_keys.get(t) for t in tasks if group_keys.get(t)}
                same_group = next(
                    (
                        r
                        for r in current.values()
                        if r.outcome == "success" and r.has_steps and group_keys.get(r.task_id) in families
                    ),
                    None,
                )
                _keep_success(same_group, "same_group_current")
            if not successes:
                any_pass = next(
                    (r for r in current.values() if r.outcome == "success" and r.has_steps),
                    next((r for r in current.values() if r.outcome == "success"), None),
                )
                _keep_success(any_pass, "stream_passing_contrast")

            comparisons = [
                *[_build_comparison(f, "current_failure") for f in failures],
                *[_build_comparison(s_run, m_kind) for s_run, m_kind in successes.values()],
            ]

            approx_bytes = len(json.dumps(lessons, ensure_ascii=False)) + sum(f.length for f in failures)
            packet: dict[str, Any] = {
                "two_stage": True,
                "memory_backend": "lily",
                "bank_id": self.bank_id,
                "failure_run_ids": failure_run_ids,
                "success_run_ids": list(successes.keys()),
                "summary_ids": [str(item["id"]) for item in lessons],
                "comparison": comparisons,
            }
            if approx_bytes <= 24000:
                packet["evidence"] = {
                    "lessons": lessons,
                    "failures": [_hydrate_failure(f) for f in failures],
                }
            else:
                packet["review"] = self._review_large_direction(proposer, direction, lessons, [_hydrate_failure(f) for f in failures])

            query_blob = " ".join(
                [
                    direction.title,
                    direction.symptom_summary,
                    *(overview_by_task.get(t, {}).get("goal", "") for t in tasks),
                    *(overview_by_task.get(t, {}).get("verifier", "") for t in tasks),
                    *(item.get("summary", "") for item in lessons),
                ]
            )
            q_tokens = _tokenize(query_blob)
            wiki_hits = self._select_wiki_pages_for_direction(report["wiki"], tasks, q_tokens)
            if wiki_hits:
                packet["wiki_pages"] = wiki_hits
            insight_hits = self._select_insights_for_direction(report["insights"], tasks, q_tokens)
            if insight_hits:
                packet["cross_domain_pages"] = insight_hits

            packets[direction.direction_id] = packet

        report["directions"] = packets
        out_file = self.home / f"round_{round_id:02d}.json"
        out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return directions, report
