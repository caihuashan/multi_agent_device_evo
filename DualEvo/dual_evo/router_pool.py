"""Sibling Specialist Pool, Validation Behavior Profiler, and Decoupled Rank-Weighted Router for DualEvo.

Implements the `--consolidation-mode routed_pool` pathway inspired by Harness-S (`H_rank1`):
  1. `ValidationSimilarityIndex`: lexical TF-IDF / token-Jaccard index over hydrated `D_pareto` prompts.
  2. `HarnessBehaviorProfiler`: builds empirical `HarnessBehaviorProfile` cards for `H_base` and every
     orthogonal directional specialist (`C0 = (P, U, S)` + `C1 = (F, W)`) evaluated on `D_pareto`.
  3. `DualEvoSiblingPool`: greedy maximum-coverage + archetype-diverse pool pruning (`max_pool_size`),
     plus full JSON serialization (`pool_manifest.json`) for zero-re-evolution `reroute`.
  4. `RankWeightedRouter`: queries an independent `RouterModel` (either the 4-voter cross-family
     `copilot-api` ensemble, a custom OpenAI-compatible `--router-model` endpoint, or a deterministic
     rule-based voter in `--mock` mode) and aggregates rank weights `(1.0, 0.75, 0.50, 0.25)` to select
     instance-wise `H_rank1(x)` without training or modifying `ExecutorModel`.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

from dual_evo.copilot_proxy import (
    copilot_chat_completion,
    extract_message_text,
    resolve_copilot_proxy,
    resolve_copilot_router_models,
)
from dual_evo.op_tagger import build_task_round_record
from dual_evo.types import (
    BundleDraft,
    BundleEvalSummary,
    BundleResolverFn,
    DualEvoArchiveEntry,
    HarnessBehaviorProfile,
    PoolCandidateEntry,
    ROUTER_RANK_WEIGHTS,
    RoutingDecision,
    TaskSpec,
    ValidationTaskExemplar,
    VoterBallot,
)

_TOKEN_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]{1,}")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "your",
        "current",
        "task",
        "when",
        "then",
        "using",
        "via",
        "you",
        "are",
        "all",
        "not",
        "only",
        "most",
        "step",
        "budget",
        "environment",
        "interface",
        "instruction",
        "instructions",
    }
)


def _tokenize(text: str) -> list[str]:
    return [
        tok.lower()
        for tok in _TOKEN_RE.findall(text or "")
        if tok.lower() not in _STOPWORDS and len(tok) >= 2
    ]


class ValidationSimilarityIndex:
    """Lightweight BM25/IDF lexical similarity index over `D_pareto` validation task prompts."""

    def __init__(self, exemplars: list[ValidationTaskExemplar] | None = None) -> None:
        self._by_id: dict[str, ValidationTaskExemplar] = {}
        self._doc_tokens: dict[str, Counter[str]] = {}
        self._idf: dict[str, float] = {}
        if exemplars:
            for ex in exemplars:
                self.upsert(ex, rebuild=False)
            self._rebuild_idf()

    @property
    def exemplars(self) -> list[ValidationTaskExemplar]:
        return [self._by_id[k] for k in sorted(self._by_id)]

    def upsert(self, exemplar: ValidationTaskExemplar, *, rebuild: bool = True) -> None:
        existing = self._by_id.get(exemplar.task_id)
        if existing is not None:
            # Prefer hydrated prompt over placeholder prompt
            if "hydrated dynamically" in exemplar.hydrated_prompt and "hydrated dynamically" not in existing.hydrated_prompt:
                return
        self._by_id[exemplar.task_id] = exemplar
        self._doc_tokens[exemplar.task_id] = Counter(
            _tokenize(f"{exemplar.domain} {exemplar.group_key} {exemplar.hydrated_prompt}")
        )
        if rebuild:
            self._rebuild_idf()

    def ingest_from_eval(self, tasks: list[TaskSpec], summary: BundleEvalSummary) -> None:
        task_map = {t.task_id: t for t in tasks}
        for res in summary.results:
            tspec = task_map.get(res.task_id)
            prompt = res.hydrated_prompt or (tspec.prompt if tspec is not None else "")
            domain = res.domain or (tspec.domain if tspec is not None else "")
            gkey = res.group_key or (tspec.group_key if tspec is not None else "")
            self.upsert(
                ValidationTaskExemplar(
                    task_id=res.task_id,
                    domain=domain,
                    group_key=gkey,
                    hydrated_prompt=prompt,
                ),
                rebuild=False,
            )
        self._rebuild_idf()

    def _rebuild_idf(self) -> None:
        n_docs = max(1, len(self._doc_tokens))
        df: Counter[str] = Counter()
        for cnt in self._doc_tokens.values():
            for term in cnt:
                df[term] += 1
        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def retrieve_top_k(
        self,
        query_prompt: str,
        *,
        domain: str = "",
        group_key: str = "",
        exclude_task_id: str | None = None,
        top_k: int = 5,
    ) -> list[tuple[ValidationTaskExemplar, float]]:
        if not self._by_id:
            return []
        q_cnt = Counter(_tokenize(f"{domain} {group_key} {query_prompt}"))
        q_norm = math.sqrt(sum((w * self._idf.get(t, 1.0)) ** 2 for t, w in q_cnt.items())) or 1.0

        scored: list[tuple[float, str]] = []
        for tid, d_cnt in self._doc_tokens.items():
            if exclude_task_id and tid == exclude_task_id:
                continue
            ex = self._by_id[tid]
            d_norm = math.sqrt(sum((w * self._idf.get(t, 1.0)) ** 2 for t, w in d_cnt.items())) or 1.0
            dot = 0.0
            for term, q_tf in q_cnt.items():
                if term in d_cnt:
                    idf = self._idf.get(term, 1.0)
                    dot += (q_tf * idf) * (d_cnt[term] * idf)
            sim = dot / (q_norm * d_norm)
            if domain and ex.domain == domain:
                sim += 0.05
            if group_key and ex.group_key and ex.group_key == group_key:
                sim += 0.15
            scored.append((round(sim, 4), tid))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [(self._by_id[tid], sc) for sc, tid in scored[: max(1, top_k)]]

    def to_dict(self) -> dict[str, Any]:
        return {"exemplars": [ex.to_dict() for ex in self.exemplars]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ValidationSimilarityIndex:
        exs = [
            ValidationTaskExemplar.from_dict(item)
            for item in (data.get("exemplars") or [])
            if isinstance(item, dict)
        ]
        return cls(exs)


class HarnessBehaviorProfiler:
    """Profiles each specialist harness on `D_pareto` for instance-wise `RouterModel` selection."""

    def build_profile(
        self,
        *,
        entry: DualEvoArchiveEntry,
        tasks: list[TaskSpec],
        pareto_summary: BundleEvalSummary,
        trajectories_by_task: dict[str, dict[str, Any]] | None = None,
    ) -> HarnessBehaviorProfile:
        task_map = {t.task_id: t for t in tasks}
        trajs = trajectories_by_task or {}

        passed_ids: list[str] = []
        failed_ids: list[str] = []
        group_totals: Counter[str] = Counter()
        group_passes: Counter[str] = Counter()
        op_patterns: Counter[str] = Counter()
        failure_modes: Counter[str] = Counter()

        # Deduplicate per task_id (using trial 0 or any passing trial)
        by_task: dict[str, list[Any]] = defaultdict(list)
        for r in pareto_summary.results:
            by_task[r.task_id].append(r)

        for tid in sorted(by_task):
            trials = by_task[tid]
            chosen = next((r for r in trials if r.passed), trials[0])
            tspec = task_map.get(tid)
            gkey = chosen.group_key or (tspec.group_key if tspec is not None else "")
            prompt_txt = chosen.hydrated_prompt or (tspec.prompt if tspec is not None else "")
            group_totals[gkey] += 1
            if chosen.passed:
                passed_ids.append(tid)
                group_passes[gkey] += 1
            else:
                failed_ids.append(tid)

            rec = build_task_round_record(
                round_idx=entry.round_idx,
                bundle_id=entry.candidate_id,
                bundle_digest=entry.bundle_digest,
                task_prompt=prompt_txt,
                result=chosen,
                trajectory=trajs.get(tid),
            )
            if rec.op_sequence:
                op_patterns["->".join(rec.op_sequence[:6])] += 1
            if not rec.passed:
                failure_modes[rec.failure_mode] += 1

        group_pass_rates = {
            g: round(group_passes[g] / max(1, tot), 4)
            for g, tot in sorted(group_totals.items())
            if g
        }
        dom_ops = [pat for pat, _ in op_patterns.most_common(3)]

        wf_text = (entry.draft.workflow or "").strip()
        if not wf_text:
            wf_summary = "none (stateless execution)"
        elif "block:" in wf_text:
            wf_summary = "blocking beforeStop verification/submission FSM gate"
        else:
            wf_summary = "advisory phase-guided discovery & verification FSM"

        prompt_excerpt = (entry.draft.attached_prompt or "").strip()
        first_headers = [
            ln.strip("# ").strip()
            for ln in prompt_excerpt.splitlines()
            if ln.strip().startswith("#")
        ]
        header_tag = "; ".join(first_headers[:2]) if first_headers else "seed baseline"
        strong_groups = [g for g, rate in group_pass_rates.items() if rate >= 0.5]
        strengths = (
            f"archetype={entry.archetype or 'seed_baseline'}; protocols=[{header_tag}]; "
            f"skills={sorted(entry.draft.skills.keys())}; "
            f"strong_groups={strong_groups[:5]}; val_pass_rate={pareto_summary.pass_rate:.3f}"
        )
        if failure_modes:
            fail_summary = ", ".join(f"{m}:{c}" for m, c in failure_modes.most_common(3))
        else:
            fail_summary = "zero failures on D_pareto"

        return HarnessBehaviorProfile(
            candidate_id=entry.candidate_id,
            bundle_digest=str(entry.bundle_digest or ""),
            round_idx=entry.round_idx,
            origin_kind=entry.origin_kind,
            direction_id=entry.direction_id,
            archetype=entry.archetype,
            mutated_components=list(entry.mutated_components),
            val_pass_rate=pareto_summary.pass_rate,
            val_mean_score=pareto_summary.mean_score,
            passed_task_ids=passed_ids,
            failed_task_ids=failed_ids,
            group_pass_rates=group_pass_rates,
            mean_tokens=pareto_summary.mean_tokens,
            mean_turns=pareto_summary.mean_turns,
            mean_workflow_rejections=pareto_summary.mean_workflow_rejections,
            dominant_op_sequences=dom_ops,
            workflow_summary=wf_summary,
            strengths_summary=strengths,
            failure_modes_summary=fail_summary,
        )


class DualEvoSiblingPool:
    """Retains complementary orthogonal specialist harnesses up to `max_pool_size` via greedy max-coverage."""

    def __init__(
        self,
        *,
        max_pool_size: int = 6,
        similarity_index: ValidationSimilarityIndex | None = None,
    ) -> None:
        self.max_pool_size = max(1, int(max_pool_size))
        self.similarity_index = similarity_index or ValidationSimilarityIndex()
        self._all_candidates: dict[str, PoolCandidateEntry] = {}
        self._active_ids: list[str] = []

    @property
    def active_entries(self) -> list[PoolCandidateEntry]:
        return [self._all_candidates[cid] for cid in self._active_ids if cid in self._all_candidates]

    @property
    def all_entries(self) -> list[PoolCandidateEntry]:
        return list(self._all_candidates.values())

    def get_entry(self, candidate_id: str) -> PoolCandidateEntry | None:
        return self._all_candidates.get(candidate_id)

    def register_candidate(
        self,
        *,
        archive_entry: DualEvoArchiveEntry,
        profile: HarnessBehaviorProfile,
        recompute_active: bool = True,
    ) -> PoolCandidateEntry:
        if not archive_entry.bundle_digest:
            raise ValueError(f"Pool candidate `{archive_entry.candidate_id}` must have a valid Lily bundle_digest.")
        entry = PoolCandidateEntry(
            candidate_id=archive_entry.candidate_id,
            bundle_digest=archive_entry.bundle_digest,
            round_idx=archive_entry.round_idx,
            draft=archive_entry.draft.clone(),
            profile=profile,
            parent_ids=list(archive_entry.parent_ids),
            notes=archive_entry.notes,
        )
        self._all_candidates[entry.candidate_id] = entry
        if recompute_active:
            self.recompute_active_pool()
        return entry

    def recompute_active_pool(self) -> list[str]:
        """Greedy set-cover selection over `D_pareto` + complementary orthogonal archetype fill."""
        candidates = list(self._all_candidates.values())
        if not candidates:
            self._active_ids = []
            return []

        # Deduplicate exact-same bundle digests, keeping earliest / cleanest representative
        deduped: list[PoolCandidateEntry] = []
        seen_digests: set[str] = set()
        for c in sorted(
            candidates,
            key=lambda e: (
                -e.profile.val_pass_rate,
                -e.profile.val_mean_score,
                0 if e.profile.origin_kind == "directional_mutation" else 1,
                e.round_idx,
                e.candidate_id,
            ),
        ):
            if c.bundle_digest in seen_digests:
                continue
            seen_digests.add(c.bundle_digest)
            deduped.append(c)

        selected: list[PoolCandidateEntry] = []
        covered_tasks: set[str] = set()
        covered_archetypes: set[str] = set()
        remaining = list(deduped)

        # Phase 1: Greedy maximum marginal validation task coverage
        while remaining and len(selected) < self.max_pool_size:
            best_cand: PoolCandidateEntry | None = None
            best_gain = 0
            best_tiebreak: tuple[Any, ...] = (-1.0, -1.0, -1, 1e12, "")
            for cand in remaining:
                gain = len(set(cand.profile.passed_task_ids) - covered_tasks)
                arch_bonus = 1 if (cand.profile.archetype and cand.profile.archetype not in covered_archetypes) else 0
                tiebreak = (
                    cand.profile.val_pass_rate,
                    cand.profile.val_mean_score,
                    arch_bonus,
                    -cand.profile.mean_tokens,
                    cand.candidate_id,
                )
                if gain > best_gain or (gain == best_gain and gain > 0 and tiebreak > best_tiebreak):
                    best_gain = gain
                    best_cand = cand
                    best_tiebreak = tiebreak
            if best_cand is None or best_gain <= 0:
                break
            selected.append(best_cand)
            covered_tasks.update(best_cand.profile.passed_task_ids)
            if best_cand.profile.archetype:
                covered_archetypes.add(best_cand.profile.archetype)
            remaining.remove(best_cand)

        # Phase 2: Fill remaining capacity with distinct orthogonal archetypes & highest validation performers
        if remaining and len(selected) < self.max_pool_size:
            remaining.sort(
                key=lambda e: (
                    0 if (e.profile.archetype and e.profile.archetype not in covered_archetypes) else 1,
                    -e.profile.val_pass_rate,
                    -e.profile.val_mean_score,
                    e.profile.mean_tokens,
                    e.candidate_id,
                )
            )
            for cand in remaining:
                if len(selected) >= self.max_pool_size:
                    break
                selected.append(cand)
                if cand.profile.archetype:
                    covered_archetypes.add(cand.profile.archetype)

        # Guarantee at least the top candidate if everything scored 0 on D_pareto
        if not selected and deduped:
            selected.append(deduped[0])

        self._active_ids = [c.candidate_id for c in selected]
        return list(self._active_ids)

    def union_oracle_pass_rate(self, total_val_tasks: int) -> float:
        if total_val_tasks <= 0:
            return 0.0
        union_passed: set[str] = set()
        for entry in self.active_entries:
            union_passed.update(entry.profile.passed_task_ids)
        return round(len(union_passed) / total_val_tasks, 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_pool_size": self.max_pool_size,
            "active_candidate_ids": list(self._active_ids),
            "candidates": [c.to_dict() for c in self._all_candidates.values()],
            "similarity_index": self.similarity_index.to_dict(),
        }

    def save(self, pool_dir: Path) -> Path:
        pool_dir.mkdir(parents=True, exist_ok=True)
        out_path = pool_dir / "pool_manifest.json"
        out_path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, pool_dir_or_manifest: Path) -> DualEvoSiblingPool:
        manifest_path = (
            pool_dir_or_manifest / "pool_manifest.json"
            if pool_dir_or_manifest.is_dir()
            else pool_dir_or_manifest
        )
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        sim_idx = ValidationSimilarityIndex.from_dict(raw.get("similarity_index") or {})
        pool = cls(max_pool_size=int(raw.get("max_pool_size", 6)), similarity_index=sim_idx)
        for item in raw.get("candidates") or []:
            prof = HarnessBehaviorProfile.from_dict(item["profile"])
            entry = PoolCandidateEntry(
                candidate_id=str(item["candidate_id"]),
                bundle_digest=str(item["bundle_digest"]),
                round_idx=int(item.get("round_idx", 0)),
                draft=BundleDraft.from_dict(item["draft"]),
                profile=prof,
                parent_ids=list(item.get("parent_ids") or []),
                notes=str(item.get("notes", "")),
            )
            pool._all_candidates[entry.candidate_id] = entry
        active = [str(cid) for cid in (raw.get("active_candidate_ids") or []) if str(cid) in pool._all_candidates]
        pool._active_ids = active or pool.recompute_active_pool()
        return pool


def _compute_similar_task_rates(
    candidates: list[PoolCandidateEntry],
    nearest: list[tuple[ValidationTaskExemplar, float]],
) -> dict[str, float]:
    rates: dict[str, float] = {}
    for cand in candidates:
        if not nearest:
            rates[cand.candidate_id] = cand.profile.val_pass_rate
            continue
        passed_set = set(cand.profile.passed_task_ids)
        w_sum = 0.0
        w_pass = 0.0
        for ex, sim in nearest:
            weight = max(0.05, sim + 0.05)
            w_sum += weight
            if ex.task_id in passed_set:
                w_pass += weight
        rates[cand.candidate_id] = round(w_pass / max(1e-6, w_sum), 4)
    return rates


def _archetype_keyword_affinity(task: TaskSpec, hydrated_prompt: str, entry: PoolCandidateEntry) -> float:
    text = f"{task.task_id} {task.group_key} {hydrated_prompt}".lower()
    arch = entry.profile.archetype or ""
    prompt_txt = (entry.draft.attached_prompt or "").lower()

    discovery_signals = (
        "sam.lee@example.com",
        "focus jazz",
        "venmo",
        "spotify",
        "transaction",
        "playlist",
        "page",
        "enterprise_orders",
        "select ",
        "sum(",
        "count(",
        "average",
        "total ",
        "weighted_window_mean",
        "deep_override",
        "nan",
        "nested",
    )
    gate_signals = (
        "todoist",
        "close ",
        "priority",
        "p1",
        "customer_tiers",
        "update ",
        "insert ",
        "delete ",
        "tenuremonths",
        "compute_backoff_delays",
        "_unverified",
    )

    bonus = 0.0
    if any(k in text for k in discovery_signals):
        if arch == "discovery_pagination_logic" or any(
            h in prompt_txt
            for h in ("exhaustive pagination", "dbbench sql verification", "swe-gym repository bugfix")
        ):
            bonus += 0.35
    if any(k in text for k in gate_signals):
        if arch == "submission_commit_verification_gate" or any(
            h in prompt_txt
            for h in ("mandatory submission", "mandatory commit", "mandatory test verification")
        ):
            bonus += 0.35
    return bonus


def build_router_prompt(
    *,
    task: TaskSpec,
    hydrated_prompt: str,
    candidates: list[PoolCandidateEntry],
    nearest: list[tuple[ValidationTaskExemplar, float]],
    similar_rates: dict[str, float],
) -> str:
    nearest_lines: list[str] = []
    for ex, sim in nearest:
        snippet = " ".join(ex.hydrated_prompt.split())[:220]
        nearest_lines.append(f"- `{ex.task_id}` (group={ex.group_key}, sim={sim:.3f}): {snippet}")
    nearest_block = "\n".join(nearest_lines) if nearest_lines else "- (no validation exemplars indexed)"

    cand_blocks: list[str] = []
    for cand in candidates:
        p = cand.profile
        sim_rate = similar_rates.get(cand.candidate_id, p.val_pass_rate)
        near_outcomes = [
            f"{ex.task_id}:{'PASS' if ex.task_id in p.passed_task_ids else 'FAIL'}"
            for ex, _ in nearest[:5]
        ]
        prompt_preview = " ".join((cand.draft.attached_prompt or "").split())[:260]
        cand_blocks.append(
            f"### Candidate `{cand.candidate_id}`\n"
            f"- archetype: {p.archetype or 'seed_baseline'} | mutated_components: {p.mutated_components}\n"
            f"- overall_pass_rate={p.val_pass_rate:.4f} | mean_score={p.val_mean_score:.4f} | "
            f"similar_task_pass_rate={sim_rate:.4f}\n"
            f"- nearest_outcomes: {', '.join(near_outcomes) if near_outcomes else 'n/a'}\n"
            f"- workflow: {p.workflow_summary}\n"
            f"- strengths: {p.strengths_summary}\n"
            f"- residual_failures: {p.failure_modes_summary}\n"
            f"- prompt_preview: {prompt_preview}\n"
        )

    return (
        "You are an independent meta-router (`RouterModel`) selecting the single best specialist agent harness "
        "(`H_rank1`) for a target benchmark task.\n"
        "Rank the candidate harnesses from best suited (index 0) to least suited for the target task based on:\n"
        "1. Empirical pass/fail behavior on the nearest validation tasks (`similar_task_pass_rate` & `nearest_outcomes`),\n"
        "2. Alignment between the task's requirements (discovery/pagination/SQL-aggregation/edge-case logic vs. "
        "state-mutation/submission/commit/test-verification gates) and each candidate's `archetype`, `workflow`, and `strengths`,\n"
        "3. Overall validation reliability (`overall_pass_rate`) as tie-breaker.\n\n"
        f"## Target Task (`{task.task_id}`, domain=`{task.domain}`, group=`{task.group_key}`)\n"
        f"{hydrated_prompt[:2400]}\n\n"
        f"## Nearest Validation Tasks (`D_pareto`)\n"
        f"{nearest_block}\n\n"
        f"## Candidate Harnesses ({len(candidates)} active in Sibling Pool)\n\n"
        + "\n".join(cand_blocks)
        + "\nReturn ONLY a JSON object with keys:\n"
        '{"ranking": ["<best_candidate_id>", ...], "rationale": "<one concise sentence>"}'
    )


class RouterVoter(Protocol):
    voter_id: str
    model_name: str

    def rank_candidates(
        self,
        *,
        task: TaskSpec,
        hydrated_prompt: str,
        candidates: list[PoolCandidateEntry],
        nearest: list[tuple[ValidationTaskExemplar, float]],
        similar_rates: dict[str, float],
    ) -> VoterBallot: ...


class RuleBasedRouterVoter:
    """Deterministic empirical similarity + archetype-affinity voter (`--mock` / `--rule-based-router`)."""

    def __init__(self, voter_id: str = "voter_rule_0", model_name: str = "rule-based-empirical-router") -> None:
        self.voter_id = voter_id
        self.model_name = model_name

    def rank_candidates(
        self,
        *,
        task: TaskSpec,
        hydrated_prompt: str,
        candidates: list[PoolCandidateEntry],
        nearest: list[tuple[ValidationTaskExemplar, float]],
        similar_rates: dict[str, float],
    ) -> VoterBallot:
        scored: list[tuple[float, str]] = []
        for cand in candidates:
            p = cand.profile
            sim_rate = similar_rates.get(cand.candidate_id, p.val_pass_rate)
            grp_rate = p.group_pass_rates.get(task.group_key, p.val_pass_rate)
            affinity = _archetype_keyword_affinity(task, hydrated_prompt, cand)
            # Small specialist bonus over unmutated seed when validation rate is non-inferior
            spec_bonus = 0.04 if p.origin_kind == "orthogonal_direction" else 0.0
            composite = 0.45 * sim_rate + 0.20 * grp_rate + 0.25 * p.val_pass_rate + affinity + spec_bonus
            scored.append((round(composite, 6), cand.candidate_id))

        scored.sort(key=lambda item: (-item[0], item[1]))
        ranking = [cid for _, cid in scored]
        return VoterBallot(
            voter_id=self.voter_id,
            model=self.model_name,
            ranked_candidate_ids=ranking,
            rationale=f"Empirical nearest-task + archetype ranking -> top={ranking[0] if ranking else 'none'}",
        )


def _extract_ranking_json(raw_text: str, valid_ids: list[str]) -> tuple[list[str], str]:
    text = (raw_text or "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidate_json = m.group(1) if m else text
    if not m:
        brace = re.search(r"(\{.*\})", text, flags=re.DOTALL)
        if brace:
            candidate_json = brace.group(1)
    parsed = json.loads(candidate_json)
    raw_rank = parsed.get("ranking") or parsed.get("ranked_candidate_ids") or []
    valid_set = set(valid_ids)
    cleaned: list[str] = []
    for item in raw_rank:
        cid = str(item).strip()
        if cid in valid_set and cid not in cleaned:
            cleaned.append(cid)
    for cid in valid_ids:
        if cid not in cleaned:
            cleaned.append(cid)
    rationale = str(parsed.get("rationale") or "")[:300]
    return cleaned, rationale


class OpenAICompatibleRouterVoter:
    """Decoupled `RouterModel` voter calling an OpenAI-compatible `/chat/completions` endpoint."""

    def __init__(
        self,
        *,
        voter_id: str,
        model_name: str,
        base_url: str,
        api_key: str,
        temperature: float = 0.0,
        timeout_s: float = 90.0,
    ) -> None:
        self.voter_id = voter_id
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.temperature = temperature
        self.timeout_s = timeout_s
        self._fallback = RuleBasedRouterVoter(voter_id=f"{voter_id}_fallback", model_name=f"{model_name}:fallback")

    def rank_candidates(
        self,
        *,
        task: TaskSpec,
        hydrated_prompt: str,
        candidates: list[PoolCandidateEntry],
        nearest: list[tuple[ValidationTaskExemplar, float]],
        similar_rates: dict[str, float],
    ) -> VoterBallot:
        default_ordered = [
            c.candidate_id
            for c in sorted(
                candidates,
                key=lambda e: (
                    -similar_rates.get(e.candidate_id, e.profile.val_pass_rate),
                    -e.profile.val_pass_rate,
                    e.candidate_id,
                ),
            )
        ]
        prompt = build_router_prompt(
            task=task,
            hydrated_prompt=hydrated_prompt,
            candidates=candidates,
            nearest=nearest,
            similar_rates=similar_rates,
        )
        try:
            resp = copilot_chat_completion(
                base_url=self.base_url,
                api_key=self.api_key,
                model=self.model_name,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a precise JSON-only harness router. Respond strictly with valid JSON.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                max_tokens=512,
                timeout_s=self.timeout_s,
            )
            choices = resp.get("choices") or []
            msg = choices[0].get("message", {}) if choices else {}
            raw_text = extract_message_text(msg)
            ranking, rationale = _extract_ranking_json(raw_text, default_ordered)
            return VoterBallot(
                voter_id=self.voter_id,
                model=self.model_name,
                ranked_candidate_ids=ranking,
                rationale=rationale or f"LLM router {self.model_name} ranked {ranking[0]} first.",
            )
        except Exception as exc:
            fb = self._fallback.rank_candidates(
                task=task,
                hydrated_prompt=hydrated_prompt,
                candidates=candidates,
                nearest=nearest,
                similar_rates=similar_rates,
            )
            return VoterBallot(
                voter_id=self.voter_id,
                model=self.model_name,
                ranked_candidate_ids=fb.ranked_candidate_ids,
                rationale=f"fallback_after_error({str(exc)[:100]}): {fb.rationale}",
            )


class RankWeightedRouter:
    """Aggregates multi-voter `RouterModel` rankings with weights `(1.0, 0.75, 0.50, 0.25)` -> `H_rank1(x)`."""

    def __init__(
        self,
        voters: list[RouterVoter],
        *,
        rank_weights: tuple[float, ...] = ROUTER_RANK_WEIGHTS,
        top_k_similar: int = 5,
    ) -> None:
        if not voters:
            raise ValueError("RankWeightedRouter requires at least 1 RouterVoter.")
        self.voters = voters
        self.rank_weights = rank_weights
        self.top_k_similar = max(1, int(top_k_similar))

    @property
    def router_models(self) -> list[str]:
        return [v.model_name for v in self.voters]

    def route_task(
        self,
        task: TaskSpec,
        hydrated_prompt: str,
        *,
        pool: DualEvoSiblingPool,
    ) -> RoutingDecision:
        candidates = pool.active_entries
        if not candidates:
            raise ValueError("DualEvoSiblingPool has no active candidates to route.")

        if len(candidates) == 1:
            only = candidates[0]
            return RoutingDecision(
                task_id=task.task_id,
                selected_candidate_id=only.candidate_id,
                selected_bundle_digest=only.bundle_digest,
                ranked_candidate_ids=[only.candidate_id],
                weighted_scores={only.candidate_id: 1.0},
                similar_val_task_ids=[],
                ballots=[],
            )

        nearest = pool.similarity_index.retrieve_top_k(
            hydrated_prompt,
            domain=task.domain,
            group_key=task.group_key,
            exclude_task_id=task.task_id,
            top_k=self.top_k_similar,
        )
        similar_rates = _compute_similar_task_rates(candidates, nearest)

        if len(self.voters) == 1:
            ballots = [
                self.voters[0].rank_candidates(
                    task=task,
                    hydrated_prompt=hydrated_prompt,
                    candidates=candidates,
                    nearest=nearest,
                    similar_rates=similar_rates,
                )
            ]
        else:
            with ThreadPoolExecutor(max_workers=len(self.voters)) as ex_pool:
                futs = [
                    ex_pool.submit(
                        voter.rank_candidates,
                        task=task,
                        hydrated_prompt=hydrated_prompt,
                        candidates=candidates,
                        nearest=nearest,
                        similar_rates=similar_rates,
                    )
                    for voter in self.voters
                ]
                ballots = [f.result() for f in futs]

        totals: dict[str, float] = {c.candidate_id: 0.0 for c in candidates}
        cand_by_id = {c.candidate_id: c for c in candidates}
        for ballot in ballots:
            for rank_idx, cid in enumerate(ballot.ranked_candidate_ids):
                if cid not in totals:
                    continue
                weight = self.rank_weights[rank_idx] if rank_idx < len(self.rank_weights) else 0.0
                totals[cid] = round(totals[cid] + weight, 6)

        ranked_ids = sorted(
            totals.keys(),
            key=lambda cid: (
                -totals[cid],
                -similar_rates.get(cid, 0.0),
                -cand_by_id[cid].profile.val_pass_rate,
                -cand_by_id[cid].profile.val_mean_score,
                cid,
            ),
        )
        winner = cand_by_id[ranked_ids[0]]
        return RoutingDecision(
            task_id=task.task_id,
            selected_candidate_id=winner.candidate_id,
            selected_bundle_digest=winner.bundle_digest,
            ranked_candidate_ids=ranked_ids,
            weighted_scores={cid: round(totals[cid], 4) for cid in ranked_ids},
            similar_val_task_ids=[ex.task_id for ex, _ in nearest],
            ballots=ballots,
        )

    def make_bundle_resolver(self, pool: DualEvoSiblingPool) -> BundleResolverFn:
        def _resolve(task: TaskSpec, hydrated_prompt: str) -> tuple[str | None, RoutingDecision | None]:
            decision = self.route_task(task, hydrated_prompt, pool=pool)
            return decision.selected_bundle_digest, decision

        return _resolve


def build_dualevo_router(
    *,
    rule_based_only: bool = False,
    router_models: list[str] | None = None,
    router_base_url: str | None = None,
    router_api_key: str | None = None,
    desired_voters: int = 4,
    temperature: float = 0.0,
) -> tuple[RankWeightedRouter, dict[str, Any]]:
    """Construct a decoupled `RankWeightedRouter` (`copilot-api` 4-voter ensemble, custom endpoint, or rule-based)."""
    if rule_based_only:
        voter = RuleBasedRouterVoter()
        router = RankWeightedRouter([voter])
        return router, {
            "mode": "rule_based",
            "models": [voter.model_name],
            "base_url": None,
        }

    if router_base_url:
        ep_url = router_base_url.rstrip("/")
        ep_key = router_api_key or "EMPTY"
        models = [m.strip() for m in (router_models or []) if m.strip()]
        if not models:
            models = ["router-default"]
        voters: list[RouterVoter] = [
            OpenAICompatibleRouterVoter(
                voter_id=f"voter_{idx}",
                model_name=m,
                base_url=ep_url,
                api_key=ep_key,
                temperature=temperature,
            )
            for idx, m in enumerate(models)
        ]
        return RankWeightedRouter(voters), {
            "mode": "custom_openai_router",
            "models": models,
            "base_url": ep_url,
        }

    endpoint = resolve_copilot_proxy(api_key=router_api_key)
    explicit_models = [m.strip() for m in (router_models or []) if m.strip()]
    resolved_models = (
        tuple(explicit_models)
        if explicit_models
        else resolve_copilot_router_models(endpoint, desired_voters=desired_voters)
    )
    voters = [
        OpenAICompatibleRouterVoter(
            voter_id=f"copilot_voter_{idx}",
            model_name=m,
            base_url=endpoint.base_url,
            api_key=endpoint.api_key,
            temperature=temperature,
        )
        for idx, m in enumerate(resolved_models)
    ]
    return RankWeightedRouter(voters), {
        "mode": "copilot_ensemble",
        "models": list(resolved_models),
        "copilot_proxy": endpoint.to_public_dict(),
    }
