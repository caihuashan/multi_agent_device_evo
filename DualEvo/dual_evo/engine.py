"""DualEvo full-stream C0/C1 evolution (with `merge` & `routed_pool` consolidation modes) & C2/C3 distillation."""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from dual_evo import contrast
from dual_evo.benchmarks.concurrent_eval import TaskEvaluator, TrialTrajectories
from dual_evo.distiller import KnowledgeAndSkillDistiller
from dual_evo.lily_client import LilyClient
from dual_evo.longitudinal import LongitudinalTracker
from dual_evo.merge import merge_orthogonal_entries
from dual_evo.op_tagger import build_task_round_record
from dual_evo.pareto import MonotonicHoldoutGate, compute_eval_transitions
from dual_evo.prescreener import CounterfactualPrescreener
from dual_evo.proposer import ClusterProposerBackend, RuleBasedClusterProposer
from dual_evo.router_pool import (
    DualEvoSiblingPool,
    HarnessBehaviorProfiler,
    RankWeightedRouter,
    build_dualevo_router,
)
from dual_evo.lily_stream_memory import LilyStreamMemory
from dual_evo.stream_memory import StreamMemory
from dual_evo.stream_prefetch import prefetch_stream
from dual_evo.trajectory_store import (
    TrajectoryArchiveStore,
    serialize_eval_result,
    serialize_parsed_record,
    serialize_task_spec,
)
from dual_evo.types import (
    BundleDraft,
    BundleEvalSummary,
    CandidateProposal,
    ConsolidationMode,
    DualEvoArchiveEntry,
    LayerMode,
    TaskSpec,
)


def _extract_digest(import_res: dict[str, Any]) -> str:
    if isinstance(import_res.get("digest"), str):
        return import_res["digest"]
    if isinstance(import_res.get("bundle"), dict) and isinstance(import_res["bundle"].get("digest"), str):
        return import_res["bundle"]["digest"]
    raise ValueError(f"Could not extract bundle digest from Lily import response: {import_res}")


def _unpack_eval_output(
    raw_out: BundleEvalSummary | tuple[BundleEvalSummary, dict[str, dict[str, Any]]],
) -> tuple[BundleEvalSummary, dict[str, dict[str, Any]]]:
    if isinstance(raw_out, tuple):
        return raw_out[0], raw_out[1]
    return raw_out, {}


def _is_contrast_pair_evidence(evidence: dict[str, Any]) -> bool:
    return (
        isinstance(evidence, dict)
        and isinstance(evidence.get("failed"), dict)
        and isinstance(evidence.get("passed"), dict)
        and isinstance(evidence.get("rule"), str)
    )


@dataclass
class DualEvoConfig:
    domain: str
    layer_mode: LayerMode = "C0+C1"
    consolidation_mode: ConsolidationMode = "merge"
    rounds: int = 2
    proposals_per_round: int = 4
    max_pareto_evals_per_round: int = 4
    max_pool_size: int = 6
    runs_per_task: int = 1
    stream_concurrency: int = 4
    pareto_concurrency: int = 4
    seed: int = 42
    evaluate_val_test_at_end: bool = True
    persist_trajectories: bool = True
    enable_inline_distillation: bool = False
    use_contrast_c0_appworld: bool = False
    external_search: bool = False
    enable_lily_memory: bool = False
    memory_bank_id: str | None = None
    memory_selector: str = "composite"
    memory_transforms: tuple[str, ...] = ("trajectory", "episode", "wiki", "insight")
    memory_episode_dimensions: tuple[str, ...] | None = None
    memory_layers: tuple[str, ...] = ("episode", "wiki", "insight", "external")
    dream_after_ingest: bool = True
    search_mode: str = "hybrid"
    domain_scope: str = "same_domain"
    external_search_mode: str | None = None
    assimilate_external: bool = False
    search_top_k: int = 4
    include_hypotheses: bool = True
    expose_memory_readonly_dir: bool = False
    memory_guided_proposer: bool = True
    memory_service_model: str | None = None
    internal_memory_mode: str | None = None
    cross_domain_indexes: tuple[Path, ...] | list[Path] | None = None
    proposer_web_search: str | None = None
    proposer_web_search_provider: str | None = None
    proposer_web_search_url: str | None = None
    proposer_web_search_model: str | None = None
    proposer_web_search_api_key: str | None = None


@dataclass
class DualEvoRunReport:
    domain: str
    layer_mode: LayerMode
    consolidation_mode: ConsolidationMode
    rounds: int
    seed_entry: DualEvoArchiveEntry
    final_mounted_entry: DualEvoArchiveEntry
    best_pareto_entry: DualEvoArchiveEntry
    round_logs: list[dict[str, Any]]
    archive_summary: dict[str, Any]
    trajectory_archive: dict[str, Any]
    distilled_artifacts: dict[str, str]
    pool_summary: dict[str, Any] | None = None
    router_info: dict[str, Any] | None = None
    memory_summary: dict[str, Any] | None = None
    epistemic_config: dict[str, Any] | None = None
    seed_val_summary: BundleEvalSummary | None = None
    final_val_summary: BundleEvalSummary | None = None
    seed_test_summary: BundleEvalSummary | None = None
    final_test_summary: BundleEvalSummary | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": "DualEvo",
            "domain": self.domain,
            "layer_mode": self.layer_mode,
            "consolidation_mode": self.consolidation_mode,
            "rounds": self.rounds,
            "epistemic_config": self.epistemic_config,
            "seed_candidate_id": self.seed_entry.candidate_id,
            "seed_bundle_digest": self.seed_entry.bundle_digest,
            "final_mounted_candidate_id": self.final_mounted_entry.candidate_id,
            "final_mounted_bundle_digest": self.final_mounted_entry.bundle_digest,
            "best_pareto_candidate_id": self.best_pareto_entry.candidate_id,
            "seed_pareto": self.seed_entry.pareto_summary.to_dict(),
            "final_pareto": self.final_mounted_entry.pareto_summary.to_dict(),
            "final_vs_seed_pareto_transitions": compute_eval_transitions(
                self.final_mounted_entry.pareto_summary,
                self.seed_entry.pareto_summary,
            ),
            "seed_val": self.seed_val_summary.to_dict() if self.seed_val_summary else None,
            "final_val": self.final_val_summary.to_dict() if self.final_val_summary else None,
            "seed_test": self.seed_test_summary.to_dict() if self.seed_test_summary else None,
            "final_test": self.final_test_summary.to_dict() if self.final_test_summary else None,
            "pool_summary": self.pool_summary,
            "router_info": self.router_info,
            "memory_summary": self.memory_summary,
            "round_logs": self.round_logs,
            "archive_summary": self.archive_summary,
            "trajectory_archive": self.trajectory_store_dict() if hasattr(self, "trajectory_store_dict") else self.trajectory_archive,
            "distilled_artifacts": self.distilled_artifacts,
        }


class DualEvoEngine:
    """Executes the DualEvo optimization loop over $(D_{\\text{pareto}}, D_{\\text{stream}})$.

    Supports two runtime-selectable consolidation modes:
      - `merge`: Synthesizes a modular orthogonal merge across compatible directional specialists,
        gated on $D_{\\text{pareto}}$ by `MonotonicHoldoutGate` with automatic specialist fallback.
      - `routed_pool`: Retains complementary orthogonal specialists in `DualEvoSiblingPool` and
        routes per-task $H_{\\text{rank1}}(x)$ via an independent `RouterModel` (`RankWeightedRouter`).
    """

    def __init__(
        self,
        *,
        client: LilyClient,
        evaluator: TaskEvaluator,
        output_dir: Path,
        proposer: ClusterProposerBackend | None = None,
        router: RankWeightedRouter | None = None,
        router_info: dict[str, Any] | None = None,
    ) -> None:
        self.client = client
        self.evaluator = evaluator
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.bundles_dir = self.output_dir / "bundles"
        self.bundles_dir.mkdir(parents=True, exist_ok=True)

        self.proposer: ClusterProposerBackend = proposer or RuleBasedClusterProposer()
        self.router: RankWeightedRouter | None = router
        self.router_info: dict[str, Any] | None = router_info
        self.prescreener = CounterfactualPrescreener(client)
        self.gate = MonotonicHoldoutGate()
        self.tracker = LongitudinalTracker()
        self.profiler = HarnessBehaviorProfiler()
        self.pool: DualEvoSiblingPool | None = None
        self.trajectory_store = TrajectoryArchiveStore(self.output_dir / "trajectories")
        self.distiller = KnowledgeAndSkillDistiller()

    def _materialize_and_import(self, draft: BundleDraft, *, label: str, description: str) -> str:
        target = self.bundles_dir / label
        draft.materialize(target, name=label, description=description)
        res = self.client.import_bundle(target, label=label, note=description)
        return _extract_digest(res)

    def _resolve_trajectories(
        self,
        summary: BundleEvalSummary,
        collected_by_task: dict[str, dict[str, Any]],
    ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        by_task = TrialTrajectories()
        by_task.update(collected_by_task)
        if isinstance(collected_by_task, TrialTrajectories):
            by_task.trials.update(collected_by_task.trials)
        by_run: dict[str, dict[str, Any]] = {}
        counts = Counter(r.task_id for r in summary.results)
        for r in summary.results:
            if not r.run_id:
                continue
            # A task-keyed sample is ambiguous when the evaluator performed several trials.
            traj = by_task.trials.get((r.task_id, r.trial_index))
            if traj is None and counts[r.task_id] == 1:
                traj = by_task.get(r.task_id)
            if traj is None:
                try:
                    traj = self.client.get_trajectory(r.run_id, include_raw=True)
                    by_task.setdefault(r.task_id, traj)
                except Exception:
                    continue
            by_run[r.run_id] = traj
        return by_task, by_run

    def _ensure_router(self) -> RankWeightedRouter:
        if self.router is None:
            is_rule_only = isinstance(self.proposer, RuleBasedClusterProposer)
            self.router, self.router_info = build_dualevo_router(rule_based_only=is_rule_only)
        return self.router

    @staticmethod
    def _resolve_episode_dimensions(config: DualEvoConfig) -> list[str]:
        if config.memory_episode_dimensions:
            return [str(d).strip() for d in config.memory_episode_dimensions if str(d).strip()]
        if config.consolidation_mode == "stream_memory":
            return ["task", "harness", "round"]
        return ["task"]

    @staticmethod
    def _build_memory_selector_spec(config: DualEvoConfig) -> dict[str, Any]:
        eff_selector = (
            "all"
            if config.consolidation_mode == "stream_memory" and config.memory_selector == "composite"
            else config.memory_selector
        )
        if eff_selector == "composite":
            return {
                "kind": "composite",
                "selectors": [
                    {"kind": "cross_harness_contrast", "domain": config.domain, "split": "train"},
                    {
                        "kind": "cross_round_contrast",
                        "domain": config.domain,
                        "split": "train",
                        "includePassToFail": True,
                    },
                    {"kind": "seed_contrast", "domain": config.domain, "split": "train"},
                    {"kind": "passed_only", "domain": config.domain, "split": "train"},
                    {"kind": "failed_only", "domain": config.domain, "split": "train"},
                ],
            }
        if eff_selector == "all":
            return {
                "kind": "all",
                "domain": config.domain,
                "split": "train",
                "includePassToFail": True,
            }
        return {"kind": eff_selector, "domain": config.domain, "split": "train"}

    @staticmethod
    def _append_train_run_ids(
        cumulative_run_ids: list[str],
        summary: BundleEvalSummary,
        *,
        expected_count: int,
        context: str,
    ) -> list[str]:
        run_ids = [r.run_id for r in summary.results if r.run_id]
        if expected_count > 0 and (len(run_ids) != expected_count or not run_ids):
            raise RuntimeError(f"{context} did not return a run ID for each training task")
        added: list[str] = []
        for rid in run_ids:
            if rid not in cumulative_run_ids:
                cumulative_run_ids.append(rid)
                added.append(rid)
        return added

    def _ingest_and_snapshot_memory(
        self,
        *,
        bank_id: str,
        config: DualEvoConfig,
        cumulative_run_ids: list[str],
        round_idx: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if config.layer_mode == "C1-4" and not config.enable_lily_memory:
            memory_ingest = self.client.ingest_appworld_memory(bank_id, cumulative_run_ids)
        else:
            memory_ingest = self.client.ingest_memory(
                bank_id,
                selector=self._build_memory_selector_spec(config),
                transforms=list(config.memory_transforms),
                episode_dimensions=self._resolve_episode_dimensions(config),
                run_ids=cumulative_run_ids,
                domain=config.domain,
                split="train",
                eval_annotation="dualevo_eval",
                service_model=config.memory_service_model,
                dream_after_ingest=bool(config.dream_after_ingest),
            )
        if (
            memory_ingest["sourceRunsScanned"] != len(cumulative_run_ids)
            or memory_ingest["unevaluatedRuns"]
        ):
            raise RuntimeError(f"Incomplete {config.domain} memory evidence: {memory_ingest}")
        entries = self.client.get_memory_entries(bank_id)
        (self.output_dir / "memory_entries.json").write_text(
            json.dumps(entries, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (self.output_dir / f"memory_round_{round_idx:02d}.json").write_text(
            json.dumps(entries, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return memory_ingest, self._summarize_memory_entries(
            bank_id,
            entries,
            domain=config.domain,
            domain_scope=config.domain_scope,
        )

    @staticmethod
    def _bind_search_tasks(
        tasks: list[TaskSpec],
        *,
        bank_id: str | None,
        config: DualEvoConfig,
    ) -> list[TaskSpec]:
        if not bank_id:
            return [replace(task, search_policy={"enabled": False}) for task in tasks]
        ext_mode = (
            config.external_search_mode
            if config.external_search_mode is not None
            else ("keyword" if config.external_search else "none")
        )
        legacy_c14_only = config.layer_mode == "C1-4" and not config.enable_lily_memory
        layers = ["episode"] if legacy_c14_only else list(config.memory_layers)
        internal_mode = "bm25" if legacy_c14_only else config.search_mode
        top_k = 3 if legacy_c14_only else max(1, int(config.search_top_k))
        triggers = ["on_run_start"] if legacy_c14_only else ["on_run_start", "on_tool_error"]
        return [
            replace(
                task,
                search_policy={
                    "bankId": bank_id,
                    "enabled": True,
                    "domain": config.domain,
                    "domainScope": config.domain_scope,
                    "layers": layers,
                    "includeHypotheses": bool(config.include_hypotheses),
                    "internalMode": internal_mode,
                    "externalMode": ext_mode,
                    "assimilateExternal": bool(config.assimilate_external),
                    "externalLimit": 3,
                    "triggers": triggers,
                    "excludeTaskIds": [task.task_id],
                    "exposeReadOnlyDir": bool(config.expose_memory_readonly_dir),
                    "topK": top_k,
                    **(
                        {"serviceModel": config.memory_service_model}
                        if config.memory_service_model
                        else {}
                    ),
                },
            )
            for task in tasks
        ]

    @staticmethod
    def _appworld_search_tasks(tasks: list[TaskSpec], bank_id: str | None, external: bool = False) -> list[TaskSpec]:
        cfg = DualEvoConfig(domain="appworld", layer_mode="C1-4", external_search=external)
        return DualEvoEngine._bind_search_tasks(tasks, bank_id=bank_id, config=cfg)

    @staticmethod
    def _summarize_memory_entries(
        bank_id: str,
        entries: list[dict[str, Any]],
        *,
        domain: str | None = None,
        domain_scope: str = "same_domain",
    ) -> dict[str, Any]:
        def _entry_matches_scope(entry: dict[str, Any]) -> bool:
            if not domain or domain_scope == "all":
                return True
            entry_domain = str(entry.get("domain") or "")
            if not entry_domain:
                return True
            layer = str(entry.get("layer") or "")
            source_domains = [
                str(d) for d in (entry.get("sourceDomains") or [entry_domain]) if d
            ]
            if domain_scope == "same_domain":
                return entry_domain in {domain, "general"}
            if domain_scope == "same_domain_plus_insights":
                return entry_domain in {domain, "general"} or layer == "insight"
            if domain_scope == "cross_domain_only":
                return any(d != domain for d in source_domains)
            return True

        active = [e for e in entries if e.get("status") == "active"]
        scoped_active = [e for e in active if _entry_matches_scope(e)]
        superseded = [e for e in entries if e.get("status") == "superseded"]
        conflict = [e for e in entries if e.get("status") == "conflict"]
        verified = [e for e in scoped_active if e.get("verification") == "verified"]
        hypotheses = [e for e in scoped_active if e.get("verification") == "hypothesis"]
        external_entries = [e for e in scoped_active if e.get("verification") == "external_assimilated"]
        by_layer: dict[str, int] = {}
        episode_by_dimension: dict[str, int] = {}
        for e in active:
            lyr = str(e.get("layer") or "unknown")
            by_layer[lyr] = by_layer.get(lyr, 0) + 1
            if lyr == "episode":
                raw_dim = str(e.get("episodeDimension") or "")
                if raw_dim in {"task", "harness", "round"}:
                    dim = raw_dim
                else:
                    slug = str(e.get("slug") or "")
                    dim = "harness" if slug.startswith("harness-") else ("round" if slug.startswith("round-") else "task")
                episode_by_dimension[dim] = episode_by_dimension.get(dim, 0) + 1

        promotion_candidates: list[dict[str, Any]] = []
        for e in verified:
            layer = str(e.get("layer") or "")
            if layer == "trajectory":
                continue
            tids = [str(t) for t in (e.get("taskIds") or []) if t]
            sel = str(e.get("selectorKind") or "")
            entry_domain = str(e.get("domain") or "")
            source_domains = [
                str(d) for d in (e.get("sourceDomains") or ([entry_domain] if entry_domain else [])) if d
            ]
            if layer in {"wiki", "insight"} or len(tids) >= 2 or sel in {
                "cross_round_contrast",
                "seed_contrast",
                "cross_harness_contrast",
                "passed_only",
            }:
                promotion_candidates.append(
                    {
                        "id": e.get("id"),
                        "slug": e.get("slug"),
                        "layer": layer,
                        "scope": "cross_domain" if layer == "insight" else "in_domain",
                        "source_domains": source_domains,
                        "title": e.get("title"),
                        "summary": str(e.get("summary") or "")[:240],
                        "rules": list(e.get("verifiedRulesOrWorkflow") or [])[:4],
                        "when_to_apply": e.get("whenToApply"),
                        "when_not_to_apply": e.get("whenNotToApply"),
                        "task_count": len(tids),
                    }
                )

        promotion_candidates.sort(
            key=lambda item: (
                1 if item["layer"] in {"wiki", "insight"} else 0,
                len(item.get("source_domains") or []),
                int(item.get("task_count") or 0),
            ),
            reverse=True,
        )

        dynamic_offload_topics = [
            f"[{e.get('layer')}] {e.get('title')}"
            for e in scoped_active
            if e.get("layer") in {"episode", "wiki", "insight", "external"} and e.get("title")
        ][:12]

        unresolved_hypotheses = [
            {
                "id": e.get("id"),
                "layer": e.get("layer"),
                "title": e.get("title"),
                "summary": str(e.get("summary") or "")[:240],
                "attempt_outcome": str(e.get("attemptOutcome") or "")[:200],
                "rules": list(e.get("verifiedRulesOrWorkflow") or [])[:3],
                "task_ids": [str(t) for t in (e.get("taskIds") or [])[:8]],
            }
            for e in hypotheses
            if e.get("layer") != "trajectory"
        ]

        return {
            "enabled": True,
            "bank_id": bank_id,
            "total_entries": len(entries),
            "active_count": len(active),
            "verified_count": len(verified),
            "hypothesis_count": len(hypotheses),
            "external_count": len(external_entries),
            "superseded_count": len(superseded),
            "conflict_count": len(conflict),
            "active_by_layer": by_layer,
            "episode_by_dimension": episode_by_dimension,
            "promotion_candidates": promotion_candidates,
            "dynamic_offload_topics": dynamic_offload_topics,
            "unresolved_hypotheses": unresolved_hypotheses,
        }

    def run(
        self,
        *,
        config: DualEvoConfig,
        seed_draft: BundleDraft | Path,
        d_pareto: list[TaskSpec],
        d_stream: list[TaskSpec],
        val_tasks: list[TaskSpec] | None = None,
        test_tasks: list[TaskSpec] | None = None,
    ) -> DualEvoRunReport:
        self.pool = DualEvoSiblingPool(max_pool_size=config.max_pool_size)
        use_pool_mode = config.consolidation_mode == "routed_pool"
        single = config.consolidation_mode == "stream_memory"
        self.trajectory_store.memory_bank_path = (
            self.output_dir / "stream_memory" / "trajectories.sqlite" if single else None
        )
        dsh = getattr(self.proposer, "dsh", None)
        if dsh is not None:
            dsh.training_tasks = {task.task_id for task in d_stream}
        # Older Lily servers provided call views without advertising capabilities.
        call_view_available = self.client.status().get("capabilities", {}).get("callView", True)
        contrast_mode = (
            not single and config.use_contrast_c0_appworld
            and config.domain == "appworld"
            and config.layer_mode == "C0"
            and hasattr(self.proposer, "propose_from_stream")
        )

        bank_id: str | None = None
        paired_arm = config.layer_mode in {"C1-2", "C1-4"}
        memory_enabled = bool(config.enable_lily_memory or config.layer_mode == "C1-4")
        eff_ext_mode = (
            config.external_search_mode
            if config.external_search_mode is not None
            else ("keyword" if config.external_search else "none")
        )
        seed_pareto_tasks = d_pareto
        seed_val_tasks, seed_test_tasks = val_tasks, test_tasks
        if paired_arm:
            if config.domain != "appworld":
                raise ValueError("C1-2 and C1-4 are AppWorld experiment settings")
        if paired_arm or memory_enabled:
            if any(task.split != "train" for task in d_pareto):
                raise ValueError(f"{config.domain} evolution memory requires training-only pareto tasks")
            if any(task.split != "train" for task in d_stream):
                raise ValueError(f"{config.domain} evolution memory requires a training-only stream")
            if memory_enabled:
                if eff_ext_mode != "none":
                    if not self.client.status().get("capabilities", {}).get("externalSearch"):
                        raise ValueError("External search mode requires a configured external search provider in Lily")
                bank_id = config.memory_bank_id or f"{config.domain}-{uuid4().hex}"
            seed_pareto_tasks = self._bind_search_tasks(d_pareto, bank_id=None, config=config)
            seed_val_tasks = self._bind_search_tasks(val_tasks or [], bank_id=None, config=config)
            seed_test_tasks = self._bind_search_tasks(test_tasks or [], bank_id=None, config=config)
            d_pareto = self._bind_search_tasks(d_pareto, bank_id=None if single else bank_id, config=config)
            d_stream = self._bind_search_tasks(d_stream, bank_id=bank_id, config=config)
            val_tasks = self._bind_search_tasks(val_tasks, bank_id=bank_id, config=config) if val_tasks is not None else None
            test_tasks = self._bind_search_tasks(test_tasks, bank_id=bank_id, config=config) if test_tasks is not None else None

        bank = None
        if single and config.layer_mode != "H_base" and config.rounds > 0:
            stream_ids = [t.task_id for t in d_stream]
            gate_ids = {t.task_id for t in d_pareto}
            if (not gate_ids or len(stream_ids) != len(set(stream_ids)) or gate_ids.intersection(stream_ids)
                    or any(t.split != "train" for t in [*d_stream, *d_pareto])):
                raise ValueError("stream_memory needs distinct training stream tasks and a separate nonempty training gate")
            if not hasattr(self.proposer, "base_url"):
                raise ValueError("stream_memory requires an LLM proposer")
            if memory_enabled and bank_id is not None:
                bank = LilyStreamMemory(self.client, bank_id=bank_id, output_dir=self.output_dir)
            else:
                bank = StreamMemory(
                    self.output_dir,
                    self.proposer,
                    internal_memory_mode=config.internal_memory_mode,
                    cross_domain_indexes=config.cross_domain_indexes,
                    web_search_mode=config.proposer_web_search,
                    web_search_provider=config.proposer_web_search_provider,
                    web_search_url=config.proposer_web_search_url,
                    web_search_model=config.proposer_web_search_model,
                    web_search_api_key=config.proposer_web_search_api_key,
                )

        seed_pareto_tasks = [
            replace(t, metadata={**dict(t.metadata or {}), "round": 0})
            for t in seed_pareto_tasks
        ]

        # 0. Import seed bundle Phi^(0) and evaluate on D_pareto
        label = f"seed_{config.domain}_h_base"
        description = f"DualEvo H_base seed bundle for {config.domain}"
        if isinstance(seed_draft, Path):
            source = seed_draft.resolve()
            if not (source / "manifest.json").is_file():
                raise ValueError(f"Seed bundle is missing manifest.json: {source}")
            target = self.bundles_dir / label
            if source != target:
                if source in target.parents or target.exists():
                    raise ValueError(f"Use a fresh output directory outside the seed bundle: {target}")
                with tempfile.TemporaryDirectory(dir=self.bundles_dir) as tmp:
                    staged = Path(tmp) / "bundle"
                    shutil.copytree(source, staged, symlinks=True)
                    staged.rename(target)
            seed_digest = _extract_digest(self.client.import_bundle(target, label=label, note=description))
            seed_draft = BundleDraft.from_bundle_dir(target)
        else:
            seed_digest = self._materialize_and_import(seed_draft, label=label, description=description)
        seed_pareto, seed_pareto_trajs_raw = _unpack_eval_output(
            self.evaluator.evaluate_bundle(
                seed_pareto_tasks,
                bundle_digest=seed_digest,
                label="phi_0_seed",
                layer_mode="H_base",
                concurrency=config.pareto_concurrency,
            )
        )
        seed_pareto_trajs, seed_pareto_trajs_by_run = self._resolve_trajectories(seed_pareto, seed_pareto_trajs_raw)
        if config.persist_trajectories or single:
            self.trajectory_store.record_sweep(
                phase="pareto",
                round_idx=0,
                candidate_id="phi_0_seed",
                bundle_digest=seed_digest,
                layer_mode="H_base",
                tasks=seed_pareto_tasks,
                summary=seed_pareto,
                trajectories_by_task=seed_pareto_trajs,
                trajectories_by_run=seed_pareto_trajs_by_run,
            )

        seed_entry = DualEvoArchiveEntry(
            candidate_id="phi_0_seed",
            round_idx=0,
            bundle_digest=seed_digest,
            label="phi_0_seed",
            layer_mode="H_base",
            origin_kind="seed",
            parent_ids=[],
            parent_digests=[],
            target_clusters=[],
            mutated_components=[],
            step_mutated_components=[],
            rationale="Initial un-evolved H_base seed bundle Phi^(0).",
            draft=seed_draft.clone(),
            pareto_summary=seed_pareto,
            instance_scores=seed_pareto.instance_score_map(),
            promoted_as_round_base=True,
        )
        self.gate.add(seed_entry)
        self.pool.similarity_index.ingest_from_eval(d_pareto, seed_pareto)
        seed_profile = self.profiler.build_profile(
            entry=seed_entry,
            tasks=d_pareto,
            pareto_summary=seed_pareto,
            trajectories_by_task=seed_pareto_trajs,
        )
        self.pool.register_candidate(archive_entry=seed_entry, profile=seed_profile, recompute_active=True)

        mounted_base = seed_entry
        round_logs: list[dict[str, Any]] = []
        cumulative_train_run_ids: list[str] = []
        latest_memory_summary: dict[str, Any] | None = None
        if bank_id and seed_pareto_tasks and not single:
            self._append_train_run_ids(
                cumulative_train_run_ids,
                seed_pareto,
                expected_count=len(seed_pareto_tasks),
                context=f"{config.domain} H0 seed pareto",
            )
            _, latest_memory_summary = self._ingest_and_snapshot_memory(
                bank_id=bank_id,
                config=config,
                cumulative_run_ids=cumulative_train_run_ids,
                round_idx=0,
            )

        # H_base fast-return (baseline evaluation only)
        if config.layer_mode == "H_base" or config.rounds <= 0:
            distilled_paths = (
                self.distiller.export_offline_artifacts(self.output_dir / "offline_kb")
                if config.enable_inline_distillation
                else {}
            )
            seed_val: BundleEvalSummary | None = None
            final_val_fast: BundleEvalSummary | None = None
            if config.evaluate_val_test_at_end and val_tasks:
                seed_val, sv_raw = _unpack_eval_output(
                    self.evaluator.evaluate_bundle(
                        seed_val_tasks or [],
                        bundle_digest=seed_digest,
                        label="phi_0_val",
                        layer_mode="H_base",
                        concurrency=config.pareto_concurrency,
                        runs_per_task=config.runs_per_task,
                    )
                )
                if config.persist_trajectories or single:
                    sv_trajs, sv_trajs_by_run = self._resolve_trajectories(seed_val, sv_raw)
                    self.trajectory_store.record_sweep(
                        phase="val",
                        round_idx=0,
                        candidate_id="phi_0_seed",
                        bundle_digest=seed_digest,
                        layer_mode="H_base",
                        tasks=seed_val_tasks or [],
                        summary=seed_val,
                        trajectories_by_task=sv_trajs,
                        trajectories_by_run=sv_trajs_by_run,
                    )
                if bank_id:
                    final_val_fast, fv_raw = _unpack_eval_output(
                        self.evaluator.evaluate_bundle(
                            val_tasks,
                            bundle_digest=seed_digest,
                            label="phi_0_memory_val",
                            layer_mode=config.layer_mode,
                            concurrency=config.pareto_concurrency,
                            runs_per_task=config.runs_per_task,
                        )
                    )
                    if config.persist_trajectories or single:
                        fv_trajs, fv_trajs_by_run = self._resolve_trajectories(final_val_fast, fv_raw)
                        self.trajectory_store.record_sweep(
                            phase="val",
                            round_idx=0,
                            candidate_id="phi_0_seed_with_memory",
                            bundle_digest=seed_digest,
                            layer_mode=config.layer_mode,
                            tasks=val_tasks,
                            summary=final_val_fast,
                            trajectories_by_task=fv_trajs,
                            trajectories_by_run=fv_trajs_by_run,
                        )
                else:
                    final_val_fast = seed_val

            seed_test: BundleEvalSummary | None = None
            final_test_fast: BundleEvalSummary | None = None
            if config.evaluate_val_test_at_end and test_tasks:
                seed_test, st_raw = _unpack_eval_output(
                    self.evaluator.evaluate_bundle(
                        seed_test_tasks or [],
                        bundle_digest=seed_digest,
                        label="phi_0_test",
                        layer_mode="H_base",
                        concurrency=config.pareto_concurrency,
                        runs_per_task=config.runs_per_task,
                    )
                )
                if config.persist_trajectories or single:
                    st_trajs, st_trajs_by_run = self._resolve_trajectories(seed_test, st_raw)
                    self.trajectory_store.record_sweep(
                        phase="test",
                        round_idx=0,
                        candidate_id="phi_0_seed",
                        bundle_digest=seed_digest,
                        layer_mode="H_base",
                        tasks=seed_test_tasks or [],
                        summary=seed_test,
                        trajectories_by_task=st_trajs,
                        trajectories_by_run=st_trajs_by_run,
                    )
                if bank_id:
                    final_test_fast, ft_raw = _unpack_eval_output(
                        self.evaluator.evaluate_bundle(
                            test_tasks,
                            bundle_digest=seed_digest,
                            label="phi_0_memory_test",
                            layer_mode=config.layer_mode,
                            concurrency=config.pareto_concurrency,
                            runs_per_task=config.runs_per_task,
                        )
                    )
                    if config.persist_trajectories or single:
                        ft_trajs, ft_trajs_by_run = self._resolve_trajectories(final_test_fast, ft_raw)
                        self.trajectory_store.record_sweep(
                            phase="test",
                            round_idx=0,
                            candidate_id="phi_0_seed_with_memory",
                            bundle_digest=seed_digest,
                            layer_mode=config.layer_mode,
                            tasks=test_tasks,
                            summary=final_test_fast,
                            trajectories_by_task=ft_trajs,
                            trajectories_by_run=ft_trajs_by_run,
                        )
                else:
                    final_test_fast = seed_test

            report = DualEvoRunReport(
                domain=config.domain,
                layer_mode=config.layer_mode,
                consolidation_mode=config.consolidation_mode,
                rounds=0,
                seed_entry=seed_entry,
                final_mounted_entry=seed_entry,
                best_pareto_entry=seed_entry,
                round_logs=[],
                archive_summary=self.gate.summary_dict(),
                trajectory_archive=self.trajectory_store.summary_dict(),
                distilled_artifacts=distilled_paths,
                memory_summary=latest_memory_summary,
                seed_val_summary=seed_val,
                final_val_summary=final_val_fast,
                seed_test_summary=seed_test,
                final_test_summary=final_test_fast,
            )
            (self.output_dir / "dualevo_report.json").write_text(
                json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            return report

        if config.consolidation_mode == "routed_pool":
            self._ensure_router()

        # Multi-round DualEvo loop (e = 1 ... E)
        previous_stream: list[dict[str, Any]] = []
        for round_idx in range(1, config.rounds + 1):
            use_pool_routing = (
                config.consolidation_mode == "routed_pool"
                and len(self.pool.active_entries) > 1
            )
            stream_resolver = (
                self._ensure_router().make_bundle_resolver(self.pool)
                if use_pool_routing
                else None
            )
            stream_label = (
                f"r{round_idx}_stream_routed_pool"
                if use_pool_routing
                else f"r{round_idx}_stream_{mounted_base.candidate_id}"
            )
            stream_layer = config.layer_mode if use_pool_routing else mounted_base.layer_mode
            round_stream_tasks = [
                replace(t, metadata={**dict(t.metadata or {}), "round": round_idx})
                for t in d_stream
            ]

            # Step 1: Execute full D_stream concurrently, streaming completed task records into background induction
            prefetched_trajectories = TrialTrajectories()
            prefetched_checks: dict[str, list[dict[str, Any]]] = {}
            stream_on_complete = None
            live_stream_path: Path | None = None
            with ExitStack() as stream_stack:
                if isinstance(bank, StreamMemory) and single:
                    live_stream_path = bank.home / f".live_round_{round_idx:02d}_stream.jsonl"
                    live_stream_path.unlink(missing_ok=True)
                    stream_stack.enter_context(prefetch_stream(bank, live_stream_path))
                    live_fh = stream_stack.enter_context(live_stream_path.open("wb"))
                    live_lock = threading.Lock()
                    sweep_candidate_id = "routed_pool" if use_pool_routing else mounted_base.candidate_id
                    sweep_bundle_digest = None if use_pool_routing else mounted_base.bundle_digest

                    def _on_stream_task_complete(
                        task_spec: TaskSpec,
                        trial_idx: int,
                        res: Any,
                        traj: dict[str, Any] | None,
                    ) -> None:
                        eff_traj = traj
                        if eff_traj is None and res.run_id:
                            try:
                                eff_traj = self.client.get_trajectory(res.run_id, include_raw=True)
                            except Exception:
                                eff_traj = None
                        if eff_traj is not None:
                            with live_lock:
                                prefetched_trajectories.record(task_spec.task_id, trial_idx, res.passed, eff_traj)
                        prompt_text = res.hydrated_prompt or task_spec.prompt
                        rd = res.routing_decision
                        routed_cid = (
                            rd.get("selected_candidate_id")
                            if isinstance(rd, dict)
                            else getattr(rd, "selected_candidate_id", None)
                        )
                        eff_bundle_id = str(routed_cid) if routed_cid else mounted_base.candidate_id
                        eff_bundle_digest = res.bundle_digest or mounted_base.bundle_digest
                        parsed_rec = build_task_round_record(
                            round_idx=round_idx,
                            bundle_id=eff_bundle_id,
                            bundle_digest=eff_bundle_digest,
                            task_prompt=prompt_text,
                            result=res,
                            trajectory=eff_traj,
                        )
                        checks: list[dict[str, Any]] | None = None
                        if config.domain == "appworld":
                            checks = contrast.training_checks(self.output_dir.parent, res.task_id, res.verify_stdout)
                        row = {
                            "schema": "dualevo.trajectory_record/v1",
                            "phase": "stream",
                            "round_idx": round_idx,
                            "candidate_id": sweep_candidate_id,
                            "bundle_digest": sweep_bundle_digest,
                            "layer_mode": stream_layer,
                            "task": serialize_task_spec(task_spec),
                            "eval_result": serialize_eval_result(res),
                            "parsed": serialize_parsed_record(parsed_rec),
                            **({"official_checks": checks} if checks is not None else {}),
                            "raw_trajectory": eff_traj,
                        }
                        encoded = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
                        with live_lock:
                            if checks is not None:
                                prefetched_checks[res.task_id] = checks
                            live_fh.write(encoded)
                            live_fh.flush()

                    stream_on_complete = _on_stream_task_complete

                eval_kwargs: dict[str, Any] = {
                    "bundle_digest": None if use_pool_routing else mounted_base.bundle_digest,
                    "label": stream_label,
                    "layer_mode": stream_layer,
                    "concurrency": config.stream_concurrency,
                    "bundle_resolver": stream_resolver,
                }
                if stream_on_complete is not None:
                    eval_kwargs["on_task_complete"] = stream_on_complete
                stream_summary, raw_traj_by_task = _unpack_eval_output(
                    self.evaluator.evaluate_bundle(round_stream_tasks, **eval_kwargs)
                )
            if live_stream_path is not None:
                live_stream_path.unlink(missing_ok=True)
            if prefetched_trajectories:
                merged_raw_traj = TrialTrajectories()
                merged_raw_traj.update(raw_traj_by_task)
                if isinstance(raw_traj_by_task, TrialTrajectories):
                    merged_raw_traj.trials.update(raw_traj_by_task.trials)
                merged_raw_traj.update(prefetched_trajectories)
                merged_raw_traj.trials.update(prefetched_trajectories.trials)
                raw_traj_by_task = merged_raw_traj
            traj_by_task, traj_by_run = self._resolve_trajectories(stream_summary, raw_traj_by_task)

            if single and Counter(r.task_id for r in stream_summary.results) != Counter(t.task_id for t in d_stream):
                raise ValueError("Stream evaluation must return exactly one result for every task")

            records_by_task, transitions = self.tracker.record_round(
                round_idx=round_idx,
                bundle_id=mounted_base.candidate_id,
                bundle_digest=mounted_base.bundle_digest,
                tasks=round_stream_tasks,
                results=stream_summary.results,
                trajectories_by_task=traj_by_task,
            )
            stream_archive_file: str | None = None
            if config.persist_trajectories or single:
                checks_by_task: dict[str, list[dict[str, Any]]] | None = None
                if single and config.domain == "appworld":
                    checks_by_task = {
                        r.task_id: (
                            prefetched_checks[r.task_id]
                            if r.task_id in prefetched_checks
                            else contrast.training_checks(self.output_dir.parent, r.task_id, r.verify_stdout)
                        )
                        for r in stream_summary.results
                    }
                archived_path = self.trajectory_store.record_sweep(
                    phase="stream",
                    round_idx=round_idx,
                    candidate_id="routed_pool" if use_pool_routing else mounted_base.candidate_id,
                    bundle_digest=None if use_pool_routing else mounted_base.bundle_digest,
                    layer_mode=stream_layer,
                    tasks=round_stream_tasks,
                    summary=stream_summary,
                    trajectories_by_task=traj_by_task,
                    trajectories_by_run=traj_by_run,
                    records_by_task=records_by_task,
                    checks_by_task=checks_by_task,
                )
                stream_archive_file = str(archived_path)

            memory_ingest = None
            memory_context: dict[str, Any] | None = None
            if bank_id:
                self._append_train_run_ids(
                    cumulative_train_run_ids,
                    stream_summary,
                    expected_count=len(d_stream),
                    context=f"{config.domain} stream",
                )
                memory_ingest, latest_memory_summary = self._ingest_and_snapshot_memory(
                    bank_id=bank_id,
                    config=config,
                    cumulative_run_ids=cumulative_train_run_ids,
                    round_idx=round_idx,
                )
                if config.memory_guided_proposer:
                    memory_context = latest_memory_summary

            tr_counts = self.tracker.transition_counts(round_idx)
            clusters = self.tracker.build_failure_clusters(round_idx)
            regressions = [d for d in transitions if d.bucket == "pass_to_fail"]

            bank_report = None
            if bank is not None:
                directions, bank_report = bank.plan(stream_archive_file, self.proposer, mounted_base,
                                                     config.domain, config.proposals_per_round)
                memory_context = {**(memory_context or {}), "stream_directions": bank_report["directions"]}
            else:
                directions = self.tracker.build_orthogonal_directions(
                    round_idx,
                    clusters=clusters,
                    parent_candidate_id=(
                        "pool" if use_pool_routing else mounted_base.candidate_id
                    ),
                    max_directions=config.proposals_per_round,
                )

            # Verify strict mathematical task-disjoint partition invariant on D_stream^fail
            failed_stream_ids = {tid for tid, rec in records_by_task.items() if not rec.passed}
            union_dir_ids: set[str] = set()
            pairwise_disjoint = True
            for d in directions:
                d_set = set(d.task_ids)
                if not union_dir_ids.isdisjoint(d_set):
                    pairwise_disjoint = False
                union_dir_ids |= d_set
            partition_check = {
                "failed_stream_count": len(failed_stream_ids),
                "direction_count": len(directions),
                "pairwise_disjoint": pairwise_disjoint,
                "complete_coverage": union_dir_ids == failed_stream_ids,
            }

            # Optional inline C2/C3 distillation
            distill_round_stats: dict[str, Any] | None = None
            if config.enable_inline_distillation:
                distill_round_stats = self.distiller.update_from_round(
                    round_idx=round_idx,
                    tracker=self.tracker,
                )
                self.distiller.export_offline_artifacts(self.output_dir / "offline_kb" / f"round_{round_idx:02d}")

            # Step 2: Propose orthogonal directional C0/C1 candidates
            contrast_audit: list[dict[str, Any]] = []
            if single and not directions:
                raw_proposals = []
            elif contrast_mode:
                current = [
                    contrast.trace(
                        r.task_id,
                        r.group_key,
                        r.run_id,
                        r.passed,
                        traj_by_task.get(r.task_id) or {},
                        contrast.training_checks(self.output_dir.parent, r.task_id, r.verify_stdout),
                    )
                    for r in stream_summary.results
                ]
                raw_proposals, contrast_audit = self.proposer.propose_from_stream(
                    current,
                    previous_stream,
                    mounted_base,
                    seed_draft,
                    round_idx,
                    config.proposals_per_round,
                )
                previous_stream = current
            elif config.consolidation_mode == "routed_pool" and directions and round_idx >= 2:
                # In routed_pool mode at round >= 2, fork each orthogonal direction from the specialist
                # that predominantly handled its tasks (so sibling specialists remain cleanly specialized).
                raw_proposals = []
                for direction in directions:
                    parent_counts = Counter(
                        records_by_task[tid].bundle_id
                        for tid in direction.task_ids
                        if tid in records_by_task
                    )
                    dom_parent_id = parent_counts.most_common(1)[0][0] if parent_counts else seed_entry.candidate_id
                    try:
                        dir_parent = self.gate.get(dom_parent_id)
                    except KeyError:
                        dir_parent = seed_entry
                    sub_props = self.proposer.propose_candidates(
                        round_idx=round_idx,
                        domain=config.domain,
                        layer_mode=config.layer_mode,
                        seed_draft=seed_draft,
                        parent_entry=dir_parent,
                        clusters=clusters,
                        regressions=regressions,
                        records_by_task=records_by_task,
                        max_proposals=1,
                        directions=[direction],
                        memory_context=memory_context,
                    )
                    raw_proposals.extend(sub_props)
            else:
                # In Round 1 (and in `merge` mode), fork orthogonal directions off `seed_entry` (for routed_pool R1)
                # or `mounted_base` (for merge mode).
                fork_parent = seed_entry if config.consolidation_mode == "routed_pool" else mounted_base
                raw_proposals = self.proposer.propose_candidates(
                    round_idx=round_idx,
                    domain=config.domain,
                    layer_mode=config.layer_mode,
                    seed_draft=seed_draft,
                    parent_entry=fork_parent,
                    clusters=clusters,
                    regressions=regressions,
                    records_by_task=records_by_task,
                    max_proposals=config.proposals_per_round,
                    directions=directions,
                    memory_context=memory_context,
                )

            # Step 3: Static validation & counterfactual call_view prescreening
            valid_proposals: list[CandidateProposal] = []
            validation_errors: dict[str, list[str]] = {}
            for prop in raw_proposals:
                if single and (not prop.evidence.get("stream_failure_runs")
                               or not mounted_base.draft.diff_components(prop.draft)):
                    validation_errors[prop.proposal_id] = [prop.rationale or "no grounded component change"]
                    continue
                prop.draft.enforce_layer_mask(seed_draft, config.layer_mode)
                errs = self.prescreener.validate_static(
                    prop.draft,
                    parent_draft=seed_draft,
                    layer_mode=config.layer_mode,
                    domain=config.domain,
                )
                if errs:
                    validation_errors[prop.proposal_id] = errs
                    continue
                prop.bundle_digest = self._materialize_and_import(
                    prop.draft,
                    label=prop.proposal_id,
                    description=prop.rationale[:180],
                )
                parent_draft = next(
                    (entry.draft for entry in self.gate.entries if entry.bundle_digest == prop.parent_digest),
                    seed_draft,
                )
                if _is_contrast_pair_evidence(prop.evidence):
                    prop.prescreen = contrast.screen(
                        self.client, prop, parent_draft=parent_draft, trajectories_by_run_id=traj_by_run,
                    )
                    if prop.prescreen.calls_inspected != 2:
                        validation_errors[prop.proposal_id] = prop.prescreen.notes or ["incomplete contrast evidence"]
                        continue
                else:
                    local_score = self.prescreener.score_proposal(
                        prop, trajectories_by_run_id=traj_by_run, clusters=clusters, parent_draft=parent_draft,
                    )
                    if single or local_score.calls_inspected:
                        prop.prescreen = local_score
                valid_proposals.append(prop)

            valid_proposals.sort(
                key=lambda p: (-(p.prescreen.composite_score if p.prescreen else 0.0), p.proposal_id)
            )
            shortlisted = valid_proposals[: config.max_pareto_evals_per_round]

            # Step 4: Evaluate directional specialists on D_pareto
            gate_decisions: list[dict[str, Any]] = []
            next_base = mounted_base
            round_specialist_entries: list[DualEvoArchiveEntry] = []
            round_pareto_tasks = [
                replace(t, metadata={**dict(t.metadata or {}), "round": round_idx})
                for t in d_pareto
            ]
            post_pareto_added_runs = 0

            for prop in shortlisted:
                pareto_eval, pareto_raw_trajs = _unpack_eval_output(
                    self.evaluator.evaluate_bundle(
                        round_pareto_tasks,
                        bundle_digest=prop.bundle_digest,
                        label=prop.proposal_id,
                        layer_mode=config.layer_mode,
                        concurrency=config.pareto_concurrency,
                    )
                )
                pareto_trajs, pareto_trajs_by_run = self._resolve_trajectories(pareto_eval, pareto_raw_trajs)
                self.pool.similarity_index.ingest_from_eval(round_pareto_tasks, pareto_eval)
                if bank_id and round_pareto_tasks and not single:
                    post_pareto_added_runs += len(
                        self._append_train_run_ids(
                            cumulative_train_run_ids,
                            pareto_eval,
                            expected_count=len(round_pareto_tasks),
                            context=f"{config.domain} specialist {prop.proposal_id} pareto",
                        )
                    )
                if config.persist_trajectories or single:
                    self.trajectory_store.record_sweep(
                        phase="pareto",
                        round_idx=round_idx,
                        candidate_id=prop.proposal_id,
                        bundle_digest=prop.bundle_digest,
                        layer_mode=config.layer_mode,
                        tasks=round_pareto_tasks,
                        summary=pareto_eval,
                        trajectories_by_task=pareto_trajs,
                        trajectories_by_run=pareto_trajs_by_run,
                    )
                entry = DualEvoArchiveEntry(
                    candidate_id=prop.proposal_id,
                    round_idx=round_idx,
                    bundle_digest=prop.bundle_digest,
                    label=prop.proposal_id,
                    layer_mode=config.layer_mode,
                    origin_kind=prop.origin_kind,
                    parent_ids=list(prop.parent_candidate_ids),
                    parent_digests=[prop.parent_digest] if prop.parent_digest else [],
                    target_clusters=list(prop.target_clusters),
                    mutated_components=list(prop.mutated_components),
                    step_mutated_components=list(prop.step_mutated_components),
                    rationale=prop.rationale,
                    draft=prop.draft.clone(),
                    pareto_summary=pareto_eval,
                    instance_scores=pareto_eval.instance_score_map(),
                    prescreen=prop.prescreen,
                    direction_id=prop.direction_id,
                    archetype=prop.archetype,
                )
                self.gate.add(entry)
                prof = self.profiler.build_profile(
                    entry=entry,
                    tasks=d_pareto,
                    pareto_summary=pareto_eval,
                    trajectories_by_task=pareto_trajs,
                )
                self.pool.register_candidate(archive_entry=entry, profile=prof, recompute_active=False)
                round_specialist_entries.append(entry)

                accepted, reason = self.gate.should_promote(entry, next_base)
                if accepted and not use_pool_mode:
                    entry.promoted_as_round_base = True
                    next_base = entry
                gate_decisions.append(
                    {
                        "candidate_id": entry.candidate_id,
                        "origin_kind": entry.origin_kind,
                        "direction_id": entry.direction_id,
                        "archetype": entry.archetype,
                        "bundle_digest": entry.bundle_digest,
                        "prescreen_score": prop.prescreen.composite_score if prop.prescreen else None,
                        "pareto_pass_rate": round(pareto_eval.pass_rate, 4),
                        "pareto_mean_instance_score": round(pareto_eval.mean_instance_score, 4),
                        "pareto_transitions": {
                            "vs_round_base": compute_eval_transitions(pareto_eval, mounted_base.pareto_summary),
                            "vs_seed": compute_eval_transitions(pareto_eval, seed_entry.pareto_summary),
                        },
                        "accepted_as_base": accepted if not use_pool_mode else False,
                        "reason": reason,
                    }
                )

            # Step 5: Consolidation Mode Branch (`merge` vs `routed_pool`)
            merge_audit: dict[str, Any] | None = None
            pool_snapshot: dict[str, Any] | None = None

            if config.consolidation_mode == "merge":
                non_regressing = [
                    e
                    for e in round_specialist_entries
                    if e.pareto_summary.mean_instance_score
                    >= mounted_base.pareto_summary.mean_instance_score - self.gate.score_eps
                ]
                merge_inputs = non_regressing if len(non_regressing) >= 2 else round_specialist_entries
                merged_spec = (
                    merge_orthogonal_entries(
                        entries=merge_inputs,
                        base_entry=mounted_base,
                        seed_draft=seed_draft,
                        layer_mode=config.layer_mode,
                        domain=config.domain,
                    )
                    if len(merge_inputs) >= 2
                    else None
                )
                if merged_spec is not None:
                    merge_cid = f"r{round_idx}_orthogonal_merge"
                    merge_draft: BundleDraft = merged_spec["draft"]
                    merge_rationale = (
                        f"Orthogonal multi-direction merge combining {merged_spec['parent_ids']} "
                        f"across {merged_spec['mutated_components']}."
                    )
                    merge_digest = self._materialize_and_import(
                        merge_draft,
                        label=merge_cid,
                        description=merge_rationale[:180],
                    )
                    merge_eval, merge_raw_trajs = _unpack_eval_output(
                        self.evaluator.evaluate_bundle(
                            round_pareto_tasks,
                            bundle_digest=merge_digest,
                            label=merge_cid,
                            layer_mode=config.layer_mode,
                            concurrency=config.pareto_concurrency,
                        )
                    )
                    merge_trajs, merge_trajs_by_run = self._resolve_trajectories(merge_eval, merge_raw_trajs)
                    if bank_id and round_pareto_tasks and not single:
                        post_pareto_added_runs += len(
                            self._append_train_run_ids(
                                cumulative_train_run_ids,
                                merge_eval,
                                expected_count=len(round_pareto_tasks),
                                context=f"{config.domain} {merge_cid} pareto",
                            )
                        )
                    if config.persist_trajectories or single:
                        self.trajectory_store.record_sweep(
                            phase="pareto",
                            round_idx=round_idx,
                            candidate_id=merge_cid,
                            bundle_digest=merge_digest,
                            layer_mode=config.layer_mode,
                            tasks=round_pareto_tasks,
                            summary=merge_eval,
                            trajectories_by_task=merge_trajs,
                            trajectories_by_run=merge_trajs_by_run,
                        )
                    merge_entry = DualEvoArchiveEntry(
                        candidate_id=merge_cid,
                        round_idx=round_idx,
                        bundle_digest=merge_digest,
                        label=merge_cid,
                        layer_mode=config.layer_mode,
                        origin_kind="orthogonal_merge",
                        parent_ids=merged_spec["parent_ids"],
                        parent_digests=merged_spec["parent_digests"],
                        target_clusters=merged_spec["target_clusters"],
                        mutated_components=merged_spec["mutated_components"],
                        step_mutated_components=merged_spec["step_mutated_components"],
                        rationale=merge_rationale,
                        draft=merge_draft.clone(),
                        pareto_summary=merge_eval,
                        instance_scores=merge_eval.instance_score_map(),
                    )
                    self.gate.add(merge_entry)

                    beats_prior_base, base_reason = self.gate.should_promote(merge_entry, mounted_base)
                    best_spec_score = next_base.pareto_summary.mean_instance_score
                    merge_score = merge_eval.mean_instance_score
                    non_inferior_to_specialists = merge_score >= best_spec_score - self.gate.score_eps

                    if beats_prior_base and non_inferior_to_specialists:
                        merge_entry.promoted_as_round_base = True
                        next_base = merge_entry
                        merge_status = "promoted_orthogonal_merge"
                        merge_reason = (
                            f"accepted orthogonal merge: holdout score {merge_score:.4f} >= "
                            f"best specialist {best_spec_score:.4f} and strictly improves prior base "
                            f"{mounted_base.pareto_summary.mean_instance_score:.4f}"
                        )
                    else:
                        merge_status = "rejected_interference_fallback"
                        merge_reason = (
                            f"fallback to `{next_base.candidate_id}`: merged holdout score={merge_score:.4f} "
                            f"vs best specialist={best_spec_score:.4f} ({base_reason})"
                        )

                    gate_decisions.append(
                        {
                            "candidate_id": merge_cid,
                            "origin_kind": "orthogonal_merge",
                            "direction_id": None,
                            "archetype": None,
                            "bundle_digest": merge_digest,
                            "prescreen_score": None,
                            "pareto_pass_rate": round(merge_eval.pass_rate, 4),
                            "pareto_mean_instance_score": round(merge_score, 4),
                            "pareto_transitions": {
                                "vs_round_base": compute_eval_transitions(merge_eval, mounted_base.pareto_summary),
                                "vs_seed": compute_eval_transitions(merge_eval, seed_entry.pareto_summary),
                            },
                            "accepted_as_base": merge_status == "promoted_orthogonal_merge",
                            "reason": merge_reason,
                        }
                    )
                    merge_audit = {
                        "candidate_id": merge_cid,
                        "constituent_ids": merged_spec["parent_ids"],
                        "status": merge_status,
                        "merged_pareto_pass_rate": round(merge_eval.pass_rate, 4),
                        "merged_mean_instance_score": round(merge_score, 4),
                        "selected_base_after_gate": next_base.candidate_id,
                        "reason": merge_reason,
                    }
            elif use_pool_mode:
                active_ids = self.pool.recompute_active_pool()
                self.pool.save(self.output_dir / "pool")
                next_base = self.gate.best_entry()
                pool_snapshot = {
                    "active_candidate_ids": active_ids,
                    "pool_size": len(active_ids),
                    "total_evaluated_candidates": len(self.pool.all_entries),
                    "union_oracle_pareto_pass_rate": self.pool.union_oracle_pass_rate(len(d_pareto)),
                    "active_archetypes": [
                        e.profile.archetype or "seed_baseline" for e in self.pool.active_entries
                    ],
                }

            if single:
                for entry, decision in zip(round_specialist_entries, gate_decisions):
                    entry.promoted_as_round_base = entry is next_base
                    decision["accepted_as_base"] = entry is next_base

            post_pareto_memory_ingest = None
            if bank_id and post_pareto_added_runs > 0:
                post_pareto_memory_ingest, latest_memory_summary = self._ingest_and_snapshot_memory(
                    bank_id=bank_id,
                    config=config,
                    cumulative_run_ids=cumulative_train_run_ids,
                    round_idx=round_idx,
                )

            round_logs.append(
                {
                    "round_idx": round_idx,
                    "consolidation_mode": config.consolidation_mode,
                    "mounted_base_before_round": mounted_base.candidate_id,
                    "mounted_base_after_round": next_base.candidate_id,
                    "stream_routed_by_pool": use_pool_routing,
                    "stream_routed_distribution": stream_summary.routed_distribution() if use_pool_routing else None,
                    "stream_trajectory_file": stream_archive_file,
                    **({"stream_memory_file": str(bank.home / f"round_{round_idx:02d}.json"),
                        "internal_memory_mode": bank_report.get("internal_memory_mode"),
                        "memory_audit": bank_report.get("memory_audit"),
                        "web_audit": bank_report.get("web_audit"),
                        "direction_audits": bank_report.get("direction_audits"),
                        "stream_proposal_decisions": [
                            {"direction_id": p.direction_id, "proposal_id": p.proposal_id,
                             "components": p.step_mutated_components, "rationale": p.rationale,
                             "step_refs": p.evidence.get("step_refs", []),
                             **({"web_content_clue_ids": p.evidence["web_content_clue_ids"]}
                                if p.evidence.get("web_content_clue_ids") else {}),
                             **({"web_structural_pattern_ids": p.evidence["web_structural_pattern_ids"]}
                                if p.evidence.get("web_structural_pattern_ids") else {})}
                            for p in raw_proposals],
                        "deferred_failure_task_ids": sorted(failed_stream_ids - union_dir_ids),
                        "stream_memory_groups": len(bank_report["groups"]),
                        "reviewed_failure_runs": len({rid for p in bank_report["directions"].values() for rid in p["failure_run_ids"]})}
                       if bank_report is not None else {}),
                    "stream_summary": stream_summary.to_dict(),
                    "transition_counts": tr_counts,
                    "failure_clusters": [c.to_dict() for c in clusters],
                    "orthogonal_directions": [d.to_dict() for d in directions],
                    "orthogonal_partition_check": partition_check,
                    **({"memory_ingest": memory_ingest} if bank_id else {}),
                    **({"post_pareto_memory_ingest": post_pareto_memory_ingest} if post_pareto_memory_ingest else {}),
                    **({"memory_summary": latest_memory_summary} if latest_memory_summary else {}),
                    "call_view_available": call_view_available,
                    "validation_errors": validation_errors,
                    "gate_decisions": gate_decisions,
                    "merge_audit": merge_audit,
                    "pool_snapshot": pool_snapshot,
                    "contrast_audit": contrast_audit,
                    "distillation": distill_round_stats,
                }
            )
            mounted_base = next_base

        distilled_paths = (
            self.distiller.export_offline_artifacts(self.output_dir / "offline_kb")
            if config.enable_inline_distillation
            else {}
        )

        seed_val: BundleEvalSummary | None = None
        final_val: BundleEvalSummary | None = None
        seed_test: BundleEvalSummary | None = None
        final_test: BundleEvalSummary | None = None

        if config.evaluate_val_test_at_end:
            final_candidate_id = mounted_base.candidate_id
            if bank_id and final_candidate_id == seed_entry.candidate_id:
                final_candidate_id += "_with_memory"
            use_final_router = (
                config.consolidation_mode == "routed_pool"
                and len(self.pool.active_entries) > 1
            )
            final_resolver = (
                self._ensure_router().make_bundle_resolver(self.pool)
                if use_final_router
                else None
            )

            if val_tasks:
                seed_val, sv_raw = _unpack_eval_output(
                    self.evaluator.evaluate_bundle(
                        seed_val_tasks or [],
                        bundle_digest=seed_entry.bundle_digest,
                        label="seed_val",
                        layer_mode="H_base",
                        concurrency=config.pareto_concurrency,
                        runs_per_task=config.runs_per_task,
                    )
                )
                seed_entry.val_summary = seed_val
                if config.persist_trajectories or single:
                    sv_trajs, sv_trajs_by_run = self._resolve_trajectories(seed_val, sv_raw)
                    self.trajectory_store.record_sweep(
                        phase="val",
                        round_idx=config.rounds,
                        candidate_id=seed_entry.candidate_id,
                        bundle_digest=seed_entry.bundle_digest,
                        layer_mode="H_base",
                        tasks=seed_val_tasks or [],
                        summary=seed_val,
                        trajectories_by_task=sv_trajs,
                        trajectories_by_run=sv_trajs_by_run,
                    )
                if not bank_id and not use_final_router and mounted_base.candidate_id == seed_entry.candidate_id:
                    final_val = seed_val
                else:
                    final_val, fv_raw = _unpack_eval_output(
                        self.evaluator.evaluate_bundle(
                            val_tasks,
                            bundle_digest=None if use_final_router else mounted_base.bundle_digest,
                            label="final_routed_pool_val" if use_final_router else "final_mounted_val",
                            layer_mode=config.layer_mode,
                            concurrency=config.pareto_concurrency,
                            bundle_resolver=final_resolver,
                            runs_per_task=config.runs_per_task,
                        )
                    )
                    mounted_base.val_summary = final_val
                    if config.persist_trajectories or single:
                        fv_trajs, fv_trajs_by_run = self._resolve_trajectories(final_val, fv_raw)
                        self.trajectory_store.record_sweep(
                            phase="val",
                            round_idx=config.rounds,
                            candidate_id="routed_pool" if use_final_router else final_candidate_id,
                            bundle_digest=None if use_final_router else mounted_base.bundle_digest,
                            layer_mode=config.layer_mode,
                            tasks=val_tasks,
                            summary=final_val,
                            trajectories_by_task=fv_trajs,
                            trajectories_by_run=fv_trajs_by_run,
                        )

            if test_tasks:
                seed_test, st_raw = _unpack_eval_output(
                    self.evaluator.evaluate_bundle(
                        seed_test_tasks or [],
                        bundle_digest=seed_entry.bundle_digest,
                        label="seed_test",
                        layer_mode="H_base",
                        concurrency=config.pareto_concurrency,
                        runs_per_task=config.runs_per_task,
                    )
                )
                seed_entry.test_summary = seed_test
                if config.persist_trajectories or single:
                    st_trajs, st_trajs_by_run = self._resolve_trajectories(seed_test, st_raw)
                    self.trajectory_store.record_sweep(
                        phase="test",
                        round_idx=config.rounds,
                        candidate_id=seed_entry.candidate_id,
                        bundle_digest=seed_entry.bundle_digest,
                        layer_mode="H_base",
                        tasks=seed_test_tasks or [],
                        summary=seed_test,
                        trajectories_by_task=st_trajs,
                        trajectories_by_run=st_trajs_by_run,
                    )
                if not bank_id and not use_final_router and mounted_base.candidate_id == seed_entry.candidate_id:
                    final_test = seed_test
                else:
                    final_test, ft_raw = _unpack_eval_output(
                        self.evaluator.evaluate_bundle(
                            test_tasks,
                            bundle_digest=None if use_final_router else mounted_base.bundle_digest,
                            label="final_routed_pool_test" if use_final_router else "final_mounted_test",
                            layer_mode=config.layer_mode,
                            concurrency=config.pareto_concurrency,
                            bundle_resolver=final_resolver,
                            runs_per_task=config.runs_per_task,
                        )
                    )
                    mounted_base.test_summary = final_test
                    if config.persist_trajectories or single:
                        ft_trajs, ft_trajs_by_run = self._resolve_trajectories(final_test, ft_raw)
                        self.trajectory_store.record_sweep(
                            phase="test",
                            round_idx=config.rounds,
                            candidate_id="routed_pool" if use_final_router else final_candidate_id,
                            bundle_digest=None if use_final_router else mounted_base.bundle_digest,
                            layer_mode=config.layer_mode,
                            tasks=test_tasks,
                            summary=final_test,
                            trajectories_by_task=ft_trajs,
                            trajectories_by_run=ft_trajs_by_run,
                        )

        pool_summary_out: dict[str, Any] | None = None
        if config.consolidation_mode == "routed_pool":
            manifest_path = self.pool.save(self.output_dir / "pool")
            pool_summary_out = {
                "manifest_path": str(manifest_path),
                "max_pool_size": self.pool.max_pool_size,
                "active_candidate_ids": [e.candidate_id for e in self.pool.active_entries],
                "union_oracle_pareto_pass_rate": self.pool.union_oracle_pass_rate(len(d_pareto)),
                "candidates": [
                    {
                        "candidate_id": e.candidate_id,
                        "bundle_digest": e.bundle_digest,
                        "archetype": e.profile.archetype,
                        "val_pass_rate": e.profile.val_pass_rate,
                        "passed_task_ids": e.profile.passed_task_ids,
                    }
                    for e in self.pool.active_entries
                ],
            }

        epistemic_cfg: dict[str, Any] = {
            "internal_memory_mode": (
                bank.effective_internal_memory_mode
                if isinstance(bank, StreamMemory)
                else config.internal_memory_mode
            ),
            "proposer_web_search": (
                bank.effective_web_search_mode
                if isinstance(bank, StreamMemory)
                else (config.proposer_web_search or "none")
            ),
            "runtime_search_mode": config.search_mode if memory_enabled else "none",
            "runtime_external_search_mode": eff_ext_mode if memory_enabled else "none",
        }
        report = DualEvoRunReport(
            domain=config.domain,
            layer_mode=config.layer_mode,
            consolidation_mode=config.consolidation_mode,
            rounds=config.rounds,
            seed_entry=seed_entry,
            final_mounted_entry=mounted_base,
            best_pareto_entry=self.gate.best_entry(),
            round_logs=round_logs,
            archive_summary=self.gate.summary_dict(),
            trajectory_archive=self.trajectory_store.summary_dict(),
            distilled_artifacts=distilled_paths,
            pool_summary=pool_summary_out,
            router_info=self.router_info,
            memory_summary=latest_memory_summary,
            epistemic_config=epistemic_cfg,
            seed_val_summary=seed_val,
            final_val_summary=final_val,
            seed_test_summary=seed_test,
            final_test_summary=final_test,
        )
        (self.output_dir / "dualevo_report.json").write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return report


def evaluate_saved_pool_with_router(
    *,
    pool_dir: Path,
    client: LilyClient,
    evaluator: TaskEvaluator,
    router: RankWeightedRouter,
    router_info: dict[str, Any] | None = None,
    val_tasks: list[TaskSpec] | None = None,
    test_tasks: list[TaskSpec] | None = None,
    layer_mode: LayerMode = "C0+C1",
    concurrency: int = 2,
    runs_per_task: int = 1,
    output_dir: Path | None = None,
    search_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Zero-re-evolution evaluation of a saved `DualEvoSiblingPool` under any new `RouterModel`."""
    pool = DualEvoSiblingPool.load(pool_dir)
    rematerialize_root = (output_dir or pool_dir) / "_reimported_bundles"
    rematerialize_root.mkdir(parents=True, exist_ok=True)

    # Ensure every active candidate bundle exists in the target `lily serve` instance
    for entry in pool.active_entries:
        bdir = rematerialize_root / entry.candidate_id
        entry.draft.materialize(
            bdir,
            name=entry.candidate_id,
            description=f"Re-imported DualEvo pool specialist {entry.candidate_id}",
        )
        imp = client.import_bundle(bdir, label=entry.candidate_id, note="reroute import")
        new_digest = _extract_digest(imp)
        entry.bundle_digest = new_digest
        entry.profile.bundle_digest = new_digest

    resolver = router.make_bundle_resolver(pool)
    val_summary: BundleEvalSummary | None = None
    test_summary: BundleEvalSummary | None = None
    eff_val_tasks = (
        [replace(t, search_policy=dict(search_policy)) for t in val_tasks]
        if (val_tasks and search_policy is not None)
        else val_tasks
    )
    eff_test_tasks = (
        [replace(t, search_policy=dict(search_policy)) for t in test_tasks]
        if (test_tasks and search_policy is not None)
        else test_tasks
    )

    if eff_val_tasks:
        val_summary, _ = _unpack_eval_output(
            evaluator.evaluate_bundle(
                eff_val_tasks,
                bundle_digest=None,
                label="reroute_routed_pool_val",
                layer_mode=layer_mode,
                concurrency=concurrency,
                bundle_resolver=resolver,
                runs_per_task=runs_per_task,
            )
        )
    if eff_test_tasks:
        test_summary, _ = _unpack_eval_output(
            evaluator.evaluate_bundle(
                eff_test_tasks,
                bundle_digest=None,
                label="reroute_routed_pool_test",
                layer_mode=layer_mode,
                concurrency=concurrency,
                bundle_resolver=resolver,
                runs_per_task=runs_per_task,
            )
        )

    payload = {
        "mode": "dualevo_reroute",
        "pool_manifest": str(pool_dir),
        "active_candidate_ids": [e.candidate_id for e in pool.active_entries],
        "router_info": router_info or {"models": router.router_models},
        "runs_per_task": runs_per_task,
        "val": val_summary.to_dict() if val_summary else None,
        "test": test_summary.to_dict() if test_summary else None,
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "reroute_report.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return payload
