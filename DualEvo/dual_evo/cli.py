"""Unified CLI for DualEvo: C0/C1 evolution (`merge` or `routed_pool`), `reroute`, split inspection, and post-hoc C2/C3 distillation."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Iterator

from dual_evo.ablation import add_ablation_flag
from dual_evo.benchmarks import (
    AppWorldBridgePool,
    AppWorldEvaluator,
    DBBenchBridgeServer,
    DBBenchEvaluator,
    MockDomainSuite,
    SWEGymEvaluator,
    SimulatedMultiBenchmarkAgentServer,
    build_appworld_tasks,
    build_dbbench_tasks,
    build_swegym_tasks,
    open_mock_domain_suite,
    partition_appworld_splits,
    partition_dbbench_splits,
    partition_swe_gym_splits,
)
from dual_evo.copilot_proxy import FIXED_PROPOSAL_MODEL
from dual_evo.distiller import distill_from_trajectory_dir
from dual_evo.engine import DualEvoConfig, DualEvoEngine, evaluate_saved_pool_with_router
from dual_evo.lily_client import LilyClient, LilyServerProcess
from dual_evo.proposer import OpenAICompatibleClusterProposer, RuleBasedClusterProposer
from dual_evo.router_pool import build_dualevo_router
from dual_evo.types import BundleDraft
from dual_evo.expert_prior import GENERAL_C5_PATH
from dual_evo.stream_memory import default_dsh_complex_repo


def _default_lily_repo() -> Path:
    for env_key in ("LILY_REPO", "LILY_REPO_DIR"):
        env_val = os.environ.get(env_key)
        if env_val and (Path(env_val) / "package.json").is_file():
            return Path(env_val)
    sessions_dir = Path("/sessions")
    if sessions_dir.is_dir():
        for cand in sorted(sessions_dir.glob("*/mnt/Lily")):
            if (cand / "package.json").is_file():
                return cand
    # Support sibling checkouts and the standard harness_v / harness_evo_variant layout.
    parent = Path(__file__).resolve().parents[2]
    for candidate in (parent / "Lily", parent.parent / "harness_v" / "Lily"):
        if (candidate / "bin" / "lily.mjs").is_file():
            return candidate
    return Path.home() / "Documents" / "Lily"


def _parse_router_models(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    items = [m.strip() for m in raw.split(",") if m.strip()]
    return items or None


def _build_lily_provider_config(
    executor_model: str,
    executor_base_url: str | None,
    executor_api_key: str | None,
    *,
    service_model: str | None = None,
    service_base_url: str | None = None,
    service_api_key: str | None = None,
) -> dict[str, Any] | None:
    if not executor_base_url and not (service_model and service_base_url):
        return None
    providers: dict[str, Any] = {}
    cfg: dict[str, Any] = {"providers": providers}
    if executor_base_url:
        parts = executor_model.split("/", 1)
        prov_name, model_id = (parts[0], parts[1]) if len(parts) == 2 else ("openai", parts[0])
        cfg["model"] = f"{prov_name}/{model_id}"
        providers[prov_name] = {
            "api": "openai-completions",
            "baseUrl": executor_base_url,
            **({"apiKey": executor_api_key} if executor_api_key else {}),
            "models": [{"id": model_id}],
        }
    if service_model and service_base_url:
        sparts = service_model.split("/", 1)
        sprov, smodel_id = (sparts[0], sparts[1]) if len(sparts) == 2 else ("copilot", sparts[0])
        existing = providers.get(sprov)
        if existing and existing.get("baseUrl") == service_base_url:
            if not any(m.get("id") == smodel_id for m in existing.get("models", [])):
                existing.setdefault("models", []).append({"id": smodel_id})
        elif sprov not in providers:
            providers[sprov] = {
                "api": "openai-completions",
                "baseUrl": service_base_url,
                **({"apiKey": service_api_key} if service_api_key else {}),
                "models": [{"id": smodel_id}],
            }
    return cfg


def _resolve_domain_data_root(domain: str, data_root: Path | None) -> Path:
    if data_root is None:
        raise SystemExit(f"ERROR: `--data-root` is required for real `{domain}` execution.")
    folder_map = {"appworld": "AppWorld", "dbbench": "DBBench", "swe_gym": "SWE-Gym"}
    sub = data_root / folder_map[domain]
    return sub if sub.is_dir() else data_root


@contextmanager
def open_real_domain_suite(
    *,
    domain: str,
    data_root: Path,
    client: LilyClient,
    work_dir: Path,
    executor_model: str,
    pareto_size: int = 0,
    max_concurrency: int = 2,
    repo_checkouts_root: Path | None = None,
    swegym_backend: str = "local",
    appworld_root: Path | None = None,
    appworld_max_turns: int = 22,
    appworld_timeout_ms: int = 120_000,
) -> Iterator[MockDomainSuite]:
    d_root = _resolve_domain_data_root(domain, data_root)
    work_dir.mkdir(parents=True, exist_ok=True)
    seed_dir = work_dir / "workspace_seeds"

    with ExitStack() as stack:
        if domain == "appworld":
            sp = partition_appworld_splits(d_root, pareto_size=pareto_size or 60)
            pool = stack.enter_context(
                AppWorldBridgePool(
                    num_workers=max(1, max_concurrency),
                    mock=False,
                    appworld_root=appworld_root or d_root,
                )
            )
            budget = {"max_turns": appworld_max_turns, "timeout_ms": appworld_timeout_ms}
            d_pareto = build_appworld_tasks(sp.d_pareto_ids, split="train", workspace_seed_dir=seed_dir / "pareto", **budget)
            d_stream = build_appworld_tasks(sp.d_stream_ids, split="train", workspace_seed_dir=seed_dir / "stream", **budget)
            val_tasks = build_appworld_tasks(sp.val_ids, split="dev", workspace_seed_dir=seed_dir / "val", **budget)
            test_tasks = build_appworld_tasks(sp.test_ids, split="test", workspace_seed_dir=seed_dir / "test", **budget)
            ev = AppWorldEvaluator(
                client=client,
                bridge=pool,
                executor_model=executor_model,
                collect_trajectories=True,
                max_concurrency=max_concurrency,
            )
            yield MockDomainSuite("appworld", ev, d_pareto, d_stream, val_tasks, test_tasks)
            return

        if domain == "dbbench":
            sp = partition_dbbench_splits(d_root, pareto_size=pareto_size or 96)
            bridge = DBBenchBridgeServer(mock=False, dbbench_root=d_root)
            bridge.start()
            stack.callback(bridge.close)
            d_pareto = build_dbbench_tasks(sp.d_pareto_ids, split="train", workspace_seed_dir=seed_dir / "pareto")
            d_stream = build_dbbench_tasks(sp.d_stream_ids, split="train", workspace_seed_dir=seed_dir / "stream")
            val_tasks = build_dbbench_tasks(sp.val_ids, split="dev", workspace_seed_dir=seed_dir / "val")
            test_tasks = build_dbbench_tasks(sp.test_ids, split="test", workspace_seed_dir=seed_dir / "test")
            ev = DBBenchEvaluator(
                client=client,
                bridge=bridge,
                executor_model=executor_model,
                collect_trajectories=True,
                max_concurrency=max_concurrency,
            )
            yield MockDomainSuite("dbbench", ev, d_pareto, d_stream, val_tasks, test_tasks)
            return

        sp = partition_swe_gym_splits(d_root, pareto_size=pareto_size or 48, group_isolation="auto")
        d_pareto, reg_p = build_swegym_tasks(
            sp.d_pareto_ids,
            split="train",
            workspace_seed_dir=seed_dir / "pareto",
            mock=False,
            swegym_root=d_root,
            repo_checkouts_root=repo_checkouts_root,
            backend=swegym_backend,
        )
        d_stream, reg_s = build_swegym_tasks(
            sp.d_stream_ids,
            split="train",
            workspace_seed_dir=seed_dir / "stream",
            mock=False,
            swegym_root=d_root,
            repo_checkouts_root=repo_checkouts_root,
            backend=swegym_backend,
        )
        val_tasks, reg_v = build_swegym_tasks(
            sp.val_ids,
            split="dev",
            workspace_seed_dir=seed_dir / "val",
            mock=False,
            swegym_root=d_root,
            repo_checkouts_root=repo_checkouts_root,
            backend=swegym_backend,
        )
        test_tasks, reg_t = build_swegym_tasks(
            sp.test_ids,
            split="test",
            workspace_seed_dir=seed_dir / "test",
            mock=False,
            swegym_root=d_root,
            repo_checkouts_root=repo_checkouts_root,
            backend=swegym_backend,
        )
        ev = SWEGymEvaluator(
            client=client,
            instance_registry={**reg_p, **reg_s, **reg_v, **reg_t},
            patches_dir=work_dir / "patches",
            executor_model=executor_model,
            collect_trajectories=True,
            max_concurrency=max_concurrency,
        )
        yield MockDomainSuite("swe_gym", ev, d_pareto, d_stream, val_tasks, test_tasks)


def _parse_csv_list(raw: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if not raw or not raw.strip():
        return default
    parts = tuple(x.strip() for x in raw.split(",") if x.strip())
    return parts or default


def _add_memory_search_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--enable-lily-memory",
        action="store_true",
        help="Enable Lily native C2/C3 MemoryBank ingestion, Dreaming consolidation, and leak-free runtime SearchPolicy.",
    )
    p.add_argument("--memory-bank", type=str, default=None, help="Explicit Lily MemoryBank ID (auto-generated if omitted).")
    p.add_argument(
        "--memory-selector",
        choices=[
            "all",
            "composite",
            "passed_only",
            "failed_only",
            "cross_round_contrast",
            "seed_contrast",
            "cross_harness_contrast",
        ],
        default="composite",
        help="Trajectory selector strategy for per-round MemoryBank ingestion.",
    )
    p.add_argument(
        "--memory-transforms",
        type=str,
        default="trajectory,episode,wiki,insight",
        help="Comma-separated Lily memory transforms (`trajectory,episode,wiki,insight`).",
    )
    p.add_argument(
        "--memory-episode-dimensions",
        type=str,
        default=None,
        help="Optional comma-separated Episode aggregation dimensions (`task,harness,round`). Defaults to `task,harness,round` in `stream_memory` mode.",
    )
    p.add_argument(
        "--memory-layers",
        type=str,
        default="episode,wiki,insight,external",
        help="Comma-separated Lily memory layers searched at runtime (`trajectory,episode,wiki,insight,external`).",
    )
    p.add_argument(
        "--no-dream-after-ingest",
        action="store_true",
        help="Disable Dreaming consolidation (`POST /api/memory/banks/:id/dream`) after each round's stream ingestion.",
    )
    p.add_argument(
        "--search-mode",
        choices=["none", "bm25", "vector", "hybrid"],
        default="hybrid",
        help="Internal C2/C3 memory retrieval mode.",
    )
    p.add_argument(
        "--domain-scope",
        choices=["same_domain", "same_domain_plus_insights", "cross_domain_only", "all"],
        default="same_domain",
        help="Domain scope for C2 (`same_domain`), hybrid C2+C3 (`same_domain_plus_insights`), or C3 (`cross_domain_only` / `all`) retrieval.",
    )
    p.add_argument(
        "--external-search-mode",
        choices=["none", "keyword", "analogical", "dual"],
        default=None,
        help="Optional external C3 search mode (`none`, `keyword`, `analogical`, `dual`).",
    )
    p.add_argument(
        "--assimilate-external",
        action="store_true",
        help="Assimilate retrieved external documents into the `external` layer of the active MemoryBank.",
    )
    p.add_argument("--search-top-k", type=int, default=4, help="Maximum retrieved memory items injected per query.")
    p.add_argument(
        "--expose-memory-dir",
        action="store_true",
        help="Expose a read-only `INDEX.md` + Markdown memory directory inside each session workspace.",
    )
    p.add_argument(
        "--no-memory-guided-proposer",
        action="store_true",
        help="Disable injecting consolidated MemoryBank promotion/offload/blind-spot signals into the Proposer.",
    )
    p.add_argument(
        "--memory-service-model",
        type=str,
        default=None,
        help="Optional Lily `provider/model-id` reference for LLM-backed Memory/Dream/Search transforms.",
    )


def _add_router_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--router-model",
        type=str,
        default=None,
        help="Optional comma-separated RouterModel IDs (default in real runs: 4-voter `copilot-api` ensemble).",
    )
    p.add_argument(
        "--router-base-url",
        type=str,
        default=None,
        help="Optional OpenAI-compatible baseUrl for custom `RouterModel` (default: `copilot-api` `http://127.0.0.1:4141/v1`).",
    )
    p.add_argument("--router-api-key", type=str, default=None)
    p.add_argument("--router-voters", type=int, default=4, help="Number of ensemble voters when using `copilot-api`")
    p.add_argument("--rule-based-router", action="store_true", help="Force deterministic rule-based router voter")
    p.add_argument(
        "--use-copilot-router",
        action="store_true",
        help="Force `copilot-api` multi-model router ensemble even in `--mock` mode",
    )


def _add_proposer_web_search_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--internal-memory-mode",
        choices=["none", "task_contrast", "in_domain_full", "cross_domain"],
        default=None,
        help="Internal longitudinal memory mode in stream_memory (`none`, `task_contrast`, `in_domain_full`, `cross_domain`).",
    )
    p.add_argument(
        "--cross-domain-index",
        action="append",
        type=Path,
        default=None,
        help="Repeatable path to cross-domain `summary_index.json` for `--internal-memory-mode cross_domain`.",
    )
    p.add_argument(
        "--proposer-web-search",
        nargs="?",
        const="dual",
        default=None,
        choices=["none", "content", "structure", "dual"],
        help="Enable two-layer proposer web evidence in stream_memory (content clues + structural patterns; defaults to dual when flag is passed).",
    )
    p.add_argument(
        "--proposer-web-search-provider",
        choices=["responses-web", "http-json", "mwmbl"],
        default=None,
        help="Search backend for proposer web evidence (default: copilot-api `responses-web`).",
    )
    p.add_argument(
        "--proposer-web-search-url",
        type=str,
        default=None,
        help="Optional override URL for proposer web search (default for `responses-web`: proposer `/v1/responses`).",
    )
    p.add_argument(
        "--proposer-web-search-model",
        type=str,
        default=None,
        help="Model for `responses-web` proposer search (default: `gpt-6.2-sol` / proposer model).",
    )
    p.add_argument(
        "--proposer-web-search-key-env",
        type=str,
        default=None,
        help="Optional env var name holding the bearer token for proposer web search.",
    )


def _resolve_proposer_web_key(env_name: str | None) -> str | None:
    if not env_name:
        return None
    val = os.environ.get(env_name)
    if not val:
        raise ValueError(f"Missing search key environment variable: {env_name}")
    return val


def _add_evolve_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--domain", choices=["appworld", "dbbench", "swe_gym"], default="appworld")
    p.add_argument("--layer-mode", choices=["H_base", "C0", "C1", "C0+C1", "C1-2", "C1-4"], default="C0+C1")
    p.add_argument(
        "--consolidation-mode",
        choices=["merge", "routed_pool", "stream_memory"],
        default=None,
        help=(
            "stream_memory runs cumulative LLM induction and gates a single incumbent (default for full-layer LLM evolution). "
            "`merge` (holdout-gated modular orthogonal merge with specialist fallback) or "
            "`routed_pool` (retain specialist sibling pool + decoupled `RouterModel` per-task routing)."
        ),
    )
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--dsh-summary", type=Path, help="DSH summarize JSON for the LLM proposer (aligned training task IDs and H0-based rounds)")
    p.add_argument("--proposals-per-round", type=int, default=4)
    p.add_argument("--max-pool-size", type=int, default=6, help="Max active specialists retained in `routed_pool` mode")
    p.add_argument("--runs-per-task", type=int, default=1, help="Trials per val/test task (`Pass@K` / `Avg@K`, e.g. 3)")
    p.add_argument("--pareto-size", type=int, default=0, help="0 uses domain default (60/96/48 on real data, 2 in --mock)")
    p.add_argument("--seed-bundle", type=Path, help="Start evolution from this exact Lily bundle directory")
    p.add_argument("--lily-url", type=str, default=None, help="Existing `lily serve` URL (auto-spawned if omitted)")
    p.add_argument("--lily-repo", type=Path, default=_default_lily_repo())
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=None, help="Benchmark root directory for real execution")
    p.add_argument("--appworld-root", type=Path, help="Installed AppWorld data root if separate from the split files")
    p.add_argument("--appworld-max-turns", type=int, default=22)
    p.add_argument("--appworld-timeout-ms", type=int, default=120_000)
    p.add_argument("--external-search-url", help="Lily-compatible HTTP JSON search endpoint for C1-4")
    p.add_argument("--external-search-model", help="Use web_search at a Responses URL with this model")
    p.add_argument("--external-search-key-env", help="Name of environment variable containing the search bearer token")
    p.add_argument("--repo-checkouts-root", type=Path, default=None)
    p.add_argument("--swegym-backend", choices=["local", "docker"], default="local")
    p.add_argument(
        "--executor-model",
        type=str,
        default=None,
        help="Runtime-specified ExecutorModel id passed to Lily sessions (required unless `--mock`).",
    )
    p.add_argument("--executor-base-url", type=str, default=None, help="Optional OpenAI-compatible baseUrl for ExecutorModel")
    p.add_argument("--executor-api-key", type=str, default=None, help="Optional API key for ExecutorModel")
    p.add_argument("--mock", action="store_true", help="Run self-contained mock backend + simulated agent against real lily serve.")
    p.add_argument(
        "--proposer-base-url",
        type=str,
        default="",
        help="Optional override URL for `copilot-api` (default: auto `http://127.0.0.1:4141/v1`)",
    )
    p.add_argument("--proposer-api-key", type=str, default=None)
    p.add_argument(
        "--proposer-model",
        type=str,
        default=FIXED_PROPOSAL_MODEL,
        help=f"Hardcoded to `{FIXED_PROPOSAL_MODEL}` on `copilot-api` (`http://127.0.0.1:4141/v1`)",
    )
    p.add_argument("--rule-based-proposer", action="store_true", help="Use offline heuristic proposer (smoke tests only)")
    p.add_argument("--use-copilot-proposer", action="store_true", help="Force `gpt-6.2-sol` `copilot-api` proposer even in `--mock` mode")
    _add_router_flags(p)
    _add_memory_search_flags(p)
    _add_proposer_web_search_flags(p)
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument(
        "--inline-distill",
        action="store_true",
        help="Also run C2/C3 distillation inline during C0/C1 evolution (disabled by default; prefer `dual-evo distill` post-hoc).",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dual-evo", description="DualEvo C0/C1 harness evolution (`merge` / `routed_pool`) & post-hoc distillation.")
    sub = p.add_subparsers(dest="command")

    recall = sub.add_parser("recall-trajectories", help="Query the full trajectory memory bank as JSONL.")
    recall.add_argument("--bank", type=Path, required=True)
    for flag in ("task-id", "harness-id", "candidate-id", "run-id"):
        recall.add_argument("--" + flag)
    recall.add_argument("--round-id", type=int)
    recall.add_argument("--phase", choices=["stream", "pareto", "val", "test"])
    recall.add_argument("--outcome", choices=["success", "failure"])
    recall.add_argument("--full", action="store_true", help="Include the complete archived record.")
    ingest = sub.add_parser("import-trajectories", help="Backfill existing DualEvo JSONL sweeps into the bank.")
    ingest.add_argument("--bank", type=Path, required=True)
    ingest.add_argument("archives", type=Path, nargs="+")

    dsh = sub.add_parser("evolve-dsh", help="Propose and evaluate native DSH harness edits from training evidence.")
    dsh.add_argument("--dsh-repo", type=Path, default=default_dsh_complex_repo(),
                     help="dsh_complex checkout (default: DSH_COMPLEX_REPO or sibling harness_v/dsh_complex)")
    dsh.add_argument("--dsh-tasks", type=Path, required=True, help="JSON manifest with domain, stream and pareto tasks")
    dsh.add_argument("--seed-bundle", type=Path, help="Native seed directory (default: examples/h0)")
    dsh.add_argument("--executor-patch", type=Path, help="Native DSH model/config patch")
    dsh.add_argument("--executor-no-search", action="store_true",
                     help="Alias for --executor-retrieval-mode offline")
    dsh.add_argument("--executor-retrieval-mode", choices=("offline", "internal", "dual"))
    dsh.add_argument("--executor-retrieval-snapshot", type=Path, help="SQLite artifact created by freeze-retrieval")
    dsh.add_argument("--executor-search-url", help="Executor HTTP JSON search endpoint for dual retrieval")
    dsh.add_argument("--executor-serving-metadata", type=Path,
                     help="JSON with operator-declared checkpoint_revision, enable_thinking, temperature, context_window, external_corpus_id")
    dsh.add_argument("--grader", type=Path, help="External executable grader (default: exact final answer)")
    dsh.add_argument("--proposer-base-url")
    dsh.add_argument("--proposer-model", default="gpt-6.2-sol")
    dsh.add_argument("--proposer-api-key", default=os.environ.get("DSH_PROPOSER_API_KEY"))
    dsh.add_argument("--output-dir", type=Path, required=True)
    dsh.add_argument("--rounds", type=int, default=2)
    dsh.add_argument("--proposals-per-round", type=int, default=6)
    dsh.add_argument("--concurrency", type=int, default=1, help="Concurrent native DSH task executions per sweep")
    dsh.add_argument("--timeout", type=int, default=180, help="Native execution/grader timeout in seconds")
    add_ablation_flag(dsh)
    priors = dsh.add_mutually_exclusive_group()
    priors.add_argument("--general-c5", action="store_const", const=GENERAL_C5_PATH,
                        dest="proposer_expert_prior", help="Supply the bundled general proposal principles.")
    priors.add_argument("--proposer-expert-prior", type=Path, metavar="FILE",
                        help="UTF-8 text to append to native DSH planning and edit system prompts (C5).")
    dsh.add_argument("--pareto-feedback", action=argparse.BooleanOptionalAction, default=None,
                     help="Use completed D_pareto comparisons as development feedback in full C3 modes.")
    dsh.add_argument("--evolution-wiki", action=argparse.BooleanOptionalAction, default=None,
                     help="Enable C4 task, model, harness and intervention knowledge together, including proposal routing.")
    dsh.add_argument("--proposal-budget", type=int, help="Approximate input token budget per native proposal (default 48000, or DSH_PROPOSAL_BUDGET)")
    _add_proposer_web_search_flags(dsh)

    p_evo = sub.add_parser("evolve", help="Run C0/C1 evolution (`merge` or `routed_pool`) and archive raw trajectories.")
    _add_evolve_flags(p_evo)

    p_reroute = sub.add_parser(
        "reroute",
        help="Zero-re-evolution evaluation of a saved `routed_pool` manifest (`<run_dir>/pool`) with any `RouterModel`.",
    )
    p_reroute.add_argument("--pool-dir", type=Path, required=True, help="Path to `<run_output_dir>/pool` or `pool_manifest.json`")
    p_reroute.add_argument("--domain", choices=["appworld", "dbbench", "swe_gym"], default="appworld")
    p_reroute.add_argument("--layer-mode", choices=["C0", "C1", "C0+C1"], default="C0+C1")
    p_reroute.add_argument("--runs-per-task", type=int, default=1)
    p_reroute.add_argument("--pareto-size", type=int, default=0)
    p_reroute.add_argument("--lily-url", type=str, default=None)
    p_reroute.add_argument("--lily-repo", type=Path, default=_default_lily_repo())
    p_reroute.add_argument("--output-dir", type=Path, required=True)
    p_reroute.add_argument("--data-root", type=Path, default=None)
    p_reroute.add_argument("--repo-checkouts-root", type=Path, default=None)
    p_reroute.add_argument("--swegym-backend", choices=["local", "docker"], default="local")
    p_reroute.add_argument("--executor-model", type=str, default=None)
    p_reroute.add_argument("--executor-base-url", type=str, default=None)
    p_reroute.add_argument("--executor-api-key", type=str, default=None)
    p_reroute.add_argument("--mock", action="store_true")
    p_reroute.add_argument("--concurrency", type=int, default=2)
    _add_router_flags(p_reroute)
    _add_memory_search_flags(p_reroute)

    p_distill = sub.add_parser(
        "distill",
        help="Post-hoc offline C2/C3 database construction from archived `trajectories/` JSONL files.",
    )
    p_distill.add_argument(
        "--trajectories-dir",
        type=Path,
        required=True,
        help="Path to `<run_output_dir>/trajectories` (or `<run_output_dir>`).",
    )
    p_distill.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Target directory to write `skills_kb.{json,jsonl}` and `experience_bank.{json,jsonl}`.",
    )
    p_distill.add_argument(
        "--no-round-snapshots",
        action="store_true",
        help="Skip writing `round_XX/` snapshot subdirectories.",
    )

    p_splits = sub.add_parser("inspect-splits", help="Verify group-disjoint D_pareto / D_stream splits on benchmark data.")
    p_splits.add_argument("--domain", choices=["appworld", "dbbench", "swe_gym"], required=True)
    p_splits.add_argument("--data-root", type=Path, required=True)
    p_splits.add_argument("--pareto-size", type=int, default=0)
    return p


def run_mock_domain(
    *,
    domain: str,
    layer_mode: str,
    consolidation_mode: str = "merge",
    rounds: int = 2,
    proposals_per_round: int = 4,
    max_pool_size: int = 6,
    runs_per_task: int = 1,
    pareto_size: int = 0,
    seed_bundle: Path | None = None,
    lily_repo: Path = _default_lily_repo(),
    output_dir: Path,
    concurrency: int = 2,
    proposer_base_url: str = "",
    proposer_api_key: str | None = None,
    proposer_model: str = FIXED_PROPOSAL_MODEL,
    use_copilot_proposer: bool = False,
    dsh_summary: Path | None = None,
    router_models: list[str] | None = None,
    router_base_url: str | None = None,
    router_api_key: str | None = None,
    router_voters: int = 4,
    use_copilot_router: bool = False,
    rule_based_router: bool = False,
    enable_inline_distillation: bool = False,
    enable_lily_memory: bool = False,
    memory_bank_id: str | None = None,
    memory_selector: str = "composite",
    memory_transforms: tuple[str, ...] = ("trajectory", "episode", "wiki", "insight"),
    memory_episode_dimensions: tuple[str, ...] | None = None,
    memory_layers: tuple[str, ...] = ("episode", "wiki", "insight", "external"),
    dream_after_ingest: bool = True,
    search_mode: str = "hybrid",
    domain_scope: str = "same_domain",
    external_search_mode: str | None = None,
    assimilate_external: bool = False,
    search_top_k: int = 4,
    expose_memory_readonly_dir: bool = False,
    memory_guided_proposer: bool = True,
    memory_service_model: str | None = None,
    internal_memory_mode: str | None = None,
    cross_domain_indexes: list[Path] | None = None,
    proposer_web_search: str | None = None,
    proposer_web_search_provider: str | None = None,
    proposer_web_search_url: str | None = None,
    proposer_web_search_model: str | None = None,
    proposer_web_search_api_key: str | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    eff_pareto = pareto_size if pareto_size > 0 else 2
    with tempfile.TemporaryDirectory(prefix=f"dualevo_{domain}_") as tmp:
        tmp_path = Path(tmp)
        with SimulatedMultiBenchmarkAgentServer() as sim_llm:
            proposer = (
                OpenAICompatibleClusterProposer(
                    dsh_summary=dsh_summary,
                    base_url=proposer_base_url or None,
                    api_key=proposer_api_key,
                    model=FIXED_PROPOSAL_MODEL,
                )
                if (use_copilot_proposer or bool(proposer_base_url))
                else RuleBasedClusterProposer()
            )
            mock_lily_cfg = sim_llm.lily_config()
            if memory_service_model and hasattr(proposer, "base_url"):
                sparts = memory_service_model.split("/", 1)
                if len(sparts) == 2 and sparts[0] not in mock_lily_cfg.get("providers", {}):
                    mock_lily_cfg = dict(mock_lily_cfg)
                    mock_lily_cfg["providers"] = dict(mock_lily_cfg.get("providers", {}))
                    mock_lily_cfg["providers"][sparts[0]] = {
                        "api": "openai-completions",
                        "baseUrl": proposer.base_url,
                        "apiKey": getattr(proposer, "api_key", None) or "copilot",
                        "models": [{"id": sparts[1]}],
                    }
            with LilyServerProcess(
                lily_repo,
                lily_home=tmp_path / "lily_home",
                config=mock_lily_cfg,
            ) as client:
                router = None
                router_info = None
                if consolidation_mode == "routed_pool":
                    use_rule_router = rule_based_router or (
                        not use_copilot_router and not router_base_url and not router_models
                    )
                    router, router_info = build_dualevo_router(
                        rule_based_only=use_rule_router,
                        router_models=router_models,
                        router_base_url=router_base_url,
                        router_api_key=router_api_key,
                        desired_voters=router_voters,
                    )
                seed_draft = seed_bundle or BundleDraft(model_hint=sim_llm.lily_model_ref)
                with open_mock_domain_suite(
                    domain=domain,
                    client=client,
                    work_dir=tmp_path / f"{domain}_work",
                    executor_model=sim_llm.lily_model_ref,
                    pareto_size=eff_pareto,
                    max_concurrency=concurrency,
                ) as suite:
                    engine = DualEvoEngine(
                        client=client,
                        evaluator=suite.evaluator,
                        output_dir=output_dir,
                        proposer=proposer,
                        router=router,
                        router_info=router_info,
                    )
                    report = engine.run(
                        config=DualEvoConfig(
                            domain=domain,
                            layer_mode=layer_mode,  # type: ignore[arg-type]
                            consolidation_mode=consolidation_mode,  # type: ignore[arg-type]
                            rounds=rounds,
                            proposals_per_round=proposals_per_round,
                            max_pareto_evals_per_round=proposals_per_round,
                            max_pool_size=max_pool_size,
                            runs_per_task=runs_per_task,
                            stream_concurrency=concurrency,
                            pareto_concurrency=concurrency,
                            persist_trajectories=True,
                            enable_inline_distillation=enable_inline_distillation,
                            enable_lily_memory=enable_lily_memory,
                            memory_bank_id=memory_bank_id,
                            memory_selector=memory_selector,
                            memory_transforms=memory_transforms,
                            memory_episode_dimensions=memory_episode_dimensions,
                            memory_layers=memory_layers,
                            dream_after_ingest=dream_after_ingest,
                            search_mode=search_mode,
                            domain_scope=domain_scope,
                            external_search_mode=external_search_mode,
                            assimilate_external=assimilate_external,
                            search_top_k=search_top_k,
                            expose_memory_readonly_dir=expose_memory_readonly_dir,
                            memory_guided_proposer=memory_guided_proposer,
                            memory_service_model=memory_service_model,
                            internal_memory_mode=internal_memory_mode,
                            cross_domain_indexes=cross_domain_indexes,
                            proposer_web_search=proposer_web_search,
                            proposer_web_search_provider=proposer_web_search_provider,
                            proposer_web_search_url=proposer_web_search_url,
                            proposer_web_search_model=proposer_web_search_model,
                            proposer_web_search_api_key=proposer_web_search_api_key,
                        ),
                        seed_draft=seed_draft,
                        d_pareto=suite.d_pareto,
                        d_stream=suite.d_stream,
                        val_tasks=suite.val_tasks,
                        test_tasks=suite.test_tasks,
                    )
                    return report.to_dict()


def run_real_domain(args: argparse.Namespace) -> dict[str, Any]:
    if args.external_search_model and not args.external_search_url:
        raise ValueError("--external-search-model requires --external-search-url")
    if args.layer_mode in {"C1-2", "C1-4"} and not args.seed_bundle:
        raise SystemExit("Select the same frozen H0 directory with --seed-bundle for both AppWorld arms.")
    if not args.executor_model:
        raise SystemExit(
            "ERROR: `--executor-model` is required at runtime (never hardcoded; pass e.g. `--executor-model openai/Qwen3.5-4B`)."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    proposer = (
        RuleBasedClusterProposer()
        if args.rule_based_proposer
        else OpenAICompatibleClusterProposer(
            dsh_summary=args.dsh_summary,
            base_url=args.proposer_base_url or None,
            api_key=args.proposer_api_key,
            model=FIXED_PROPOSAL_MODEL,
        )
    )
    router = None
    router_info = None
    if args.consolidation_mode == "routed_pool":
        router, router_info = build_dualevo_router(
            rule_based_only=bool(args.rule_based_router),
            router_models=_parse_router_models(args.router_model),
            router_base_url=args.router_base_url,
            router_api_key=args.router_api_key,
            desired_voters=args.router_voters,
        )

    with ExitStack() as stack:
        tmp_path = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=f"dualevo_real_{args.domain}_")))
        if args.lily_url:
            client = LilyClient(args.lily_url)
            if args.external_search_url:
                raise ValueError("Configure search.external in the existing Lily server configuration")
        else:
            lily_cfg = _build_lily_provider_config(
                args.executor_model,
                args.executor_base_url,
                args.executor_api_key,
                service_model=args.memory_service_model,
                service_base_url=getattr(proposer, "base_url", None),
                service_api_key=getattr(proposer, "api_key", None),
            )
            if args.external_search_url:
                lily_cfg = dict(lily_cfg or {})
                external = {"provider": "http-json", "endpoint": args.external_search_url}
                if args.external_search_model:
                    external.update(provider="responses-web", model=args.external_search_model)
                if args.external_search_key_env:
                    if not os.environ.get(args.external_search_key_env):
                        raise ValueError(f"Missing search key environment variable: {args.external_search_key_env}")
                    external["apiKeyEnv"] = args.external_search_key_env
                lily_cfg["search"] = {"external": external}
            elif args.layer_mode == "C1-4" or (
                args.external_search_mode and args.external_search_mode != "none"
            ):
                lily_cfg = dict(lily_cfg or {})
                lily_cfg["search"] = {"external": {"provider": "mwmbl"}}
            lily_proc = LilyServerProcess(
                args.lily_repo,
                lily_home=tmp_path / "lily_home",
                config=lily_cfg,
            )
            client = lily_proc.start()
            stack.callback(lily_proc.stop)

        suite = stack.enter_context(
            open_real_domain_suite(
                domain=args.domain,
                data_root=args.data_root,
                client=client,
                work_dir=tmp_path / f"{args.domain}_work",
                executor_model=args.executor_model,
                pareto_size=args.pareto_size,
                max_concurrency=args.concurrency,
                repo_checkouts_root=args.repo_checkouts_root,
                swegym_backend=args.swegym_backend,
                appworld_root=args.appworld_root,
                appworld_max_turns=args.appworld_max_turns,
                appworld_timeout_ms=args.appworld_timeout_ms,
            )
        )
        seed_draft = args.seed_bundle or BundleDraft(model_hint=args.executor_model)
        engine = DualEvoEngine(
            client=client,
            evaluator=suite.evaluator,
            output_dir=args.output_dir,
            proposer=proposer,
            router=router,
            router_info=router_info,
        )
        report = engine.run(
            config=DualEvoConfig(
                domain=args.domain,
                layer_mode=args.layer_mode,
                consolidation_mode=args.consolidation_mode,
                rounds=args.rounds,
                proposals_per_round=args.proposals_per_round,
                max_pareto_evals_per_round=args.proposals_per_round,
                max_pool_size=args.max_pool_size,
                runs_per_task=args.runs_per_task,
                stream_concurrency=args.concurrency,
                pareto_concurrency=args.concurrency,
                persist_trajectories=True,
                enable_inline_distillation=args.inline_distill,
                external_search=args.layer_mode == "C1-4",
                enable_lily_memory=bool(args.enable_lily_memory),
                memory_bank_id=args.memory_bank,
                memory_selector=args.memory_selector,
                memory_transforms=_parse_csv_list(args.memory_transforms, ("trajectory", "episode", "wiki", "insight")),
                memory_episode_dimensions=(
                    _parse_csv_list(args.memory_episode_dimensions, ("task", "harness", "round"))
                    if args.memory_episode_dimensions
                    else None
                ),
                memory_layers=_parse_csv_list(args.memory_layers, ("episode", "wiki", "insight", "external")),
                dream_after_ingest=not bool(args.no_dream_after_ingest),
                search_mode=args.search_mode,
                domain_scope=args.domain_scope,
                external_search_mode=args.external_search_mode,
                assimilate_external=bool(args.assimilate_external),
                search_top_k=args.search_top_k,
                expose_memory_readonly_dir=bool(args.expose_memory_dir),
                memory_guided_proposer=not bool(args.no_memory_guided_proposer),
                memory_service_model=args.memory_service_model,
                internal_memory_mode=args.internal_memory_mode,
                cross_domain_indexes=args.cross_domain_index,
                proposer_web_search=args.proposer_web_search,
                proposer_web_search_provider=args.proposer_web_search_provider,
                proposer_web_search_url=args.proposer_web_search_url,
                proposer_web_search_model=args.proposer_web_search_model,
                proposer_web_search_api_key=_resolve_proposer_web_key(args.proposer_web_search_key_env),
            ),
            seed_draft=seed_draft,
            d_pareto=suite.d_pareto,
            d_stream=suite.d_stream,
            val_tasks=suite.val_tasks,
            test_tasks=suite.test_tasks,
        )
        return report.to_dict()


def run_reroute_command(args: argparse.Namespace) -> dict[str, Any]:
    use_rule = bool(args.rule_based_router) or (
        args.mock and not args.use_copilot_router and not args.router_base_url and not args.router_model
    )
    router, router_info = build_dualevo_router(
        rule_based_only=use_rule,
        router_models=_parse_router_models(args.router_model),
        router_base_url=args.router_base_url,
        router_api_key=args.router_api_key,
        desired_voters=args.router_voters,
    )
    reroute_search_policy: dict[str, Any] | None = None
    if args.enable_lily_memory or args.memory_bank:
        reroute_search_policy = {
            "enabled": True,
            "bankId": args.memory_bank or f"{args.domain}-stream",
            "layers": list(_parse_csv_list(args.memory_layers, ("episode", "wiki", "insight", "external"))),
            "internalMode": args.search_mode,
            "domainScope": args.domain_scope,
            "externalMode": args.external_search_mode or ("dual" if args.layer_mode == "C1-4" else "none"),
            "assimilateExternal": bool(args.assimilate_external),
            "triggers": ["on_run_start", "on_tool_error"],
            "topK": max(1, int(args.search_top_k)),
            "domain": args.domain,
            "exposeReadOnlyDir": bool(args.expose_memory_dir),
        }

    if args.mock:
        with tempfile.TemporaryDirectory(prefix=f"dualevo_reroute_{args.domain}_") as tmp:
            tmp_path = Path(tmp)
            with SimulatedMultiBenchmarkAgentServer() as sim_llm:
                with LilyServerProcess(
                    args.lily_repo,
                    lily_home=tmp_path / "lily_home",
                    config=sim_llm.lily_config(),
                ) as client:
                    with open_mock_domain_suite(
                        domain=args.domain,
                        client=client,
                        work_dir=tmp_path / f"{args.domain}_work",
                        executor_model=sim_llm.lily_model_ref,
                        pareto_size=args.pareto_size or 2,
                        max_concurrency=args.concurrency,
                    ) as suite:
                        return evaluate_saved_pool_with_router(
                            pool_dir=args.pool_dir,
                            client=client,
                            evaluator=suite.evaluator,
                            router=router,
                            router_info=router_info,
                            val_tasks=suite.val_tasks,
                            test_tasks=suite.test_tasks,
                            layer_mode=args.layer_mode,
                            concurrency=args.concurrency,
                            runs_per_task=args.runs_per_task,
                            output_dir=args.output_dir,
                            search_policy=reroute_search_policy,
                        )

    if not args.executor_model:
        raise SystemExit("ERROR: `--executor-model` is required for real `reroute` runs (or pass `--mock`).")
    with ExitStack() as stack:
        tmp_path = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=f"dualevo_reroute_real_{args.domain}_")))
        if args.lily_url:
            client = LilyClient(args.lily_url)
        else:
            lily_proc = LilyServerProcess(
                args.lily_repo,
                lily_home=tmp_path / "lily_home",
                config=_build_lily_provider_config(args.executor_model, args.executor_base_url, args.executor_api_key),
            )
            client = lily_proc.start()
            stack.callback(lily_proc.stop)

        suite = stack.enter_context(
            open_real_domain_suite(
                domain=args.domain,
                data_root=args.data_root,
                client=client,
                work_dir=tmp_path / f"{args.domain}_work",
                executor_model=args.executor_model,
                pareto_size=args.pareto_size,
                max_concurrency=args.concurrency,
                repo_checkouts_root=args.repo_checkouts_root,
                swegym_backend=args.swegym_backend,
            )
        )
        return evaluate_saved_pool_with_router(
            pool_dir=args.pool_dir,
            client=client,
            evaluator=suite.evaluator,
            router=router,
            router_info=router_info,
            val_tasks=suite.val_tasks,
            test_tasks=suite.test_tasks,
            layer_mode=args.layer_mode,
            concurrency=args.concurrency,
            runs_per_task=args.runs_per_task,
            output_dir=args.output_dir,
            search_policy=reroute_search_policy,
        )


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Backward compatibility: if invoked directly with `--domain` / `--output-dir` without a subcommand, route to `evolve`
    if raw_argv and raw_argv[0].startswith("-") and raw_argv[0] not in {"-h", "--help"}:
        raw_argv = ["evolve"] + raw_argv

    args = build_parser().parse_args(raw_argv)

    if args.command == "evolve-dsh":
        from dual_evo.dsh_backend import evolve
        result = evolve(args)
        print(json.dumps({"final_revision": result["final_revision"], "trajectory_bank": result["trajectory_bank"]}))
        return 0

    if args.command == "recall-trajectories":
        from dual_evo.trajectory_bank import recall
        for row in recall(args.bank, task_id=args.task_id, round_id=args.round_id, harness_id=args.harness_id,
                          candidate_id=args.candidate_id, run_id=args.run_id, phase=args.phase,
                          outcome=args.outcome, full=args.full):
            print(json.dumps(row, ensure_ascii=False))
        return 0
    if args.command == "import-trajectories":
        from dual_evo.trajectory_bank import ingest_archive
        for archive in args.archives:
            print(json.dumps({"archive": str(archive), "rows_read": ingest_archive(args.bank, archive)}))
        return 0

    if args.command == "distill":
        out = distill_from_trajectory_dir(
            args.trajectories_dir,
            args.output_dir,
            save_round_snapshots=not args.no_round_snapshots,
        )
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.command == "inspect-splits":
        if args.domain == "appworld":
            sp = partition_appworld_splits(args.data_root, pareto_size=args.pareto_size or 60)
        elif args.domain == "swe_gym":
            sp = partition_swe_gym_splits(args.data_root, pareto_size=args.pareto_size or 48, group_isolation="auto")
        else:
            sp = partition_dbbench_splits(args.data_root, pareto_size=args.pareto_size or 96)
        print(json.dumps(sp.to_metadata_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "reroute":
        out = run_reroute_command(args)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.command == "evolve":
        llm = not args.rule_based_proposer and (not args.mock or args.use_copilot_proposer or args.proposer_base_url)
        if args.consolidation_mode is None:
            args.consolidation_mode = "stream_memory" if llm and args.layer_mode == "C0+C1" else "merge"
        if args.consolidation_mode == "stream_memory" and not llm:
            raise SystemExit("stream_memory requires an LLM proposer; use --use-copilot-proposer for a mock benchmark")
        if args.dsh_summary and (args.rule_based_proposer or (args.mock and not (args.use_copilot_proposer or args.proposer_base_url))):
            raise SystemExit("--dsh-summary requires an LLM proposer (use --use-copilot-proposer with --mock)")
        if args.mock:
            summary = run_mock_domain(
                domain=args.domain,
                layer_mode=args.layer_mode,
                consolidation_mode=args.consolidation_mode,
                rounds=args.rounds,
                proposals_per_round=args.proposals_per_round,
                max_pool_size=args.max_pool_size,
                runs_per_task=args.runs_per_task,
                pareto_size=args.pareto_size,
                lily_repo=args.lily_repo,
                seed_bundle=args.seed_bundle,
                output_dir=args.output_dir,
                concurrency=args.concurrency,
                proposer_base_url=args.proposer_base_url,
                proposer_api_key=args.proposer_api_key,
                proposer_model=FIXED_PROPOSAL_MODEL,
                use_copilot_proposer=args.use_copilot_proposer,
                dsh_summary=args.dsh_summary,
                router_models=_parse_router_models(args.router_model),
                router_base_url=args.router_base_url,
                router_api_key=args.router_api_key,
                router_voters=args.router_voters,
                use_copilot_router=args.use_copilot_router,
                rule_based_router=args.rule_based_router,
                enable_inline_distillation=args.inline_distill,
                enable_lily_memory=bool(args.enable_lily_memory),
                memory_bank_id=args.memory_bank,
                memory_selector=args.memory_selector,
                memory_transforms=_parse_csv_list(args.memory_transforms, ("trajectory", "episode", "wiki", "insight")),
                memory_episode_dimensions=(
                    _parse_csv_list(args.memory_episode_dimensions, ("task", "harness", "round"))
                    if args.memory_episode_dimensions
                    else None
                ),
                memory_layers=_parse_csv_list(args.memory_layers, ("episode", "wiki", "insight", "external")),
                dream_after_ingest=not bool(args.no_dream_after_ingest),
                search_mode=args.search_mode,
                domain_scope=args.domain_scope,
                external_search_mode=args.external_search_mode,
                assimilate_external=bool(args.assimilate_external),
                search_top_k=args.search_top_k,
                expose_memory_readonly_dir=bool(args.expose_memory_dir),
                memory_guided_proposer=not bool(args.no_memory_guided_proposer),
                memory_service_model=args.memory_service_model,
                internal_memory_mode=args.internal_memory_mode,
                cross_domain_indexes=args.cross_domain_index,
                proposer_web_search=args.proposer_web_search,
                proposer_web_search_provider=args.proposer_web_search_provider,
                proposer_web_search_url=args.proposer_web_search_url,
                proposer_web_search_model=args.proposer_web_search_model,
                proposer_web_search_api_key=_resolve_proposer_web_key(args.proposer_web_search_key_env),
            )
        else:
            summary = run_real_domain(args)

        print(
            json.dumps(
                {
                    "domain": summary["domain"],
                    "layer_mode": summary["layer_mode"],
                    "consolidation_mode": summary["consolidation_mode"],
                    "proposer_model": FIXED_PROPOSAL_MODEL
                    if not args.mock
                    else ("gpt-6.2-sol" if args.use_copilot_proposer else "rule_based_mock"),
                    "router_info": summary.get("router_info"),
                    "executor_model": args.executor_model if not args.mock else "simulated_agent",
                    "seed_pareto_pass_rate": summary["seed_pareto"]["pass_rate"],
                    "final_pareto_pass_rate": summary["final_pareto"]["pass_rate"],
                    "final_val_pass_rate": summary["final_val"]["pass_rate"] if summary["final_val"] else None,
                    "final_test_pass_rate": summary["final_test"]["pass_rate"] if summary["final_test"] else None,
                    "pool_summary": summary.get("pool_summary"),
                    "memory_summary": summary.get("memory_summary"),
                    "trajectory_archive": summary["trajectory_archive"],
                    "distilled_artifacts": summary["distilled_artifacts"],
                },
                indent=2,
            )
        )
        return 0

    build_parser().print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
