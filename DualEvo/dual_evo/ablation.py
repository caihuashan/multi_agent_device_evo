"""Shared native DSH ablations for the CLI and benchmark adapters."""
import json
import os
from pathlib import Path

from .expert_prior import GENERAL_C5_PATH


BASE_ARMS = ("C3", "C3+C4", "C3+C4+C5")
ROUTES = {
    "C3+C4+R1": ("R1",), "C3+C4+R2": ("R2",), "C3+C4+R3": ("R3",),
    "C3+C4+R": ("R1", "R2", "R3"), "C3+C4+R+C5": ("R1", "R2", "R3"),
}
ARMS = (*BASE_ARMS, *ROUTES)


def normalize_arm(value):
    arm = "".join(value.split()).upper()
    if arm not in ARMS:
        raise ValueError("Expected one of " + ", ".join(ARMS))
    return arm


def add_ablation_flag(parser):
    parser.add_argument("--ablation", type=normalize_arm, choices=ARMS,
                        help="Full C3 with optional C4, fixed proposal retrieval and general C5. Execution stays offline.")
    parser.add_argument("--c4-interpretation", choices=("on", "off"),
                        help="Add optional K2-K4 hypotheses alongside measurements (default on with C4).")
    parser.add_argument("--retrieval-source", action="append", type=Path, metavar="ROUND_JSON",
                        help="Frozen C4 training snapshot from another domain for R1. Repeat for multiple sources.")
    parser.add_argument("--r1-kinds", metavar="K1,K2,K3,K4",
                        help="Comma-separated R1 source views. Default is all four.")
    parser.add_argument("--retrieval-search-provider", choices=("http-json", "mwmbl", "responses-web"),
                        help="Independent search backend for R2/R3. URL alone selects http-json.")
    parser.add_argument("--retrieval-search-url", help="Dedicated search endpoint, never the implicit proposer.")
    parser.add_argument("--retrieval-search-model", help="Model at a dedicated Responses search endpoint.")
    parser.add_argument("--retrieval-search-key-env", help="Environment variable holding the search bearer token.")


def retrieval_options(args, arm, saved=None):
    """Forward only explicit search options. dsh_complex handles credentials and environment defaults."""
    kinds = getattr(args, "r1_kinds", None)
    search = {k: getattr(args, "retrieval_search_" + k) for k in ("provider", "url", "model", "key_env")
              if getattr(args, "retrieval_search_" + k, None) is not None}
    routes = ROUTES.get(arm, ())
    if kinds is not None and "R1" not in routes:
        raise ValueError("--r1-kinds requires R1")
    if search and not set(routes) & {"R2", "R3"}:
        raise ValueError("--retrieval-search-* requires R2 or R3")
    if "R1" in routes and kinds is None and not os.environ.get("DSH_R1_KINDS"):
        kinds = (saved or {}).get("r1_kinds")
    return dict(r1_kinds=kinds, retrieval_search=search or None)


def select_arm(requested=None, saved=None):
    value = requested or os.environ.get("DSH_ABLATION") or saved
    arm = normalize_arm(value) if value else None
    if saved and arm != saved:
        raise ValueError(f"Experiment already uses {saved}. Choose a separate output directory for {arm}.")
    return arm


def source_paths(arm, paths=None, saved=None):
    if "R1" in ROUTES.get(arm, ()) and paths is None:
        paths = saved or json.loads(os.environ.get("DSH_RETRIEVAL_SOURCES", "[]"))
    if paths and not isinstance(paths, (tuple, list)):
        raise ValueError("DSH_RETRIEVAL_SOURCES must be a JSON array of paths")
    if bool(paths) != ("R1" in ROUTES.get(arm, ())):
        raise ValueError("Supply --retrieval-source only and always for arms that include R1")
    return [str(Path(p).expanduser().resolve(strict=True)) for p in paths or []]


def memory_options(arm, **settings):
    """Explicit presets take precedence over ambient low-level environment variables."""
    if not arm:
        return settings
    arm = normalize_arm(arm)
    preset = dict(internal_memory_mode="in_domain_full", pareto_feedback=True,
                  evolution_wiki=arm != "C3", cross_domain_indexes=[], web_search_mode="none",
                  retrieval_routes=ROUTES.get(arm, ()),
                  expert_prior_path=GENERAL_C5_PATH if arm.endswith("+C5") else None)
    for key, value in preset.items():
        if settings.get(key) is not None and settings[key] != value:
            raise ValueError(f"{key} conflicts with --ablation {arm}")
    return {**settings, **preset}
