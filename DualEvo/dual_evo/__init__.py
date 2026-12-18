"""DualEvo: Full-Stream C0/C1 Evolution (`merge` & `routed_pool` consolidation modes) & Post-Hoc C2/C3 Distillation."""

from dual_evo.copilot_proxy import (
    COPILOT_DEFAULT_BASE_URL,
    DEFAULT_COPILOT_ROUTER_MODELS,
    FIXED_PROPOSAL_MODEL,
    CopilotProxyEndpoint,
    resolve_copilot_proxy,
)
from dual_evo.distiller import KnowledgeAndSkillDistiller, distill_from_trajectory_dir
from dual_evo.engine import (
    DualEvoConfig,
    DualEvoEngine,
    DualEvoRunReport,
    evaluate_saved_pool_with_router,
)
from dual_evo.lily_client import LilyClient, LilyServerProcess
from dual_evo.longitudinal import LongitudinalTracker, classify_orthogonal_archetype
from dual_evo.merge import compose_c0_c1_bundles, merge_orthogonal_entries
from dual_evo.pareto import MonotonicHoldoutGate
from dual_evo.prescreener import CounterfactualPrescreener
from dual_evo.proposer import OpenAICompatibleClusterProposer, RuleBasedClusterProposer
from dual_evo.router_pool import (
    DualEvoSiblingPool,
    HarnessBehaviorProfile,
    HarnessBehaviorProfiler,
    OpenAICompatibleRouterVoter,
    PoolCandidateEntry,
    RankWeightedRouter,
    RuleBasedRouterVoter,
    ValidationSimilarityIndex,
    build_dualevo_router,
)
from dual_evo.trajectory_store import (
    TrajectoryArchiveStore,
    load_archived_sweep_jsonl,
    load_stream_rounds,
    replay_longitudinal_tracker,
)
from dual_evo.types import (
    BundleDraft,
    BundleEvalSummary,
    BundleResolverFn,
    CandidateProposal,
    ConsolidationMode,
    DiagnosisStrategyPair,
    DistilledSkill,
    DualEvoArchiveEntry,
    FailureCluster,
    OrthogonalRepairDirection,
    PrescreenScore,
    RoutingDecision,
    SkillDraft,
    StepDigest,
    TaskEvalResult,
    TaskRoundRecord,
    TaskSpec,
    TaskTransitionDiff,
)

__all__ = [
    "BundleDraft",
    "BundleEvalSummary",
    "BundleResolverFn",
    "COPILOT_DEFAULT_BASE_URL",
    "CandidateProposal",
    "ConsolidationMode",
    "CopilotProxyEndpoint",
    "CounterfactualPrescreener",
    "DEFAULT_COPILOT_ROUTER_MODELS",
    "DiagnosisStrategyPair",
    "DistilledSkill",
    "DualEvoArchiveEntry",
    "DualEvoConfig",
    "DualEvoEngine",
    "DualEvoRunReport",
    "DualEvoSiblingPool",
    "FIXED_PROPOSAL_MODEL",
    "FailureCluster",
    "HarnessBehaviorProfile",
    "HarnessBehaviorProfiler",
    "KnowledgeAndSkillDistiller",
    "LilyClient",
    "LilyServerProcess",
    "LongitudinalTracker",
    "MonotonicHoldoutGate",
    "OpenAICompatibleClusterProposer",
    "OpenAICompatibleRouterVoter",
    "OrthogonalRepairDirection",
    "PoolCandidateEntry",
    "PrescreenScore",
    "RankWeightedRouter",
    "RoutingDecision",
    "RuleBasedClusterProposer",
    "RuleBasedRouterVoter",
    "SkillDraft",
    "StepDigest",
    "TaskEvalResult",
    "TaskRoundRecord",
    "TaskSpec",
    "TaskTransitionDiff",
    "TrajectoryArchiveStore",
    "ValidationSimilarityIndex",
    "build_dualevo_router",
    "classify_orthogonal_archetype",
    "compose_c0_c1_bundles",
    "distill_from_trajectory_dir",
    "evaluate_saved_pool_with_router",
    "load_archived_sweep_jsonl",
    "load_stream_rounds",
    "merge_orthogonal_entries",
    "replay_longitudinal_tracker",
    "resolve_copilot_proxy",
]
