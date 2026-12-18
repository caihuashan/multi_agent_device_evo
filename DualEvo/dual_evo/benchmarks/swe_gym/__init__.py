"""SWE-Gym adapter for DualEvo (post-run hidden `FAIL_TO_PASS`/`PASS_TO_PASS` verification + patch export)."""

from dual_evo.benchmarks.swe_gym.evaluator import (
    SWEGymEvaluator,
    SWEGymInstanceRecord,
    build_swegym_tasks,
    load_swegym_records,
)
from dual_evo.benchmarks.swe_gym.mock_backend import MockSWEGymWorkspace, build_mock_swegym_workspace

__all__ = [
    "MockSWEGymWorkspace",
    "SWEGymEvaluator",
    "SWEGymInstanceRecord",
    "build_mock_swegym_workspace",
    "build_swegym_tasks",
    "load_swegym_records",
]
