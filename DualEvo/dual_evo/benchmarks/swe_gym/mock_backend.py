"""Deterministic git-backed Python bugfix repositories for local SWE-Gym testing (`--mock`).

Strict capability isolation:
- The workspace initialized for the agent contains ONLY source code, git history, and `tests/test_smoke.py`.
- The held-out evaluation suite (`hidden_eval_test_py`, testing both `FAIL_TO_PASS` edge cases and
  `PASS_TO_PASS` regressions) is stored exclusively in host memory and injected ONLY AFTER `prompt_session` completes.
"""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MockSWEGymWorkspace:
    instance_id: str
    repo: str
    workspace_dir: Path
    problem_statement: str
    hidden_test_relpath: str
    hidden_test_source: str
    verify_cmd: str


def _init_git_repo(repo_dir: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "bench@swegym.local"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "SWE-Gym"], cwd=repo_dir, check=True)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "Base commit"], cwd=repo_dir, check=True)


def build_mock_swegym_workspace(instance_id: str, root_dir: Path) -> MockSWEGymWorkspace:
    repo_part = instance_id.rsplit("-", 1)[0].replace("__", "/") if "__" in instance_id else "org/repo"
    ws = root_dir / instance_id
    if ws.exists():
        import shutil

        shutil.rmtree(ws)
    (ws / "pkg").mkdir(parents=True, exist_ok=True)
    (ws / "tests").mkdir(parents=True, exist_ok=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")

    bucket = int(hashlib.sha256(instance_id.encode("utf-8")).hexdigest()[:8], 16) % 3

    if bucket == 0:
        # Bug 0: Rolling window weighted mean drops final element & divides by wrong weight when NaNs present
        (ws / "pkg" / "series_ops.py").write_text(
            '''"""Rolling window aggregation utilities."""

from __future__ import annotations

import math


def weighted_window_mean(values: list[float], weights: list[float]) -> float:
    """Compute weighted mean ignoring NaN values. Raises ValueError if all valid weights sum to 0."""
    if len(values) != len(weights):
        raise ValueError("values and weights must have identical length")
    if not values:
        raise ValueError("empty input")
    # BUG: slices [:-1] and divides by total weights including NaN entries!
    num = 0.0
    for v, w in zip(values[:-1], weights[:-1]):
        if not math.isnan(v):
            num += v * w
    denom = sum(weights)
    if denom == 0:
        raise ValueError("zero total weight")
    return num / denom
''',
            encoding="utf-8",
        )
        (ws / "tests" / "test_smoke.py").write_text(
            '''import unittest
from pkg.series_ops import weighted_window_mean


class TestSmoke(unittest.TestCase):
    def test_length_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            weighted_window_mean([1.0], [1.0, 2.0])


if __name__ == "__main__":
    unittest.main()
''',
            encoding="utf-8",
        )
        problem = (
            f"Repository `{repo_part}` (`{instance_id}`):\n"
            "`pkg.series_ops.weighted_window_mean(values, weights)` returns wrong results on two fronts:\n"
            "1. The last element of `(values, weights)` is silently skipped.\n"
            "2. When `values` contains `float('nan')`, its corresponding weight is still included in the denominator "
            "instead of summing only weights for non-NaN values (and raising `ValueError` if valid weights sum to `<= 0` "
            "or all values are NaN).\n"
            "Fix `pkg/series_ops.py` without breaking existing length-mismatch/empty checks, and verify with `unittest`."
        )
        hidden_test = '''import math
import unittest
from pkg.series_ops import weighted_window_mean


class TestHiddenEval(unittest.TestCase):
    def test_fail_to_pass_full_slice(self) -> None:
        self.assertAlmostEqual(weighted_window_mean([10.0, 20.0], [1.0, 3.0]), 17.5)

    def test_fail_to_pass_nan_weights_excluded(self) -> None:
        res = weighted_window_mean([10.0, float("nan"), 30.0], [1.0, 5.0, 3.0])
        self.assertAlmostEqual(res, (10.0 * 1.0 + 30.0 * 3.0) / 4.0)

    def test_fail_to_pass_all_nan_raises(self) -> None:
        with self.assertRaises(ValueError):
            weighted_window_mean([float("nan")], [2.0])

    def test_pass_to_pass_validation(self) -> None:
        with self.assertRaises(ValueError):
            weighted_window_mean([], [])
        with self.assertRaises(ValueError):
            weighted_window_mean([1.0], [1.0, 2.0])


if __name__ == "__main__":
    unittest.main()
'''
    elif bucket == 1:
        # Bug 1: Config merge mutates caller's default dict & treats False/0 override as missing
        (ws / "pkg" / "config_merge.py").write_text(
            '''"""Hierarchical config merging."""

from __future__ import annotations

from typing import Any


def deep_override(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new merged dictionary without mutating `base` or `override`."""
    # BUG 1: shallow copy mutates nested dicts inside `base`!
    # BUG 2: `if v:` drops legitimate falsy overrides such as `False`, `0`, or `""`!
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = deep_override(merged[k], v)
        elif v:
            merged[k] = v
    return merged
''',
            encoding="utf-8",
        )
        (ws / "tests" / "test_smoke.py").write_text(
            '''import unittest
from pkg.config_merge import deep_override


class TestSmoke(unittest.TestCase):
    def test_basic_override(self) -> None:
        out = deep_override({"a": 1}, {"a": 2, "b": 3})
        self.assertEqual(out, {"a": 2, "b": 3})


if __name__ == "__main__":
    unittest.main()
''',
            encoding="utf-8",
        )
        problem = (
            f"Repository `{repo_part}` (`{instance_id}`):\n"
            "`pkg.config_merge.deep_override(base, override)` has two bugs:\n"
            "1. Falsy override values (`False`, `0`, `''`, `[]`) are ignored instead of overriding `base` "
            "(even `None` when explicitly present in `override` should override `base[k]`).\n"
            "2. Mutating the returned dictionary mutates nested dictionaries/lists inside `base`.\n"
            "Fix `pkg/config_merge.py` so `base` and `override` are never mutated and all keys in `override` take effect."
        )
        hidden_test = '''import unittest
from pkg.config_merge import deep_override


class TestHiddenEval(unittest.TestCase):
    def test_fail_to_pass_falsy_overrides(self) -> None:
        base = {"strict": True, "retries": 3, "prefix": "prod", "tag": "v1"}
        over = {"strict": False, "retries": 0, "prefix": "", "tag": None}
        out = deep_override(base, over)
        self.assertEqual(out, {"strict": False, "retries": 0, "prefix": "", "tag": None})

    def test_fail_to_pass_no_nested_mutation(self) -> None:
        base = {"nested": {"items": [1, 2], "enabled": True}}
        out = deep_override(base, {"nested": {"enabled": False}})
        out["nested"]["items"].append(3)
        self.assertEqual(base["nested"]["items"], [1, 2])
        self.assertTrue(base["nested"]["enabled"])

    def test_pass_to_pass_basic(self) -> None:
        self.assertEqual(deep_override({"a": 1}, {"b": 2}), {"a": 1, "b": 2})


if __name__ == "__main__":
    unittest.main()
'''
    else:
        # Bug 2: Retry backoff parser off-by-one cap & negative jitter handling
        (ws / "pkg" / "retry_policy.py").write_text(
            '''"""Deterministic exponential backoff schedule computation."""

from __future__ import annotations


def compute_backoff_delays(
    max_retries: int,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
) -> list[float]:
    """Return `max_retries` delays: min(max_delay, base_delay * 2**attempt) for attempt=0..max_retries-1."""
    if max_retries < 0 or base_delay <= 0 or max_delay <= 0:
        raise ValueError("Invalid retry parameters")
    # BUG: starts exponent at 1 instead of 0, uses max(max_delay, ...) instead of min(max_delay, ...),
    # and returns max_retries - 1 items!
    delays: list[float] = []
    for attempt in range(1, max_retries):
        delays.append(max(max_delay, base_delay * (2 ** attempt)))
    return delays
''',
            encoding="utf-8",
        )
        (ws / "tests" / "test_smoke.py").write_text(
            '''import unittest
from pkg.retry_policy import compute_backoff_delays


class TestSmoke(unittest.TestCase):
    def test_invalid_params(self) -> None:
        with self.assertRaises(ValueError):
            compute_backoff_delays(-1)


if __name__ == "__main__":
    unittest.main()
''',
            encoding="utf-8",
        )
        problem = (
            f"Repository `{repo_part}` (`{instance_id}`):\n"
            "`pkg.retry_policy.compute_backoff_delays(max_retries, base_delay=0.5, max_delay=8.0)` fails its spec:\n"
            "It must return exactly `max_retries` delays (`[]` when `max_retries == 0`) where entry `i` (`0 <= i < max_retries`) "
            "equals `min(max_delay, base_delay * (2 ** i))`.\n"
            "Fix `pkg/retry_policy.py` while preserving `ValueError` on negative `max_retries` or non-positive delays."
        )
        hidden_test = '''import unittest
from pkg.retry_policy import compute_backoff_delays


class TestHiddenEval(unittest.TestCase):
    def test_fail_to_pass_schedule_and_cap(self) -> None:
        self.assertEqual(compute_backoff_delays(0), [])
        self.assertEqual(
            compute_backoff_delays(5, base_delay=1.0, max_delay=6.0),
            [1.0, 2.0, 4.0, 6.0, 6.0],
        )

    def test_pass_to_pass_validation(self) -> None:
        with self.assertRaises(ValueError):
            compute_backoff_delays(-1)
        with self.assertRaises(ValueError):
            compute_backoff_delays(2, base_delay=0.0)


if __name__ == "__main__":
    unittest.main()
'''

    _init_git_repo(ws)
    return MockSWEGymWorkspace(
        instance_id=instance_id,
        repo=repo_part,
        workspace_dir=ws,
        problem_statement=problem,
        hidden_test_relpath="tests/test_swegym_hidden_eval.py",
        hidden_test_source=hidden_test,
        verify_cmd="python3 -m unittest discover -s tests -p '*test*.py'",
    )
