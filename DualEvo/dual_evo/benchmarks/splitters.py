"""Unified split loader, SHA-256 manifest verifier, and group-disjoint D_pareto / D_stream partitioner
for AppWorld (320/150/262), SWE-Gym (240/100/160), DBBench (1600/200/300), and generic JSONL tasks.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from dual_evo.types import BenchmarkName, TaskSpec

SplitName = Literal["train", "val", "test"]
GroupIsolationMode = Literal["auto", "group_disjoint", "stratified"]


@dataclass(frozen=True)
class BenchmarkSplits:
    """Partition `Train` into strictly isolated `D_pareto` (gate) and `D_stream` (full concurrent sweep)."""

    benchmark: BenchmarkName
    benchmark_dir: Path
    d_pareto_ids: list[str]
    d_stream_ids: list[str]
    val_ids: list[str]
    test_ids: list[str]
    pareto_groups: list[str]
    stream_groups: list[str]
    group_isolation_applied: str
    manifest_verified: bool
    seed: int
    group_by_task_id: dict[str, str] = field(default_factory=dict)

    @property
    def groups_disjoint(self) -> bool:
        return set(self.pareto_groups).isdisjoint(self.stream_groups)

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "benchmark": self.benchmark,
            "benchmark_dir": str(self.benchmark_dir),
            "pareto_size": len(self.d_pareto_ids),
            "stream_size": len(self.d_stream_ids),
            "val_size": len(self.val_ids),
            "test_size": len(self.test_ids),
            "pareto_groups_count": len(self.pareto_groups),
            "stream_groups_count": len(self.stream_groups),
            "groups_disjoint": self.groups_disjoint,
            "group_isolation_applied": self.group_isolation_applied,
            "manifest_verified": self.manifest_verified,
            "seed": self.seed,
            "d_pareto_ids": list(self.d_pareto_ids),
        }


def infer_group_key(benchmark: BenchmarkName, task_id: str, extra_record: dict[str, Any] | None = None) -> str:
    """Compute canonical group key used for group-disjoint gating & sibling trajectory contrasts."""
    if benchmark == "appworld":
        # AppWorld `<scenario_hex>_<variant>` -> scenario family `<scenario_hex>`
        return task_id.split("_", 1)[0]
    if benchmark == "swe_gym":
        # SWE-Gym `<owner>__<repo>-<issue_num>` -> `<owner>/<repo>`
        if extra_record and extra_record.get("repo"):
            return str(extra_record["repo"])
        if "__" in task_id:
            owner, rest = task_id.split("__", 1)
            repo = rest.rsplit("-", 1)[0] if "-" in rest else rest
            return f"{owner}/{repo}"
        return task_id.rsplit("-", 1)[0]
    if benchmark == "dbbench":
        # DBBench `db_out_new.jsonl:<idx>`: use `(sql_type, table_schema_hash)` when JSONL is present,
        # else deterministic block group so sibling contrasts & group-disjoint gating always work.
        if extra_record:
            tbl = extra_record.get("table") or {}
            tinfo = tbl.get("table_info") if isinstance(tbl, dict) else {}
            cols = tuple(
                str(c.get("name", ""))
                for c in (tinfo.get("columns") or [])
                if isinstance(c, dict)
            ) if isinstance(tinfo, dict) else ()
            tname = str(tbl.get("table_name") or (tinfo.get("name") if isinstance(tinfo, dict) else "") or "tbl")
            raw_type = extra_record.get("type")
            sql_type = str(raw_type[0] if isinstance(raw_type, list) and raw_type else (raw_type or "sql"))
            sig = hashlib.sha1(f"{tname}:{','.join(cols)}".encode("utf-8")).hexdigest()[:8]
            return f"{sql_type}:{tname}_{sig}"
        if ":" in task_id:
            src, idx_s = task_id.rsplit(":", 1)
            if idx_s.isdigit():
                return f"{src.split('.')[0]}_grp{int(idx_s) // 16:03d}"
        return task_id
    return task_id.split("_", 1)[0]


def load_split_ids_and_verify(
    benchmark_dir: str | Path,
    split: SplitName,
    *,
    verify_manifest: bool = True,
) -> tuple[list[str], bool]:
    root = Path(benchmark_dir).expanduser().resolve()
    candidates = [
        root / "splits" / f"{split}.txt",
        root / "data" / "datasets" / f"{split}.txt",
    ]
    chosen: Path | None = next((p for p in candidates if p.is_file()), None)
    if chosen is None:
        raise FileNotFoundError(f"Split file '{split}.txt' not found under {root}/splits/.")

    raw_bytes = chosen.read_bytes()
    manifest_path = root / "splits" / "manifest.json"
    verified = False
    if verify_manifest and manifest_path.is_file():
        meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        split_meta = (meta.get("splits") or {}).get(split) or {}
        expected_sha = split_meta.get("sha256")
        expected_count = split_meta.get("count")
        if expected_sha:
            actual_sha = hashlib.sha256(raw_bytes).hexdigest()
            if actual_sha != expected_sha:
                raise ValueError(
                    f"SHA-256 mismatch on {chosen}: expected {expected_sha}, got {actual_sha}"
                )
            verified = True
        ids = [
            ln.strip()
            for ln in raw_bytes.decode("utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        if expected_count is not None and len(ids) != int(expected_count):
            raise ValueError(f"Count mismatch on {chosen}: expected {expected_count}, got {len(ids)}")
        return ids, verified

    ids = [
        ln.strip()
        for ln in raw_bytes.decode("utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if not ids:
        raise ValueError(f"Split file {chosen} is empty.")
    return ids, verified


def _load_optional_dbbench_records(root: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for fname in ("db_out_new.jsonl", "standard.jsonl"):
        fpath = root / "data" / fname
        if fpath.is_file():
            for idx, line in enumerate(fpath.read_text(encoding="utf-8").splitlines()):
                if line.strip():
                    records[f"{fname}:{idx}"] = json.loads(line)
    return records


def sample_diverse_ids(
    all_ids: list[str],
    size: int,
    *,
    group_map: dict[str, str],
    seed: int = 42,
) -> list[str]:
    if size <= 0 or size >= len(all_ids):
        return list(all_ids)
    rng = random.Random(seed)
    buckets: dict[str, list[str]] = defaultdict(list)
    for tid in all_ids:
        buckets[group_map.get(tid, tid)].append(tid)
    gkeys = sorted(buckets.keys())
    rng.shuffle(gkeys)
    for g in gkeys:
        rng.shuffle(buckets[g])

    picked: list[str] = []
    r_idx = 0
    while len(picked) < size:
        progressed = False
        for g in gkeys:
            if r_idx < len(buckets[g]):
                picked.append(buckets[g][r_idx])
                progressed = True
                if len(picked) >= size:
                    break
        if not progressed:
            break
        r_idx += 1
    return picked


def _select_whole_groups_near_target(
    groups: dict[str, list[str]],
    target_size: int,
    rng: random.Random,
) -> list[str]:
    """Select a proper non-empty subset of whole groups whose total task count is closest to `target_size`."""
    gkeys = sorted(groups.keys())
    if len(gkeys) <= 1:
        return list(gkeys)
    # Exact dynamic programming over group sizes (n_groups <= ~300, total <= 1600 -> tiny & exact!):
    total_items = sum(len(groups[g]) for g in gkeys)
    capped_target = max(1, min(target_size, total_items - 1))

    shuffled = list(gkeys)
    rng.shuffle(shuffled)

    # dp[s] = list of chosen group keys achieving exact sum `s` (avoiding selecting ALL groups):
    dp: dict[int, list[str]] = {0: []}
    for g in shuffled:
        w = len(groups[g])
        for s, chosen in list(dp.items()):
            if len(chosen) + 1 >= len(shuffled):
                continue
            ns = s + w
            if ns not in dp:
                dp[ns] = chosen + [g]
    dp.pop(0, None)
    if not dp:
        return [shuffled[0]]
    best_sum = min(dp.keys(), key=lambda s: (abs(s - capped_target), s))
    return dp[best_sum]


def _largest_remainder_stratified_split(
    groups: dict[str, list[str]],
    target_pareto: int,
    rng: random.Random,
) -> tuple[list[str], list[str]]:
    """Proportional Largest-Remainder split across strata (matching SWE-Gym/DBBench manifest methodology)."""
    total = sum(len(v) for v in groups.values())
    target = max(1, min(target_pareto, total - 1))
    gkeys = sorted(groups.keys())
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    for g in gkeys:
        exact = target * (len(groups[g]) / total)
        q = min(len(groups[g]), int(exact))
        quotas[g] = q
        remainders.append((exact - q, g))
    rem_needed = target - sum(quotas.values())
    remainders.sort(key=lambda item: (-item[0], item[1]))
    for _, g in remainders:
        if rem_needed <= 0:
            break
        if quotas[g] < len(groups[g]):
            quotas[g] += 1
            rem_needed -= 1

    d_pareto: list[str] = []
    d_stream: list[str] = []
    for g in gkeys:
        items = list(groups[g])
        rng.shuffle(items)
        k = quotas[g]
        d_pareto.extend(items[:k])
        d_stream.extend(items[k:])
    return d_pareto, d_stream


def build_benchmark_splits(
    benchmark: BenchmarkName,
    benchmark_dir: str | Path,
    *,
    pareto_size: int = 48,
    stream_limit: int = 0,
    val_size: int = 0,
    test_size: int = 0,
    seed: int = 42,
    group_isolation: GroupIsolationMode = "auto",
) -> BenchmarkSplits:
    """Load `splits/{train,val,test}.txt` and partition `Train = D_pareto sqcup D_stream`.

    Behavior of `group_isolation`:
      - `"auto"` / `"group_disjoint"`:
          * When `num_groups > pareto_size` (e.g., AppWorld ~175 scenario families, DBBench ~100+ schema/block groups):
            picks `pareto_size` distinct groups (1 task each) into `D_pareto`, and routes ALL tasks from the
            remaining disjoint groups into `D_stream` (strict zero-group-leakage gate!).
          * When `2 <= num_groups <= pareto_size` (e.g., SWE-Gym's 11 repositories for `pareto_size=48`):
            solves exact subset-sum over repository groups (e.g., 3 held-out repos = 48 tasks in `D_pareto`,
            8 disjoint repos = 192 tasks in `D_stream`) so `D_pareto` and `D_stream` remain 100% repo-disjoint!
      - `"stratified"`:
          Uses proportional Largest-Remainder sampling across all groups (every instance & base_commit remains disjoint).
    """
    root = Path(benchmark_dir).expanduser().resolve()
    train_all, v_tr = load_split_ids_and_verify(root, "train")
    val_all, v_va = load_split_ids_and_verify(root, "val")
    test_all, v_te = load_split_ids_and_verify(root, "test")
    manifest_verified = v_tr and v_va and v_te

    extra_records = _load_optional_dbbench_records(root) if benchmark == "dbbench" else {}

    group_by_id: dict[str, str] = {}
    for tid in (*train_all, *val_all, *test_all):
        group_by_id[tid] = infer_group_key(benchmark, tid, extra_records.get(tid))

    rng = random.Random(seed)
    train_groups: dict[str, list[str]] = defaultdict(list)
    for tid in train_all:
        train_groups[group_by_id[tid]].append(tid)

    gkeys = sorted(train_groups.keys())
    rng.shuffle(gkeys)
    for g in gkeys:
        rng.shuffle(train_groups[g])

    applied_mode: str
    if group_isolation == "stratified" or len(gkeys) < 2:
        applied_mode = "stratified"
        d_pareto_ids, d_stream_ids = _largest_remainder_stratified_split(train_groups, pareto_size, rng)
        pareto_groups = sorted({group_by_id[t] for t in d_pareto_ids})
        stream_groups = sorted({group_by_id[t] for t in d_stream_ids})
    else:
        applied_mode = "group_disjoint_whole_group_pack"
        chosen_pareto_groups = set(_select_whole_groups_near_target(train_groups, pareto_size, rng))
        pareto_groups = sorted(chosen_pareto_groups)
        stream_groups = sorted(g for g in gkeys if g not in chosen_pareto_groups)
        d_pareto_ids = [tid for g in pareto_groups for tid in train_groups[g]]
        d_stream_ids = []
        r_idx = 0
        while True:
            progressed = False
            for g in stream_groups:
                if r_idx < len(train_groups[g]):
                    d_stream_ids.append(train_groups[g][r_idx])
                    progressed = True
            if not progressed:
                break
            r_idx += 1

    if stream_limit > 0:
        d_stream_ids = d_stream_ids[:stream_limit]

    val_ids = sample_diverse_ids(val_all, val_size, group_map=group_by_id, seed=seed + 101) if val_size > 0 else list(val_all)
    test_ids = sample_diverse_ids(test_all, test_size, group_map=group_by_id, seed=seed + 202) if test_size > 0 else list(test_all)

    return BenchmarkSplits(
        benchmark=benchmark,
        benchmark_dir=root,
        d_pareto_ids=d_pareto_ids,
        d_stream_ids=d_stream_ids,
        val_ids=val_ids,
        test_ids=test_ids,
        pareto_groups=pareto_groups,
        stream_groups=stream_groups,
        group_isolation_applied=applied_mode,
        manifest_verified=manifest_verified,
        seed=seed,
        group_by_task_id=group_by_id,
    )


def partition_generic_tasks(
    tasks: list[TaskSpec],
    *,
    pareto_size: int = 0,
    seed: int = 42,
) -> tuple[list[TaskSpec], list[TaskSpec]]:
    """Split a generic `TaskSpec` list into disjoint `(d_pareto, d_stream)` sets."""
    if not tasks:
        return [], []
    if len(tasks) == 1:
        return list(tasks), list(tasks)

    rng = random.Random(seed)
    ordered = list(tasks)
    rng.shuffle(ordered)
    if pareto_size <= 0:
        n_pareto = max(1, min(len(ordered) - 1, max(1, len(ordered) // 3)))
    else:
        n_pareto = max(1, min(len(ordered) - 1, pareto_size))
    return ordered[:n_pareto], ordered[n_pareto:]


def partition_appworld_splits(
    benchmark_dir: str | Path,
    *,
    pareto_size: int = 60,
    stream_limit: int = 0,
    seed: int = 42,
    group_isolation: GroupIsolationMode = "group_disjoint",
) -> BenchmarkSplits:
    """Convenience wrapper partitioning AppWorld (`Train=320`, `Val=150`, `Test=262`)."""
    return build_benchmark_splits(
        "appworld",
        benchmark_dir,
        pareto_size=pareto_size,
        stream_limit=stream_limit,
        seed=seed,
        group_isolation=group_isolation,
    )


def partition_swe_gym_splits(
    benchmark_dir: str | Path,
    *,
    pareto_size: int = 48,
    stream_limit: int = 0,
    seed: int = 42,
    group_isolation: GroupIsolationMode = "auto",
) -> BenchmarkSplits:
    """Convenience wrapper partitioning SWE-Gym (`Train=240`, `Val=100`, `Test=160`)."""
    return build_benchmark_splits(
        "swe_gym",
        benchmark_dir,
        pareto_size=pareto_size,
        stream_limit=stream_limit,
        seed=seed,
        group_isolation=group_isolation,
    )


def partition_dbbench_splits(
    benchmark_dir: str | Path,
    *,
    pareto_size: int = 96,
    stream_limit: int = 0,
    seed: int = 42,
    group_isolation: GroupIsolationMode = "group_disjoint",
) -> BenchmarkSplits:
    """Convenience wrapper partitioning DBBench (`Train=1600`, `Val=200`, `Test=300`)."""
    return build_benchmark_splits(
        "dbbench",
        benchmark_dir,
        pareto_size=pareto_size,
        stream_limit=stream_limit,
        seed=seed,
        group_isolation=group_isolation,
    )
