"""Self-contained on-disk archive of per-round raw Lily trajectories, verifier outputs, and longitudinal replay."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from dual_evo.longitudinal import LongitudinalTracker
from dual_evo.op_tagger import build_task_round_record
from dual_evo.trajectory_bank import ingest_archive
from dual_evo.types import (
    BundleEvalSummary,
    LayerMode,
    TaskEvalResult,
    TaskRoundRecord,
    TaskSpec,
)

SweepPhase = Literal["stream", "pareto", "val", "test"]


def _safe_slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip())
    return cleaned.strip("_") or "bundle"


def serialize_task_spec(task: TaskSpec) -> dict[str, Any]:
    return {
        "task_id": task.task_id,
        "prompt": task.prompt,
        "split": task.split,
        "domain": task.domain,
        "group_key": task.group_key,
        "max_turns": task.max_turns,
        "timeout_ms": task.timeout_ms,
        "metadata": dict(task.metadata),
        **({"search_policy": task.search_policy} if task.search_policy is not None else {}),
    }


def deserialize_task_spec(data: dict[str, Any]) -> TaskSpec:
    return TaskSpec(
        task_id=str(data["task_id"]),
        prompt=str(data.get("prompt", "")),
        split=data.get("split", "train"),
        domain=str(data.get("domain", "coding")),
        group_key=str(data.get("group_key", "")),
        max_turns=int(data.get("max_turns", 16)),
        timeout_ms=int(data.get("timeout_ms", 60_000)),
        metadata=dict(data.get("metadata") or {}),
        search_policy=data.get("search_policy"),
    )


def serialize_eval_result(res: TaskEvalResult) -> dict[str, Any]:
    payload = asdict(res)
    payload["instance_score"] = res.instance_score
    return payload


def deserialize_eval_result(data: dict[str, Any]) -> TaskEvalResult:
    cleaned = dict(data)
    cleaned.pop("instance_score", None)
    return TaskEvalResult(**cleaned)


def serialize_parsed_record(rec: TaskRoundRecord) -> dict[str, Any]:
    return {
        "failure_mode": rec.failure_mode,
        "op_sequence": list(rec.op_sequence),
        "verifier_summary": rec.verifier_summary,
        "final_assistant_text": rec.final_assistant_text,
        "steps": [asdict(s) for s in rec.steps],
    }


class TrajectoryArchiveStore:
    """Persists every evaluation sweep's full raw trajectories and verifier outputs under `<output_dir>/trajectories/`."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.memory_bank_path: Path | None = None
        self.manifest_path = self.root_dir / "manifest.json"
        self.sweeps: list[dict[str, Any]] = []

    def record_sweep(
        self,
        *,
        phase: SweepPhase,
        round_idx: int,
        candidate_id: str,
        bundle_digest: str | None,
        layer_mode: LayerMode,
        tasks: list[TaskSpec],
        summary: BundleEvalSummary,
        trajectories_by_task: dict[str, dict[str, Any]],
        trajectories_by_run: dict[str, dict[str, Any]] | None = None,
        records_by_task: dict[str, TaskRoundRecord] | None = None,
        checks_by_task: dict[str, list[dict]] | None = None,
    ) -> Path:
        slug = _safe_slug(candidate_id)
        if phase == "stream":
            filename = f"round_{round_idx:02d}_stream.jsonl"
        elif phase == "pareto":
            filename = f"round_{round_idx:02d}_pareto_{slug}.jsonl"
        else:
            filename = f"final_{phase}_{slug}.jsonl"

        out_path = self.root_dir / filename
        task_by_id = {t.task_id: t for t in tasks}

        task_counts = Counter(r.task_id for r in summary.results)
        lines: list[str] = []
        for res in summary.results:
            tspec = task_by_id.get(
                res.task_id,
                TaskSpec(
                    task_id=res.task_id,
                    prompt="",
                    domain=res.domain,
                    group_key=res.group_key,
                ),
            )
            if res.run_id and trajectories_by_run is not None:
                raw_traj = trajectories_by_run.get(res.run_id)
            elif task_counts[res.task_id] > 1:
                raw_traj = getattr(trajectories_by_task, "trials", {}).get((res.task_id, res.trial_index))
            else:
                raw_traj = trajectories_by_task.get(res.task_id)
            parsed_rec = (records_by_task or {}).get(res.task_id)
            if parsed_rec is None:
                parsed_rec = build_task_round_record(
                    round_idx=round_idx,
                    bundle_id=candidate_id,
                    bundle_digest=bundle_digest,
                    task_prompt=tspec.prompt,
                    result=res,
                    trajectory=raw_traj,
                )
            row = {
                "schema": "dualevo.trajectory_record/v1",
                "phase": phase,
                "round_idx": round_idx,
                "candidate_id": candidate_id,
                "bundle_digest": bundle_digest,
                "layer_mode": layer_mode,
                "task": serialize_task_spec(tspec),
                "eval_result": serialize_eval_result(res),
                "parsed": serialize_parsed_record(parsed_rec),
                **({"official_checks": checks_by_task[res.task_id]} if checks_by_task and res.task_id in checks_by_task else {}),
                "raw_trajectory": raw_traj,
            }
            lines.append(json.dumps(row, ensure_ascii=False) + "\n")

        out_path.write_text("".join(lines), encoding="utf-8")

        if self.memory_bank_path is not None:
            ingest_archive(self.memory_bank_path, out_path)

        sweep_entry = {
            "phase": phase,
            "round_idx": round_idx,
            "candidate_id": candidate_id,
            "bundle_digest": bundle_digest,
            "layer_mode": layer_mode,
            "file": filename,
            "num_tasks": summary.num_tasks,
            "pass_rate": round(summary.pass_rate, 4),
            "mean_instance_score": round(summary.mean_instance_score, 4),
            "mean_total_tokens": round(summary.mean_total_tokens, 1),
        }
        self.sweeps.append(sweep_entry)
        self._write_manifest()
        return out_path

    def _write_manifest(self) -> None:
        payload = {
            "schema": "dualevo.trajectory_manifest/v1",
            "trajectories_dir": str(self.root_dir),
            "total_sweeps": len(self.sweeps),
            "stream_files": [s["file"] for s in self.sweeps if s["phase"] == "stream"],
            "sweeps": self.sweeps,
        }
        self.manifest_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def summary_dict(self) -> dict[str, Any]:
        return {
            "manifest_path": str(self.manifest_path),
            **({"memory_bank": str(self.memory_bank_path)} if self.memory_bank_path else {}),
            "trajectories_dir": str(self.root_dir),
            "total_sweeps": len(self.sweeps),
            "stream_files": [s["file"] for s in self.sweeps if s["phase"] == "stream"],
            "sweeps": list(self.sweeps),
        }


def load_archived_sweep_jsonl(jsonl_path: Path) -> dict[str, Any]:
    """Load a single archived `.jsonl` sweep file back into `TaskSpec`s, `TaskEvalResult`s, and raw trajectories."""
    tasks: list[TaskSpec] = []
    results: list[TaskEvalResult] = []
    trajectories_by_task: dict[str, dict[str, Any]] = {}
    meta: dict[str, Any] = {}

    for raw_line in Path(jsonl_path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        row = json.loads(line)
        if not meta:
            meta = {
                "phase": row.get("phase", "stream"),
                "round_idx": int(row.get("round_idx", 0)),
                "candidate_id": str(row.get("candidate_id", "unknown")),
                "bundle_digest": row.get("bundle_digest"),
                "layer_mode": row.get("layer_mode", "C0+C1"),
            }
        task = deserialize_task_spec(row["task"])
        res = deserialize_eval_result(row["eval_result"])
        tasks.append(task)
        results.append(res)
        if isinstance(row.get("raw_trajectory"), dict):
            trajectories_by_task[task.task_id] = row["raw_trajectory"]

    return {
        **meta,
        "file": Path(jsonl_path).name,
        "tasks": tasks,
        "results": results,
        "trajectories_by_task": trajectories_by_task,
    }


def load_stream_rounds(trajectories_dir: Path) -> list[dict[str, Any]]:
    """Load all ordered per-round `D_stream` sweeps from an archived `trajectories/` directory."""
    tdir = Path(trajectories_dir).resolve()
    if (tdir / "trajectories").is_dir() and not (tdir / "manifest.json").is_file():
        tdir = tdir / "trajectories"

    manifest_path = tdir / "manifest.json"
    stream_files: list[Path] = []
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for s in manifest.get("sweeps", []):
            if s.get("phase") == "stream":
                fp = tdir / str(s["file"])
                if fp.is_file():
                    stream_files.append(fp)
    if not stream_files:
        stream_files = sorted(tdir.glob("round_*_stream.jsonl"))

    sweeps = [load_archived_sweep_jsonl(fp) for fp in stream_files]
    sweeps.sort(key=lambda x: int(x.get("round_idx", 0)))
    return sweeps


def replay_longitudinal_tracker(trajectories_dir: Path) -> LongitudinalTracker:
    """Reconstruct `LongitudinalTracker` completely offline from archived `round_*_stream.jsonl` files."""
    tracker = LongitudinalTracker()
    for sweep in load_stream_rounds(trajectories_dir):
        tracker.record_round(
            round_idx=int(sweep["round_idx"]),
            bundle_id=str(sweep["candidate_id"]),
            bundle_digest=sweep.get("bundle_digest"),
            tasks=sweep["tasks"],
            results=sweep["results"],
            trajectories_by_task=sweep["trajectories_by_task"],
        )
    return tracker
