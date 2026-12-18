"""Core data structures for DualEvo: C0/C1 Lily bundles, longitudinal stream diffs, and C2/C3 distillation."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

Component = Literal["P", "M", "S", "U", "F", "W"]
LayerMode = Literal["H_base", "C0", "C1", "C0+C1", "C1-2", "C1-4"]
ConsolidationMode = Literal["merge", "routed_pool", "stream_memory"]
BenchmarkName = Literal["appworld", "swe_gym", "dbbench", "coding"]

OrthogonalArchetype = Literal[
    "seed",
    "discovery_pagination_logic",
    "submission_commit_verification_gate",
    "api_schema_contract_recovery",
    "context_observation_compaction",
    "orthogonal_merge",
    "stream_selected",
]

ROUTER_RANK_WEIGHTS: tuple[float, float, float, float] = (1.0, 0.75, 0.50, 0.25)

ALL_COMPONENTS: tuple[Component, ...] = ("P", "M", "S", "U", "F", "W")
KERNEL_TOOLS: frozenset[str] = frozenset({"read", "write", "edit", "bash"})
WORKFLOW_BUNDLE_PATHS: tuple[str, ...] = (
    "workflow/workflow.ts",
    "workflow/workflow.mjs",
    "workflow/workflow.js",
)

LAYER_ALLOWED_COMPONENTS: dict[LayerMode, frozenset[Component]] = {
    "C1-2": frozenset({"P", "U", "S", "W"}),
    "C1-4": frozenset({"P", "U", "S", "W"}),
    "H_base": frozenset(),
    "C0": frozenset({"P", "U", "S"}),
    "C1": frozenset({"F", "W"}),
    "C0+C1": frozenset({"P", "U", "S", "F", "W"}),
}

LAYER_MODULE_ORDER: dict[LayerMode, tuple[Component, ...]] = {
    "C1-2": ("P", "U", "S", "W"),
    "C1-4": ("P", "U", "S", "W"),
    "H_base": (),
    "C0": ("P", "U", "S"),
    "C1": ("F", "W"),
    "C0+C1": ("P", "U", "S", "F", "W"),
}

# Canonical de-lexicalized operational tag vocabulary for C3 structural indexing:
AbstractOpTag = Literal[
    "DISCOVER_SCHEMA",
    "READ_CONTEXT",
    "QUERY_STATE",
    "PAGINATE_ENUM",
    "MUTATE_STATE",
    "EDIT_CODE",
    "RUN_VERIFY",
    "HANDLE_ERROR",
    "SUBMIT_COMPLETE",
    "WORKFLOW_BLOCKED",
    "STOP_TURN",
]

TransitionBucket = Literal[
    "initial_pass",
    "initial_fail",
    "fail_to_pass",
    "pass_to_fail",
    "fail_to_fail",
    "pass_to_pass",
]

SkillLevel = Literal["planning", "functional", "atomic"]

EvidenceTier = Literal[
    "cross_round_fail_to_pass",
    "sibling_contrast",
    "verified_pass",
    "unverified_failure_diagnosis",
]


def instance_score_from_result(passed: bool, score: float) -> float:
    """Scalar per-instance metric mu(Phi, x_k) in [0, 1] used by D_pareto instance-wise Pareto gating.

    Maps official binary task completion (`passed=True`) to `1.0` so solved tasks strictly beat
    any unsolved task, while preserving partial credit `min(0.99, score)` on unsolved tasks.
    """
    if passed:
        return 1.0
    return round(max(0.0, min(0.99, float(score))), 6)


@dataclass
class SkillDraft:
    name: str
    description: str
    body_markdown: str
    files: dict[str, str] = field(default_factory=dict)

    def to_skill_md(self) -> str:
        body = self.body_markdown.strip()
        return (
            "---\n"
            f"name: {self.name}\n"
            f"description: {self.description}\n"
            "---\n\n"
            f"{body}\n"
        )


@dataclass
class BundleDraft:
    """Mutable in-memory representation of a Lily declarative resource bundle R=(P,M,S,U,F,W)."""

    attached_prompt: str | None = None
    memory_text: str | None = None
    skills: dict[str, SkillDraft] = field(default_factory=dict)
    tool_guidance: dict[str, str] = field(default_factory=dict)
    processor: dict[str, Any] | None = None
    workflow: str | None = None
    model_hint: str | None = None

    def clone(self) -> BundleDraft:
        return copy.deepcopy(self)

    def is_empty(self) -> bool:
        return (
            not (self.attached_prompt and self.attached_prompt.strip())
            and not (self.memory_text and self.memory_text.strip())
            and not self.skills
            and not self.tool_guidance
            and self.processor is None
            and not (self.workflow and self.workflow.strip())
        )

    def component_signature(self, comp: Component) -> str:
        if comp == "P":
            val: Any = (self.attached_prompt or "").strip()
        elif comp == "M":
            val = (self.memory_text or "").strip()
        elif comp == "U":
            val = {k: v.strip() for k, v in sorted(self.tool_guidance.items()) if v and v.strip()}
        elif comp == "S":
            val = {
                k: {
                    "name": s.name,
                    "description": s.description,
                    "body_markdown": s.body_markdown.strip(),
                    "files": dict(sorted(s.files.items())),
                }
                for k, s in sorted(self.skills.items())
            }
        elif comp == "F":
            val = self.processor
        elif comp == "W":
            val = self.workflow.strip() if isinstance(self.workflow, str) and self.workflow.strip() else None
        else:
            raise ValueError(f"Unknown component: {comp}")
        return json.dumps(val, sort_keys=True, ensure_ascii=False)

    def module_snapshot(self, comp: Component) -> Any:
        if comp == "P":
            return self.attached_prompt or ""
        if comp == "M":
            return self.memory_text or ""
        if comp == "U":
            return dict(self.tool_guidance)
        if comp == "S":
            return [
                {
                    "name": s.name,
                    "description": s.description,
                    "body_markdown": s.body_markdown,
                    "files": dict(s.files),
                }
                for s in self.skills.values()
            ]
        if comp == "F":
            return copy.deepcopy(self.processor)
        if comp == "W":
            return self.workflow
        raise ValueError(f"Unknown component: {comp}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "attached_prompt": self.attached_prompt,
            "memory_text": self.memory_text,
            "skills": {
                k: {
                    "name": s.name,
                    "description": s.description,
                    "body_markdown": s.body_markdown,
                    "files": dict(s.files),
                }
                for k, s in self.skills.items()
            },
            "tool_guidance": dict(self.tool_guidance),
            "processor": copy.deepcopy(self.processor),
            "workflow": self.workflow,
            "model_hint": self.model_hint,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BundleDraft:
        skills_map: dict[str, SkillDraft] = {}
        raw_skills = raw.get("skills") or {}
        if isinstance(raw_skills, dict):
            for k, v in raw_skills.items():
                if isinstance(v, dict):
                    skills_map[str(k)] = SkillDraft(
                        name=str(v.get("name") or k),
                        description=str(v.get("description") or ""),
                        body_markdown=str(v.get("body_markdown") or ""),
                        files={str(fk): str(fv) for fk, fv in (v.get("files") or {}).items()},
                    )
        return cls(
            attached_prompt=raw.get("attached_prompt"),
            memory_text=raw.get("memory_text"),
            skills=skills_map,
            tool_guidance={str(tk): str(tv) for tk, tv in (raw.get("tool_guidance") or {}).items()},
            processor=copy.deepcopy(raw.get("processor")),
            workflow=raw.get("workflow"),
            model_hint=raw.get("model_hint"),
        )

    def to_snapshot_dict(self) -> dict[str, Any]:
        return {comp: self.module_snapshot(comp) for comp in ALL_COMPONENTS}

    def diff_components(self, other: BundleDraft) -> list[Component]:
        return [c for c in ALL_COMPONENTS if self.component_signature(c) != other.component_signature(c)]

    def enforce_layer_mask(self, seed: BundleDraft, mode: LayerMode) -> list[Component]:
        allowed = LAYER_ALLOWED_COMPONENTS[mode]
        for comp in ALL_COMPONENTS:
            if comp not in allowed:
                self.copy_component_from(seed, comp)
        return seed.diff_components(self)

    def copy_component_from(self, source: BundleDraft, comp: Component) -> None:
        if comp == "P":
            self.attached_prompt = source.attached_prompt
        elif comp == "M":
            self.memory_text = source.memory_text
        elif comp == "U":
            self.tool_guidance = copy.deepcopy(source.tool_guidance)
        elif comp == "S":
            self.skills = copy.deepcopy(source.skills)
        elif comp == "F":
            self.processor = copy.deepcopy(source.processor)
        elif comp == "W":
            self.workflow = source.workflow
        else:
            raise ValueError(f"Unknown component: {comp}")

    def materialize(self, target_dir: Path, *, name: str = "dualevo-candidate", description: str = "") -> Path:
        import shutil

        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        manifest: dict[str, Any] = {
            "format": "lily.bundle/v1",
            "name": name,
        }
        if description:
            manifest["description"] = description
        if self.model_hint:
            manifest["model"] = {"hint": self.model_hint}
        (target_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        if self.attached_prompt and self.attached_prompt.strip():
            pdir = target_dir / "prompt"
            pdir.mkdir(parents=True, exist_ok=True)
            (pdir / "attached.md").write_text(self.attached_prompt.rstrip() + "\n", encoding="utf-8")

        if self.memory_text and self.memory_text.strip():
            mem_dir = target_dir / "memory"
            mem_dir.mkdir(parents=True, exist_ok=True)
            (mem_dir / "AGENTS.md").write_text(self.memory_text.rstrip() + "\n", encoding="utf-8")

        if self.skills:
            for sname, skill in sorted(self.skills.items()):
                sdir = target_dir / "skills" / sname
                sdir.mkdir(parents=True, exist_ok=True)
                (sdir / "SKILL.md").write_text(skill.to_skill_md(), encoding="utf-8")
                for rel_path, content in sorted(skill.files.items()):
                    fpath = sdir / rel_path
                    fpath.parent.mkdir(parents=True, exist_ok=True)
                    fpath.write_text(content, encoding="utf-8")

        clean_guidance = {
            tool: text.strip()
            for tool, text in sorted(self.tool_guidance.items())
            if text and text.strip()
        }
        if clean_guidance:
            tdir = target_dir / "tools"
            tdir.mkdir(parents=True, exist_ok=True)
            for tool, text in clean_guidance.items():
                (tdir / f"{tool}.md").write_text(text + "\n", encoding="utf-8")

        if self.processor is not None:
            odir = target_dir / "observation"
            odir.mkdir(parents=True, exist_ok=True)
            (odir / "processor.json").write_text(
                json.dumps(self.processor, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

        if self.workflow and self.workflow.strip():
            wdir = target_dir / "workflow"
            wdir.mkdir(parents=True, exist_ok=True)
            (wdir / "workflow.ts").write_text(
                self.workflow.rstrip() + "\n",
                encoding="utf-8",
            )

        return target_dir

    @classmethod
    def from_bundle_dir(cls, bundle_dir: Path) -> BundleDraft:
        manifest_path = bundle_dir / "manifest.json"
        if not manifest_path.is_file():
            return cls()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        model_obj = manifest.get("model") or {}
        draft = cls(model_hint=model_obj.get("hint") if isinstance(model_obj, dict) else None)

        p_path = bundle_dir / "prompt" / "attached.md"
        if p_path.is_file():
            draft.attached_prompt = p_path.read_text(encoding="utf-8").strip()

        mem_dir = bundle_dir / "memory"
        if mem_dir.is_dir():
            chunks = [
                fp.read_text(encoding="utf-8").strip()
                for fp in sorted(mem_dir.rglob("*"))
                if fp.is_file()
            ]
            if chunks:
                draft.memory_text = "\n\n".join(chunks)

        skills_dir = bundle_dir / "skills"
        if skills_dir.is_dir():
            for s_dir in sorted(skills_dir.iterdir()):
                s_md = s_dir / "SKILL.md"
                if s_dir.is_dir() and s_md.is_file():
                    raw = s_md.read_text(encoding="utf-8")
                    name, desc, body = _parse_skill_md(raw, fallback_name=s_dir.name)
                    extra_files: dict[str, str] = {}
                    for fp in sorted(s_dir.rglob("*")):
                        if fp.is_file() and fp.name != "SKILL.md":
                            extra_files[str(fp.relative_to(s_dir))] = fp.read_text(encoding="utf-8")
                    draft.skills[name] = SkillDraft(
                        name=name,
                        description=desc,
                        body_markdown=body,
                        files=extra_files,
                    )

        tools_dir = bundle_dir / "tools"
        if tools_dir.is_dir():
            for fp in sorted(tools_dir.glob("*.md")):
                draft.tool_guidance[fp.stem] = fp.read_text(encoding="utf-8").strip()

        f_path = bundle_dir / "observation" / "processor.json"
        if f_path.is_file():
            draft.processor = json.loads(f_path.read_text(encoding="utf-8"))

        for rel_w in WORKFLOW_BUNDLE_PATHS:
            w_path = bundle_dir / rel_w
            if w_path.is_file():
                draft.workflow = w_path.read_text(encoding="utf-8").strip()
                break

        return draft


def _parse_skill_md(raw: str, fallback_name: str) -> tuple[str, str, str]:
    name = fallback_name
    desc = f"Skill {fallback_name}"
    body = raw
    if raw.startswith("---\n"):
        end_idx = raw.find("\n---\n", 4)
        if end_idx != -1:
            header = raw[4:end_idx]
            body = raw[end_idx + 5 :].strip()
            for line in header.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    k = k.strip()
                    v = v.strip()
                    if k == "name" and v:
                        name = v
                    elif k == "description" and v:
                        desc = v
    return name, desc, body


@dataclass
class TaskSpec:
    task_id: str
    prompt: str
    workspace_dir: Path = Path(".")
    verify_cmd: str = "true"
    split: Literal["train", "dev", "test"] = "dev"
    domain: str = "coding"
    group_key: str = ""
    max_turns: int = 16
    timeout_ms: int = 60_000
    backend: Literal["local", "docker"] = "local"
    image: str | None = None
    hidden_files: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    search_policy: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.group_key:
            self.group_key = self.task_id.split("_", 1)[0]


@dataclass
class VoterBallot:
    voter_id: str
    model: str
    ranked_candidate_ids: list[str]
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "voter_id": self.voter_id,
            "model": self.model,
            "ranked_candidate_ids": list(self.ranked_candidate_ids),
            "rationale": self.rationale,
        }


@dataclass
class RoutingDecision:
    task_id: str
    selected_candidate_id: str
    selected_bundle_digest: str | None
    ranked_candidate_ids: list[str]
    weighted_scores: dict[str, float]
    similar_val_task_ids: list[str] = field(default_factory=list)
    ballots: list[VoterBallot] = field(default_factory=list)
    latency_ms: float = 0.0

    @property
    def top_k_candidate_ids(self) -> list[str]:
        return self.ranked_candidate_ids

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "selected_candidate_id": self.selected_candidate_id,
            "selected_bundle_digest": self.selected_bundle_digest,
            "ranked_candidate_ids": list(self.ranked_candidate_ids),
            "weighted_scores": dict(self.weighted_scores),
            "similar_val_task_ids": list(self.similar_val_task_ids),
            "ballots": [b.to_dict() for b in self.ballots],
            "latency_ms": round(self.latency_ms, 2),
        }


BundleResolverFn = Callable[[TaskSpec, str], tuple[str | None, RoutingDecision | None]]


@dataclass
class TaskEvalResult:
    task_id: str
    run_id: str | None = None
    session_id: str = ""
    bundle_digest: str | None = None
    passed: bool = False
    score: float = 0.0
    verify_exit_code: int = 0
    verify_stdout: str = ""
    verify_stderr: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    turns: int = 0
    tool_calls: int = 0
    workflow_rejections: int = 0
    final_workflow_state: str | None = None
    elapsed_ms: int = 0
    error: str | None = None
    group_key: str = ""
    domain: str = "coding"
    hydrated_prompt: str = ""
    routing_decision: RoutingDecision | None = None
    trial_index: int = 0

    @property
    def instance_score(self) -> float:
        return instance_score_from_result(self.passed, self.score)


@dataclass
class BundleEvalSummary:
    bundle_digest: str | None
    label: str
    layer_mode: LayerMode
    results: list[TaskEvalResult]
    runs_per_task: int = 1

    @property
    def num_tasks(self) -> int:
        return len(self.results)

    @property
    def num_unique_tasks(self) -> int:
        return len({r.task_id for r in self.results})

    @property
    def pass_rate(self) -> float:
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.passed) / len(self.results)

    @property
    def avg_at_k(self) -> float:
        return self.pass_rate

    @property
    def pass_at_k(self) -> float:
        if not self.results:
            return 0.0
        by_task: dict[str, bool] = {}
        for r in self.results:
            by_task[r.task_id] = by_task.get(r.task_id, False) or bool(r.passed)
        return sum(1 for ok in by_task.values() if ok) / max(1, len(by_task))

    @property
    def mean_score(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.score for r in self.results) / len(self.results)

    @property
    def mean_instance_score(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.instance_score for r in self.results) / len(self.results)

    @property
    def mean_total_tokens(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.total_tokens for r in self.results) / len(self.results)

    @property
    def mean_tokens(self) -> float:
        return self.mean_total_tokens

    @property
    def mean_turns(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.turns for r in self.results) / len(self.results)

    @property
    def mean_workflow_rejections(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.workflow_rejections for r in self.results) / len(self.results)

    def instance_score_map(self) -> dict[str, float]:
        out: dict[str, list[float]] = {}
        for r in self.results:
            out.setdefault(r.task_id, []).append(r.instance_score)
        return {tid: sum(vals) / len(vals) for tid, vals in out.items()}

    def routed_distribution(self) -> dict[str, int]:
        seen_tasks: set[str] = set()
        counts: dict[str, int] = {}
        for r in self.results:
            if r.routing_decision is None or r.task_id in seen_tasks:
                continue
            seen_tasks.add(r.task_id)
            cid = r.routing_decision.selected_candidate_id
            counts[cid] = counts.get(cid, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        k = max(1, int(self.runs_per_task))
        payload: dict[str, Any] = {
            "bundle_digest": self.bundle_digest,
            "label": self.label,
            "layer_mode": self.layer_mode,
            "num_tasks": self.num_tasks,
            "num_unique_tasks": self.num_unique_tasks,
            "runs_per_task": k,
            "pass_rate": round(self.pass_rate, 4),
            "pass_at_k": round(self.pass_at_k, 4),
            "avg_at_k": round(self.avg_at_k, 4),
            f"pass@{k}": round(self.pass_at_k, 4),
            f"avg@{k}": round(self.avg_at_k, 4),
            f"pass@{k}_pct": round(self.pass_at_k * 100.0, 2),
            f"avg@{k}_pct": round(self.avg_at_k * 100.0, 2),
            "mean_score": round(self.mean_score, 4),
            "mean_instance_score": round(self.mean_instance_score, 4),
            "mean_total_tokens": round(self.mean_total_tokens, 1),
            "mean_workflow_rejections": round(self.mean_workflow_rejections, 3),
            "routed_distribution": self.routed_distribution(),
            "results": [
                {
                    "task_id": r.task_id,
                    "group_key": r.group_key,
                    "domain": r.domain,
                    "run_id": r.run_id,
                    "bundle_digest": r.bundle_digest,
                    "passed": r.passed,
                    "score": round(r.score, 4),
                    "instance_score": round(r.instance_score, 4),
                    "total_tokens": r.total_tokens,
                    "turns": r.turns,
                    "tool_calls": r.tool_calls,
                    "workflow_rejections": r.workflow_rejections,
                    "final_workflow_state": r.final_workflow_state,
                    "verify_exit_code": r.verify_exit_code,
                    "error": r.error,
                    "trial_index": r.trial_index,
                    "routing_decision": r.routing_decision.to_dict() if r.routing_decision else None,
                }
                for r in self.results
            ],
        }
        return payload


# --- Longitudinal Full-Stream Trajectory & Failure Cluster Types ---


@dataclass
class StepDigest:
    step_index: int
    tool: str
    target_hint: str
    abstract_op: AbstractOpTag
    exit_code: int | None
    is_error: bool
    workflow_blocked: bool
    output_chars: int
    output_excerpt: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "tool": self.tool,
            "target_hint": self.target_hint,
            "abstract_op": self.abstract_op,
            "exit_code": self.exit_code,
            "is_error": self.is_error,
            "workflow_blocked": self.workflow_blocked,
            "output_chars": self.output_chars,
            "output_excerpt": self.output_excerpt,
        }


@dataclass
class TaskRoundRecord:
    task_id: str
    group_key: str
    domain: str
    round_idx: int
    bundle_id: str
    bundle_digest: str | None
    passed: bool
    score: float
    instance_score: float
    total_tokens: int
    turns: int
    tool_calls: int
    workflow_rejections: int
    final_workflow_state: str | None
    run_id: str | None
    prompt_preview: str
    steps: list[StepDigest]
    op_sequence: list[AbstractOpTag]
    failure_mode: str
    verifier_summary: str
    final_assistant_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "group_key": self.group_key,
            "domain": self.domain,
            "round_idx": self.round_idx,
            "bundle_id": self.bundle_id,
            "bundle_digest": self.bundle_digest,
            "passed": self.passed,
            "score": round(self.score, 4),
            "instance_score": round(self.instance_score, 4),
            "total_tokens": self.total_tokens,
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            "workflow_rejections": self.workflow_rejections,
            "final_workflow_state": self.final_workflow_state,
            "run_id": self.run_id,
            "prompt_preview": self.prompt_preview,
            "op_sequence": list(self.op_sequence),
            "failure_mode": self.failure_mode,
            "verifier_summary": self.verifier_summary,
            "final_assistant_text": self.final_assistant_text,
            "steps": [s.to_dict() for s in self.steps],
        }


@dataclass
class TaskTransitionDiff:
    task_id: str
    group_key: str
    domain: str
    round_idx: int
    bucket: TransitionBucket
    prev_record: TaskRoundRecord | None
    curr_record: TaskRoundRecord
    divergence_step: int | None
    score_delta: float
    token_delta: int
    error_shifted: bool
    added_ops: list[AbstractOpTag]
    removed_ops: list[AbstractOpTag]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "group_key": self.group_key,
            "domain": self.domain,
            "round_idx": self.round_idx,
            "bucket": self.bucket,
            "prev_failure_mode": self.prev_record.failure_mode if self.prev_record else None,
            "curr_failure_mode": self.curr_record.failure_mode,
            "prev_score": round(self.prev_record.instance_score, 4) if self.prev_record else None,
            "curr_score": round(self.curr_record.instance_score, 4),
            "score_delta": round(self.score_delta, 4),
            "token_delta": self.token_delta,
            "divergence_step": self.divergence_step,
            "error_shifted": self.error_shifted,
            "added_ops": list(self.added_ops),
            "removed_ops": list(self.removed_ops),
            "summary": self.summary,
        }


@dataclass
class FailureCluster:
    cluster_id: str
    failure_mode: str
    domain: str
    count: int
    fraction_of_stream: float
    task_ids: list[str]
    group_keys: list[str]
    transition_counts: dict[str, int]
    representative_task_ids: list[str]
    representative_run_ids: list[str]
    symptom_summary: str
    suggested_components: list[Component]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "failure_mode": self.failure_mode,
            "domain": self.domain,
            "count": self.count,
            "fraction_of_stream": round(self.fraction_of_stream, 4),
            "task_ids": self.task_ids,
            "group_keys": self.group_keys,
            "transition_counts": dict(self.transition_counts),
            "representative_task_ids": self.representative_task_ids,
            "representative_run_ids": self.representative_run_ids,
            "symptom_summary": self.symptom_summary,
            "suggested_components": list(self.suggested_components),
        }


@dataclass
class OrthogonalRepairDirection:
    """Task-disjoint orthogonal repair direction partitioning 100% of failed D_stream trajectories."""

    direction_id: str
    title: str
    archetype: OrthogonalArchetype
    domain: str
    cluster_ids: list[str]
    failure_modes: list[str]
    task_ids: list[str]
    group_keys: list[str]
    fraction_of_failed_stream: float
    fraction_of_total_stream: float
    transition_counts: dict[str, int]
    representative_task_ids: list[str]
    representative_run_ids: list[str]
    contrast_pairs: list[dict[str, Any]]
    symptom_summary: str
    target_components: list[Component]
    parent_candidate_id: str | None = None

    @property
    def count(self) -> int:
        return len(self.task_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "direction_id": self.direction_id,
            "title": self.title,
            "archetype": self.archetype,
            "domain": self.domain,
            "count": self.count,
            "cluster_ids": list(self.cluster_ids),
            "failure_modes": list(self.failure_modes),
            "task_ids": list(self.task_ids),
            "group_keys": list(self.group_keys),
            "fraction_of_failed_stream": round(self.fraction_of_failed_stream, 4),
            "fraction_of_total_stream": round(self.fraction_of_total_stream, 4),
            "transition_counts": dict(self.transition_counts),
            "representative_task_ids": list(self.representative_task_ids),
            "representative_run_ids": list(self.representative_run_ids),
            "contrast_pairs": list(self.contrast_pairs),
            "symptom_summary": self.symptom_summary,
            "target_components": list(self.target_components),
            "parent_candidate_id": self.parent_candidate_id,
        }


# --- C0/C1 Candidate, Prescreen, Sibling Pool & Pareto Gate Types ---


@dataclass
class PrescreenScore:
    proposal_id: str
    bundle_digest: str
    calls_inspected: int
    rerendered_observations: int
    mean_context_chars_delta: float
    compression_ratio: float
    workflow_active_ratio: float
    critical_step_alignment: float
    composite_score: float
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "bundle_digest": self.bundle_digest,
            "calls_inspected": self.calls_inspected,
            "rerendered_observations": self.rerendered_observations,
            "mean_context_chars_delta": self.mean_context_chars_delta,
            "compression_ratio": self.compression_ratio,
            "workflow_active_ratio": self.workflow_active_ratio,
            "critical_step_alignment": self.critical_step_alignment,
            "composite_score": self.composite_score,
            "notes": list(self.notes),
        }


@dataclass
class CandidateProposal:
    proposal_id: str
    rationale: str
    layer_mode: LayerMode
    target_clusters: list[str]
    parent_candidate_ids: list[str]
    parent_digest: str | None
    mutated_components: list[Component]
    step_mutated_components: list[Component]
    draft: BundleDraft
    bundle_digest: str | None = None
    origin_kind: Literal["cluster_mutation", "directional_mutation", "orthogonal_merge"] = "cluster_mutation"
    direction_id: str | None = None
    archetype: OrthogonalArchetype = "discovery_pagination_logic"
    target_run_ids: list[str] = field(default_factory=list)
    prescreen: PrescreenScore | None = None
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationTaskExemplar:
    task_id: str
    domain: str
    group_key: str
    hydrated_prompt: str
    candidate_outcomes: dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "domain": self.domain,
            "group_key": self.group_key,
            "hydrated_prompt": self.hydrated_prompt,
            "candidate_outcomes": dict(self.candidate_outcomes),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ValidationTaskExemplar:
        return cls(
            task_id=str(raw["task_id"]),
            domain=str(raw.get("domain", "coding")),
            group_key=str(raw.get("group_key", "")),
            hydrated_prompt=str(raw.get("hydrated_prompt") or raw.get("instruction_text") or ""),
            candidate_outcomes={str(k): bool(v) for k, v in (raw.get("candidate_outcomes") or {}).items()},
        )


@dataclass
class HarnessBehaviorProfile:
    candidate_id: str
    bundle_digest: str
    round_idx: int
    origin_kind: str = "seed"
    direction_id: str | None = None
    archetype: str | None = None
    mutated_components: list[Component] = field(default_factory=list)
    val_pass_rate: float = 0.0
    val_mean_score: float = 0.0
    passed_task_ids: list[str] = field(default_factory=list)
    failed_task_ids: list[str] = field(default_factory=list)
    group_pass_rates: dict[str, float] = field(default_factory=dict)
    mean_tokens: float = 0.0
    mean_turns: float = 0.0
    mean_workflow_rejections: float = 0.0
    dominant_op_sequences: list[str] = field(default_factory=list)
    workflow_summary: str = ""
    strengths_summary: str = ""
    failure_modes_summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "bundle_digest": self.bundle_digest,
            "round_idx": self.round_idx,
            "origin_kind": self.origin_kind,
            "direction_id": self.direction_id,
            "archetype": self.archetype,
            "mutated_components": list(self.mutated_components),
            "val_pass_rate": round(self.val_pass_rate, 4),
            "val_mean_score": round(self.val_mean_score, 4),
            "passed_task_ids": list(self.passed_task_ids),
            "failed_task_ids": list(self.failed_task_ids),
            "group_pass_rates": dict(self.group_pass_rates),
            "mean_tokens": round(self.mean_tokens, 1),
            "mean_turns": round(self.mean_turns, 2),
            "mean_workflow_rejections": round(self.mean_workflow_rejections, 3),
            "dominant_op_sequences": list(self.dominant_op_sequences),
            "workflow_summary": self.workflow_summary,
            "strengths_summary": self.strengths_summary,
            "failure_modes_summary": self.failure_modes_summary,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> HarnessBehaviorProfile:
        return cls(
            candidate_id=str(raw["candidate_id"]),
            bundle_digest=str(raw.get("bundle_digest") or ""),
            round_idx=int(raw.get("round_idx", 0)),
            origin_kind=str(raw.get("origin_kind", "seed")),
            direction_id=raw.get("direction_id"),
            archetype=raw.get("archetype"),
            mutated_components=list(raw.get("mutated_components") or []),
            val_pass_rate=float(raw.get("val_pass_rate", 0.0)),
            val_mean_score=float(raw.get("val_mean_score", raw.get("val_pass_rate", 0.0))),
            passed_task_ids=[str(x) for x in (raw.get("passed_task_ids") or [])],
            failed_task_ids=[str(x) for x in (raw.get("failed_task_ids") or [])],
            group_pass_rates={str(k): float(v) for k, v in (raw.get("group_pass_rates") or {}).items()},
            mean_tokens=float(raw.get("mean_tokens", 0.0)),
            mean_turns=float(raw.get("mean_turns", 0.0)),
            mean_workflow_rejections=float(raw.get("mean_workflow_rejections", 0.0)),
            dominant_op_sequences=[str(x) for x in (raw.get("dominant_op_sequences") or [])],
            workflow_summary=str(raw.get("workflow_summary", "")),
            strengths_summary=str(raw.get("strengths_summary", "")),
            failure_modes_summary=str(raw.get("failure_modes_summary", "")),
        )


@dataclass
class PoolCandidateEntry:
    candidate_id: str
    bundle_digest: str
    round_idx: int
    draft: BundleDraft
    profile: HarnessBehaviorProfile
    parent_ids: list[str] = field(default_factory=list)
    notes: str = ""

    @property
    def solved_val_task_ids(self) -> set[str]:
        return set(self.profile.passed_task_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "bundle_digest": self.bundle_digest,
            "round_idx": self.round_idx,
            "parent_ids": list(self.parent_ids),
            "notes": self.notes,
            "draft": self.draft.to_dict(),
            "profile": self.profile.to_dict(),
        }


@dataclass
class DualEvoArchiveEntry:
    candidate_id: str
    round_idx: int
    bundle_digest: str | None
    label: str
    layer_mode: LayerMode
    origin_kind: Literal["seed", "cluster_mutation", "directional_mutation", "orthogonal_merge"]
    parent_ids: list[str]
    parent_digests: list[str]
    target_clusters: list[str]
    mutated_components: list[Component]
    step_mutated_components: list[Component]
    rationale: str
    draft: BundleDraft
    pareto_summary: BundleEvalSummary
    direction_id: str | None = None
    archetype: OrthogonalArchetype | str | None = "seed"
    notes: str = ""
    instance_scores: dict[str, float] = field(default_factory=dict)
    prescreen: PrescreenScore | None = None
    promoted_as_round_base: bool = False
    val_summary: BundleEvalSummary | None = None
    test_summary: BundleEvalSummary | None = None


# --- Branch (2): Offline C2/C3 3-Tier Skills & Structured Experience Bank Types ---


@dataclass
class DistilledSkill:
    skill_id: str
    level: SkillLevel
    name: str
    domain: str
    c3_transferable: bool
    trigger_condition: str
    preconditions: list[str]
    anti_preconditions: list[str]
    procedure_steps: list[str]
    verification_check: str
    abstract_op_signature: list[AbstractOpTag]
    concrete_exemplar: str
    evidence_tier: EvidenceTier
    support_pass_count: int = 0
    verified_rescue_count: int = 0
    regression_penalty_count: int = 0
    unresolved_attempt_count: int = 0
    efficiency_upgrade_count: int = 0
    deprecated: bool = False
    confidence: float = 0.5
    source_task_ids: list[str] = field(default_factory=list)
    last_updated_round: int = 1
    revision_notes: list[str] = field(default_factory=list)

    def recompute_confidence(self) -> float:
        tier_base = {
            "cross_round_fail_to_pass": 0.78,
            "sibling_contrast": 0.65,
            "verified_pass": 0.58,
            "unverified_failure_diagnosis": 0.35,
        }[self.evidence_tier]
        pos_bonus = min(0.18, 0.03 * self.support_pass_count + 0.06 * self.verified_rescue_count)
        reg_penalty = 0.14 * self.regression_penalty_count
        raw = max(0.05, min(0.99, tier_base + pos_bonus - reg_penalty))
        self.confidence = round(raw, 4)
        self.deprecated = self.regression_penalty_count > max(1, self.support_pass_count + self.verified_rescue_count)
        return self.confidence

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "dualevo.skill/v1",
            "skill_id": self.skill_id,
            "level": self.level,
            "name": self.name,
            "domain": self.domain,
            "c3_transferable": self.c3_transferable,
            "trigger_condition": self.trigger_condition,
            "preconditions": list(self.preconditions),
            "anti_preconditions": list(self.anti_preconditions),
            "procedure_steps": list(self.procedure_steps),
            "verification_check": self.verification_check,
            "abstract_op_signature": list(self.abstract_op_signature),
            "concrete_exemplar": self.concrete_exemplar if not self.c3_transferable else self.concrete_exemplar[:400],
            "c2_index": {
                "domain": self.domain,
                "level": self.level,
                "trigger_condition": self.trigger_condition,
                "concrete_exemplar": self.concrete_exemplar,
            },
            "c3_index": {
                "eligible": self.c3_transferable and not self.deprecated,
                "level": self.level,
                "abstract_op_signature": list(self.abstract_op_signature),
                "delexicalized_procedure": list(self.procedure_steps) if self.c3_transferable else [],
                "anti_preconditions": list(self.anti_preconditions),
            },
            "evidence_tier": self.evidence_tier,
            "support_pass_count": self.support_pass_count,
            "verified_rescue_count": self.verified_rescue_count,
            "regression_penalty_count": self.regression_penalty_count,
            "unresolved_attempt_count": self.unresolved_attempt_count,
            "efficiency_upgrade_count": self.efficiency_upgrade_count,
            "deprecated": self.deprecated,
            "confidence": round(self.confidence, 4),
            "source_task_ids": list(self.source_task_ids[:32]),
            "last_updated_round": self.last_updated_round,
            "revision_notes": list(self.revision_notes),
        }


@dataclass
class DiagnosisStrategyPair:
    pair_id: str
    domain: str
    failure_mode: str
    evidence_tier: EvidenceTier
    trigger_signature: dict[str, Any] | str
    root_cause_diagnosis: str
    tool_strategy: str
    control_flow_strategy: str
    anti_pattern: str
    c2_view: dict[str, Any]
    c3_view: dict[str, Any]
    contrast_source: dict[str, Any]
    verified_resolution_count: int = 0
    sibling_support_count: int = 0
    unresolved_count: int = 0
    regression_count: int = 0
    confidence: float = 0.5
    source_task_ids: list[str] = field(default_factory=list)
    last_updated_round: int = 1
    revision_history: list[Any] = field(default_factory=list)

    def recompute_confidence(self) -> float:
        tier_base = {
            "cross_round_fail_to_pass": 0.82,
            "sibling_contrast": 0.68,
            "verified_pass": 0.60,
            "unverified_failure_diagnosis": 0.40,
        }[self.evidence_tier]
        gain = min(0.16, 0.05 * self.verified_resolution_count + 0.025 * self.sibling_support_count)
        pen = 0.12 * self.regression_count
        self.confidence = round(max(0.05, min(0.99, tier_base + gain - pen)), 4)
        return self.confidence

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "dualevo.experience_pair/v1",
            "pair_id": self.pair_id,
            "domain": self.domain,
            "failure_mode": self.failure_mode,
            "evidence_tier": self.evidence_tier,
            "trigger_signature": self.trigger_signature,
            "root_cause_diagnosis": self.root_cause_diagnosis,
            "tool_strategy": self.tool_strategy,
            "control_flow_strategy": self.control_flow_strategy,
            "anti_pattern": self.anti_pattern,
            "c2_view": dict(self.c2_view),
            "c3_view": dict(self.c3_view),
            "contrast_source": dict(self.contrast_source),
            "verified_resolution_count": self.verified_resolution_count,
            "sibling_support_count": self.sibling_support_count,
            "unresolved_count": self.unresolved_count,
            "regression_count": self.regression_count,
            "confidence": round(self.confidence, 4),
            "source_task_ids": list(self.source_task_ids[:48]),
            "last_updated_round": self.last_updated_round,
            "revision_history": list(self.revision_history),
        }
