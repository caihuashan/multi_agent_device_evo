"""Orthogonal-direction & cluster-scoped C0/C1 candidate proposer for DualEvo.

Supports:
  1. Task-disjoint `OrthogonalRepairDirection` full-component proposing across `C0 = (P, U, S)` and
     `C1 = (F, W)` for `AppWorld`, `DBBench`, and `SWE-Gym`.
  2. Keyed prompt sections (`<!-- direction:... -->`), direction-scoped skills (`skills/<slug>/SKILL.md`),
     additive per-tool guidance (`tools/<tool>.md`), named processor rules (`observation/processor.json`),
     and `lily.workflow/v2` (`workflow/workflow.ts`) gates so sibling directions remain modular.
  3. `OpenAICompatibleClusterProposer` backed by `gpt-6.2-sol` on `copilot-api` (`http://127.0.0.1:4141/v1`)
     with static bundle validation and deterministic fallback to `RuleBasedClusterProposer`.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Protocol

from dual_evo.model_retry import ModelCallError
from dual_evo.dsh_evidence import DshEvidence, GUIDANCE

from dual_evo.types import (
    BundleDraft,
    CandidateProposal,
    Component,
    DualEvoArchiveEntry,
    FailureCluster,
    LAYER_ALLOWED_COMPONENTS,
    LayerMode,
    OrthogonalArchetype,
    OrthogonalRepairDirection,
    SkillDraft,
    TaskRoundRecord,
    TaskTransitionDiff,
)
from dual_evo.validators import validate_bundle_draft


class ClusterProposerBackend(Protocol):
    def propose_candidates(
        self,
        *,
        round_idx: int,
        domain: str,
        layer_mode: LayerMode,
        seed_draft: BundleDraft,
        parent_entry: DualEvoArchiveEntry,
        clusters: list[FailureCluster],
        regressions: list[TaskTransitionDiff],
        records_by_task: dict[str, TaskRoundRecord],
        max_proposals: int,
        directions: list[OrthogonalRepairDirection] | None = None,
        memory_context: dict[str, Any] | None = None,
    ) -> list[CandidateProposal]: ...


def format_memory_guidance_section(
    memory_context: dict[str, Any] | None,
    *,
    direction: OrthogonalRepairDirection | None = None,
) -> str:
    """Format consolidated Lily C2/C3 MemoryBank signals for proposer co-evolution."""
    if not isinstance(memory_context, dict) or not memory_context.get("enabled"):
        return ""

    bank_id = str(memory_context.get("bank_id") or "")
    active_count = int(memory_context.get("active_count", 0))
    verified_count = int(memory_context.get("verified_count", 0))
    hypothesis_count = int(memory_context.get("hypothesis_count", 0))
    superseded_count = int(memory_context.get("superseded_count", 0))

    promo_items = list(memory_context.get("promotion_candidates") or [])
    offload_items = list(memory_context.get("dynamic_offload_topics") or [])
    blind_spots = list(memory_context.get("unresolved_hypotheses") or [])

    if direction is not None and direction.task_ids:
        dir_tasks = set(direction.task_ids)
        prioritized = [
            item for item in blind_spots
            if dir_tasks.intersection(item.get("task_ids") or [])
        ]
        other = [
            item for item in blind_spots
            if not dir_tasks.intersection(item.get("task_ids") or [])
        ]
        blind_spots = (prioritized + other)[:5]
    else:
        blind_spots = blind_spots[:5]

    lines = [
        f"Lily Consolidated C2/C3 Memory Context (bank=`{bank_id}`, active={active_count}, "
        f"verified={verified_count}, hypotheses={hypothesis_count}, superseded={superseded_count}):",
        "1. Promotion Candidates (verified cross-task invariants eligible to crystallize into general P/U/W guards):",
        json.dumps(promo_items[:5], ensure_ascii=False, indent=2),
        "2. Dynamic C2/C3 Offloaded Coverage (already retrieved at runtime via SearchPolicy; do NOT bloat P/S with narrow task/app trivia):",
        json.dumps(offload_items[:6], ensure_ascii=False),
        "3. Unresolved Hypothesis Blind Spots (recurring failures where dynamic memory alone was insufficient; prioritize structural P/U/S/F/W guardrails):",
        json.dumps(blind_spots, ensure_ascii=False, indent=2),
    ]
    return "\n".join(lines) + "\n\n"


def _attach_memory_guidance_evidence(
    proposals: list[CandidateProposal],
    memory_context: dict[str, Any] | None,
) -> list[CandidateProposal]:
    if not isinstance(memory_context, dict) or not memory_context.get("enabled"):
        return proposals
    summary_meta = {
        "bank_id": memory_context.get("bank_id"),
        "active_count": int(memory_context.get("active_count", 0)),
        "verified_count": int(memory_context.get("verified_count", 0)),
        "hypothesis_count": int(memory_context.get("hypothesis_count", 0)),
        "superseded_count": int(memory_context.get("superseded_count", 0)),
        "promotion_candidate_ids": [
            str(x.get("id")) for x in (memory_context.get("promotion_candidates") or [])[:6] if x.get("id")
        ],
        "unresolved_hypothesis_ids": [
            str(x.get("id")) for x in (memory_context.get("unresolved_hypotheses") or [])[:6] if x.get("id")
        ],
    }
    for prop in proposals:
        prop.evidence = dict(prop.evidence or {})
        prop.evidence["memory_guidance"] = dict(summary_meta)
    return proposals


_SECTION_RE = re.compile(
    r"<!--\s*dualevo:direction=([a-z0-9_-]+)\s*-->.*?(?=(?:<!--\s*dualevo:direction=[a-z0-9_-]+\s*-->)|\Z)",
    flags=re.DOTALL,
)


def upsert_prompt_section(existing: str | None, direction_key: str, section_body: str) -> str:
    """Insert or replace a keyed directional Markdown section without clobbering sibling sections."""
    block = f"<!-- dualevo:direction={direction_key} -->\n{section_body.strip()}"
    base = (existing or "").strip()
    if not base:
        return block

    found = False

    def _repl(match: re.Match[str]) -> str:
        nonlocal found
        if match.group(1) == direction_key:
            found = True
            return block + "\n\n"
        return match.group(0)

    updated = _SECTION_RE.sub(_repl, base).strip()
    if found:
        return updated
    return f"{base}\n\n{block}".strip()


def upsert_tool_guidance_bullet(existing: str | None, direction_key: str, guidance_line: str) -> str:
    """Insert or update a `[direction_key]` bullet in per-tool guidance."""
    tag = f"[{direction_key}]"
    clean_line = f"{tag} {guidance_line.strip()}"
    if not existing or not existing.strip():
        return clean_line
    lines = [ln.strip() for ln in existing.splitlines() if ln.strip()]
    replaced = False
    out: list[str] = []
    for ln in lines:
        if ln.startswith(tag):
            out.append(clean_line)
            replaced = True
        else:
            out.append(ln)
    if not replaced:
        out.append(clean_line)
    return "\n".join(out)


def merge_processor_specs(existing: dict[str, Any] | None, addition: dict[str, Any]) -> dict[str, Any]:
    """Merge named `lily.processor/v1` tool rules without duplicating rule names."""
    if not isinstance(existing, dict) or existing.get("format") != "lily.processor/v1":
        return copy.deepcopy(addition)
    merged = copy.deepcopy(existing)
    merged_tools = merged.setdefault("tools", {})
    for tool_name, rules in (addition.get("tools") or {}).items():
        if not isinstance(rules, list):
            continue
        cur_rules = list(merged_tools.get(tool_name) or [])
        by_name = {str(r.get("name")): idx for idx, r in enumerate(cur_rules) if isinstance(r, dict) and r.get("name")}
        for r in rules:
            if not isinstance(r, dict):
                continue
            r_name = str(r.get("name") or "")
            if r_name and r_name in by_name:
                cur_rules[by_name[r_name]] = copy.deepcopy(r)
            else:
                if r_name:
                    by_name[r_name] = len(cur_rules)
                cur_rules.append(copy.deepcopy(r))
        merged_tools[tool_name] = cur_rules
    desc_a = str(existing.get("description") or "").strip()
    desc_b = str(addition.get("description") or "").strip()
    if desc_b and desc_b not in desc_a:
        merged["description"] = f"{desc_a} | {desc_b}".strip(" |")
    return merged


# --- Domain Processor & Workflow Templates ---


def _appworld_discovery_processor_spec() -> dict[str, Any]:
    return {
        "format": "lily.processor/v1",
        "description": "Compact multi-page AppWorld API listing/pagination dumps (>45 lines & >1600 bytes) while preserving schema & page counts.",
        "tools": {
            "bash": [
                {
                    "name": "compact-appworld-pagination",
                    "when": {"outputLinesGt": 45, "outputBytesGt": 1600},
                    "steps": [
                        {"op": "stripAnsi"},
                        {"op": "collapseBlank"},
                        {"op": "truncateLines", "maxChars": 1000},
                        {"op": "headTail", "head": 30, "tail": 14},
                        {
                            "op": "note",
                            "text": "[processor: multi-page AppWorld listing compacted; trailing page & APPWORLD_STATUS preserved]",
                        },
                    ],
                }
            ]
        },
    }


def _appworld_processor_spec() -> dict[str, Any]:
    return {
        "format": "lily.processor/v1",
        "description": "Compact verbose AppWorld REPL dumps (>45 lines & >1600 bytes) while preserving trailing APPWORLD_STATUS.",
        "tools": {
            "bash": [
                {
                    "name": "compact-appworld-repl",
                    "when": {"outputLinesGt": 45, "outputBytesGt": 1600},
                    "steps": [
                        {"op": "stripAnsi"},
                        {"op": "collapseBlank"},
                        {"op": "truncateLines", "maxChars": 1000},
                        {"op": "headTail", "head": 28, "tail": 12},
                        {
                            "op": "note",
                            "text": "[processor: verbose AppWorld REPL output compacted; trailing APPWORLD_STATUS preserved]",
                        },
                    ],
                }
            ]
        },
    }


def _appworld_discovery_workflow_spec() -> str:
    return """import { defineWorkflow } from "lily-harness";

export default defineWorkflow({
  name: "appworld-discovery-pagination-coach",
  description: "AppWorld API discovery & pagination advisor tracking API-doc inspection and multi-page loops.",
  initialState: () => ({ phase: "discovering" as "discovering" | "paginating", docsChecked: false, paginated: false }),
  phase: (s) => s.phase,
  maxContinuations: 1,
  onExhausted: "allow",
  activeTools: () => ["bash", "read", "write", "edit"],
  prompt: ({ state }) => state.paginated
    ? "Multi-page AppWorld enumeration verified (`page_index` loop observed). Double-check filter predicates before finishing."
    : "Inspect AppWorld API contracts (`show_api_doc`) and iterate `page_index = 0, 1, ...` until an empty page `[]` is returned.",
  afterTool({ state, toolName, args, isError }) {
    const cmd = typeof args.command === "string" ? args.command : "";
    if (toolName === "bash" && isError) {
      return { append: "[Workflow Hint] Inspect traceback, check `apis.api_docs.show_api_doc(app, api)` for exact parameters, and verify auth tokens." };
    }
    const nextDocs = state.docsChecked || cmd.includes("show_api_doc") || cmd.includes("show_app_descriptions");
    const nextPag = state.paginated || cmd.includes("page_index");
    return {
      state: {
        phase: nextPag ? "paginating" : "discovering",
        docsChecked: nextDocs,
        paginated: nextPag,
      },
    };
  },
  beforeStop() {
    return undefined;
  },
});
"""


def _appworld_workflow_spec(max_continuations: int = 2) -> str:
    return f"""import {{ defineWorkflow }} from "lily-harness";

export default defineWorkflow({{
  name: "appworld-completion-gate",
  description: "AppWorld completion gate blocking premature stop until complete_task succeeds (`task_completed=true`).",
  initialState: () => ({{ phase: "working" as "working" | "completed", completed: false }}),
  phase: (s) => s.phase,
  maxContinuations: {max_continuations},
  onExhausted: "allow",
  activeTools: ({{ state }}) => state.completed ? ["bash", "read"] : ["bash", "read", "write", "edit"],
  prompt: ({{ state }}) => state.completed
    ? "AppWorld `complete_task` succeeded (`task_completed=true`). Summarize concisely and stop."
    : "Execute `python3 aw.py` and ensure `apis.supervisor.complete_task(...)` succeeds (`task_completed=true`) before stopping.",
  afterTool({{ toolName, isError, outputText, raw }}) {{
    const rawOut = raw && raw.tool === "bash" && typeof raw.output === "string" ? raw.output : outputText;
    if (toolName === "bash" && !isError && rawOut.includes("task_completed=true")) {{
      return {{ state: {{ phase: "completed", completed: true }} }};
    }}
    if (toolName === "bash" && isError) {{
      return {{ append: "[Workflow Hint] Inspect traceback and check `apis.api_docs.show_api_doc(app, api)` for exact parameter names." }};
    }}
    return undefined;
  }},
  beforeStop({{ state }}) {{
    if (!state.completed) {{
      return {{
        block: {{
          reason: "AppWorld task is not submitted yet (`task_completed=false`). Execute `python3 aw.py` and call `apis.supervisor.complete_task(answer=..., status='success')` before stopping.",
          prompt: "AppWorld task is not submitted yet (`task_completed=false`). Execute `python3 aw.py` and call `apis.supervisor.complete_task(answer=..., status='success')` before stopping.",
        }},
      }};
    }}
    return undefined;
  }},
}});
"""


def _dbbench_discovery_processor_spec() -> dict[str, Any]:
    return {
        "format": "lily.processor/v1",
        "description": "Compact large DBBench schema/SELECT result dumps (>45 lines & >1600 bytes) while keeping column headers & status.",
        "tools": {
            "bash": [
                {
                    "name": "compact-dbbench-schema-select",
                    "when": {"outputLinesGt": 45, "outputBytesGt": 1600},
                    "steps": [
                        {"op": "stripAnsi"},
                        {"op": "collapseBlank"},
                        {"op": "truncateLines", "maxChars": 900},
                        {"op": "headTail", "head": 28, "tail": 12},
                        {
                            "op": "note",
                            "text": "[processor: verbose SQL SELECT output compacted; header & DBBENCH_STATUS preserved]",
                        },
                    ],
                }
            ]
        },
    }


def _dbbench_processor_spec() -> dict[str, Any]:
    return {
        "format": "lily.processor/v1",
        "description": "Compact large DBBench SQL query dumps (>45 lines & >1600 bytes) while preserving DBBENCH_STATUS.",
        "tools": {
            "bash": [
                {
                    "name": "compact-dbbench-sql",
                    "when": {"outputLinesGt": 45, "outputBytesGt": 1600},
                    "steps": [
                        {"op": "stripAnsi"},
                        {"op": "collapseBlank"},
                        {"op": "truncateLines", "maxChars": 900},
                        {"op": "headTail", "head": 25, "tail": 10},
                        {
                            "op": "note",
                            "text": "[processor: verbose SQL result compacted; trailing DBBENCH_STATUS preserved]",
                        },
                    ],
                }
            ]
        },
    }


def _dbbench_discovery_workflow_spec() -> str:
    return """import { defineWorkflow } from "lily-harness";

export default defineWorkflow({
  name: "dbbench-schema-filter-coach",
  description: "DBBench schema-first advisor tracking `--describe` inspection and SQL identifier/filter accuracy.",
  initialState: () => ({ phase: "schema_check" as "schema_check" | "query_ready", described: false }),
  phase: (s) => s.phase,
  maxContinuations: 1,
  onExhausted: "allow",
  activeTools: () => ["bash", "read", "write", "edit"],
  prompt: ({ state }) => state.described
    ? 'Schema inspected (`--describe`). Double-quote reserved identifiers (`"order"`, `"rank"`) and verify exact WHERE status/region predicates.'
    : "Run `python3 db.py --describe` first to inspect exact table/column names, types, and status values before writing SQL.",
  afterTool({ state, toolName, args, isError }) {
    const cmd = typeof args.command === "string" ? args.command : "";
    if (toolName === "bash" && isError) {
      return { append: '[Workflow Hint] Run `python3 db.py --describe` and double-quote reserved SQL identifiers like `"order"` or `"rank"`.' };
    }
    if (toolName === "bash" && !isError && (cmd.includes("--describe") || cmd.includes("PRAGMA"))) {
      return { state: { phase: "query_ready", described: true } };
    }
    return { state };
  },
  beforeStop() {
    return undefined;
  },
});
"""


def _dbbench_workflow_spec(max_continuations: int = 2) -> str:
    return f"""import {{ defineWorkflow }} from "lily-harness";

export default defineWorkflow({{
  name: "dbbench-commit-gate",
  description: "DBBench commit gate blocking stop until `python3 db.py --commit` succeeds (`answer_committed=true`).",
  initialState: () => ({{ phase: "working" as "working" | "committed", committed: false }}),
  phase: (s) => s.phase,
  maxContinuations: {max_continuations},
  onExhausted: "allow",
  activeTools: ({{ state }}) => state.committed ? ["bash", "read"] : ["bash", "read", "write", "edit"],
  prompt: ({{ state }}) => state.committed
    ? "DBBench answer committed (`answer_committed=true`). Summarize concisely and stop."
    : 'Ensure your final SQL result or DML completion is committed via `python3 db.py --commit "..."` before stopping.',
  afterTool({{ toolName, isError, outputText, raw }}) {{
    const rawOut = raw && raw.tool === "bash" && typeof raw.output === "string" ? raw.output : outputText;
    if (toolName === "bash" && !isError && rawOut.includes("answer_committed=true")) {{
      return {{ state: {{ phase: "committed", committed: true }} }};
    }}
    if (toolName === "bash" && isError) {{
      return {{ append: '[Workflow Hint] Run `python3 db.py --describe` and double-quote reserved identifiers like `"order"` or `"rank"`.' }};
    }}
    return undefined;
  }},
  beforeStop({{ state }}) {{
    if (!state.committed) {{
      return {{
        block: {{
          reason: 'Final DBBench answer is not committed (`answer_committed=false`). Run `python3 db.py --commit "<final_answer>"` before stopping.',
          prompt: 'Final DBBench answer is not committed (`answer_committed=false`). Run `python3 db.py --commit "<final_answer>"` before stopping.',
        }},
      }};
    }}
    return undefined;
  }},
}});
"""


def _swe_gym_discovery_processor_spec() -> dict[str, Any]:
    return {
        "format": "lily.processor/v1",
        "description": "Compact large source search/diff outputs (>60 lines & >2000 bytes) while keeping context & assertion tails.",
        "tools": {
            "bash": [
                {
                    "name": "compact-swegym-search",
                    "when": {"outputLinesGt": 60, "outputBytesGt": 2000},
                    "steps": [
                        {"op": "stripAnsi"},
                        {"op": "collapseBlank"},
                        {"op": "truncateLines", "maxChars": 1000},
                        {"op": "headTail", "head": 30, "tail": 16},
                        {
                            "op": "note",
                            "text": "[processor: verbose search/traceback output compacted; key context preserved]",
                        },
                    ],
                }
            ]
        },
    }


def _swe_gym_processor_spec() -> dict[str, Any]:
    return {
        "format": "lily.processor/v1",
        "description": "Compact verbose unittest/pytest tracebacks while preserving failure assertions and summary.",
        "tools": {
            "bash": [
                {
                    "name": "compact-test-runner",
                    "when": {"outputLinesGt": 60, "outputBytesGt": 2000},
                    "steps": [
                        {"op": "stripAnsi"},
                        {"op": "collapseBlank"},
                        {"op": "truncateLines", "maxChars": 1000},
                        {"op": "headTail", "head": 28, "tail": 18},
                        {
                            "op": "note",
                            "text": "[processor: verbose test traceback compacted; assertion tail preserved]",
                        },
                    ],
                }
            ]
        },
    }


def _swe_gym_discovery_workflow_spec() -> str:
    return """import { defineWorkflow } from "lily-harness";

export default defineWorkflow({
  name: "swe-gym-edge-case-coach",
  description: "SWE-Gym context-reading & edge-case isolation advisor (`deepcopy`, `math.isnan`, boundary checks).",
  initialState: () => ({ phase: "reading" as "reading" | "patching", readFiles: false }),
  phase: (s) => s.phase,
  maxContinuations: 1,
  onExhausted: "allow",
  activeTools: () => ["bash", "read", "write", "edit"],
  prompt: ({ state }) => state.readFiles
    ? "Source inspected. Guard mutable nested defaults (`copy.deepcopy`), filter `math.isnan` before weighting, and check empty/boundary inputs."
    : "Read target source modules and `test_*.py` suites first to identify edge-case contracts (`NaN`, nested dict mutation, empty inputs).",
  afterTool({ state, toolName, isError }) {
    if (toolName === "read") {
      return { state: { phase: "patching", readFiles: true } };
    }
    if (isError) {
      return { append: "[Workflow Hint] Re-read failing test assertions carefully; check `math.isnan` denominator handling and `copy.deepcopy` isolation." };
    }
    return { state };
  },
  beforeStop() {
    return undefined;
  },
});
"""


def _swe_gym_workflow_spec(max_continuations: int = 2) -> str:
    return f"""import {{ defineWorkflow }} from "lily-harness";

export default defineWorkflow({{
  name: "swe-gym-edit-test-gate",
  description: "SWE-Gym edit-then-test gate preventing unverified stops while edits remain untested.",
  initialState: () => ({{ phase: "inspect_and_edit" as "inspect_and_edit" | "verified", verified: false }}),
  phase: (s) => s.phase,
  maxContinuations: {max_continuations},
  onExhausted: "allow",
  activeTools: () => ["bash", "read", "write", "edit"],
  prompt: ({{ state }}) => state.verified
    ? "Test suite passed! If you make any further edits, re-run tests; otherwise summarize your fix and stop."
    : "After editing repository files, run `python3 -m unittest discover -v` (or `pytest`) and verify exit code 0 before stopping.",
  afterTool({{ toolName, args, isError, probe }}) {{
    if (toolName === "edit" || toolName === "write" || probe?.mutatedWorkspace) {{
      return {{ state: {{ phase: "inspect_and_edit", verified: false }} }};
    }}
    const cmd = typeof args.command === "string" ? args.command : "";
    if (toolName === "bash" && !isError && (probe?.testsPassed === true || /(unittest|pytest)/i.test(cmd))) {{
      return {{ state: {{ phase: "verified", verified: true }} }};
    }}
    return undefined;
  }},
  beforeStop({{ state }}) {{
    if (!state.verified) {{
      return {{
        block: {{
          reason: "Repository changes have not been verified by a passing test command yet. Run `python3 -m unittest` (or `pytest`) and ensure exit code 0 before stopping.",
          prompt: "Repository changes have not been verified by a passing test command yet. Run `python3 -m unittest` (or `pytest`) and ensure exit code 0 before stopping.",
        }},
      }};
    }}
    return undefined;
  }},
}});
"""


def _synthesize_default_directions_from_clusters(
    round_idx: int,
    domain: str,
    clusters: list[FailureCluster],
) -> list[OrthogonalRepairDirection]:
    """Build task-disjoint `OrthogonalRepairDirection`s directly from `FailureCluster`s when `directions` wasn't passed."""
    if not clusters:
        return []

    by_arch: dict[OrthogonalArchetype, list[FailureCluster]] = {}
    seen_tasks: set[str] = set()
    task_map: dict[OrthogonalArchetype, list[str]] = {}
    for fc in clusters:
        if fc.failure_mode in {
            "unsubmitted_task_termination",
            "uncommitted_sql_answer",
            "premature_stop_without_tests",
            "workflow_guard_deadlock",
            "no_code_patch_generated",
            "turn_or_time_budget_exhausted",
        }:
            arch: OrthogonalArchetype = "submission_commit_verification_gate"
        else:
            arch = "discovery_pagination_logic"
        disjoint_tids = [t for t in fc.task_ids if t not in seen_tasks]
        if not disjoint_tids and fc.task_ids:
            continue
        seen_tasks.update(disjoint_tids)
        by_arch.setdefault(arch, []).append(fc)
        task_map.setdefault(arch, []).extend(disjoint_tids)

    total_failed = max(1, sum(len(v) for v in task_map.values()))
    out: list[OrthogonalRepairDirection] = []
    for idx, (arch, fcs) in enumerate(sorted(by_arch.items(), key=lambda kv: (-len(task_map[kv[0]]), kv[0]))):
        tids = task_map[arch]
        rep_tasks: list[str] = []
        rep_runs: list[str] = []
        tr_counts: dict[str, int] = {}
        grp_keys: set[str] = set()
        for fc in fcs:
            grp_keys.update(fc.group_keys)
            for k, v in fc.transition_counts.items():
                tr_counts[k] = tr_counts.get(k, 0) + v
            for rt in fc.representative_task_ids:
                if rt in tids and rt not in rep_tasks and len(rep_tasks) < 3:
                    rep_tasks.append(rt)
            for rr in fc.representative_run_ids:
                if rr not in rep_runs and len(rep_runs) < 3:
                    rep_runs.append(rr)
        out.append(
            OrthogonalRepairDirection(
                direction_id=f"r{round_idx}_dir{idx + 1:02d}_{arch}",
                title=(
                    "Mandatory Submission, Commit & Test-Verification Gate"
                    if arch == "submission_commit_verification_gate"
                    else "Exhaustive Discovery, Pagination, Filter & Edge-Case Logic"
                ),
                archetype=arch,
                domain=domain,
                cluster_ids=[fc.cluster_id for fc in fcs],
                failure_modes=[fc.failure_mode for fc in fcs],
                task_ids=tids,
                group_keys=sorted(grp_keys),
                fraction_of_failed_stream=round(len(tids) / total_failed, 4),
                fraction_of_total_stream=round(sum(fc.fraction_of_stream for fc in fcs), 4),
                transition_counts=tr_counts,
                representative_task_ids=rep_tasks,
                representative_run_ids=rep_runs,
                contrast_pairs=[],
                symptom_summary=" || ".join(fc.symptom_summary for fc in fcs if fc.symptom_summary)[:600],
                target_components=(
                    ["W", "P", "U", "S", "F"]
                    if arch == "submission_commit_verification_gate"
                    else ["P", "S", "U", "F"]
                ),
            )
        )
    return out


class RuleBasedClusterProposer:
    """Synthesizes orthogonal direction-scoped `C0=(P,U,S)` and `C1=(F,W)` specialists across all 3 benchmarks."""

    def build_directional_proposal(
        self,
        *,
        round_idx: int,
        domain: str,
        layer_mode: LayerMode,
        seed_draft: BundleDraft,
        parent_entry: DualEvoArchiveEntry,
        direction: OrthogonalRepairDirection,
        regressions: list[TaskTransitionDiff],
    ) -> CandidateProposal | None:
        allowed = LAYER_ALLOWED_COMPONENTS[layer_mode]
        if not allowed:
            return None

        has_wf_deadlock = "workflow_guard_deadlock" in direction.failure_modes or any(
            d.curr_record.workflow_rejections >= 2 for d in regressions
        )
        max_continuations = 1 if has_wf_deadlock else 2

        draft = parent_entry.draft.clone()
        step_comps: list[Component] = []
        arch = direction.archetype

        is_gate_direction = arch in {
            "submission_commit_verification_gate",
            "context_observation_compaction",
        }

        if not is_gate_direction:
            # Orthogonal Direction A: Discovery / Pagination / SQL Schema+Filter / SWE Edge-Case Specialist
            dir_key = "discovery_logic"
            if allowed & {"P", "U", "S"}:
                if domain == "appworld":
                    if "P" in allowed:
                        draft.attached_prompt = upsert_prompt_section(
                            draft.attached_prompt,
                            dir_key,
                            (
                                "## AppWorld API Discovery & Exhaustive Pagination Protocol\n"
                                "1. **Discover APIs First**: Run `python3 aw.py` to inspect `apis.api_docs.show_app_descriptions()` "
                                "and `apis.api_docs.show_api_doc(app, api)` before invoking unfamiliar methods.\n"
                                "2. **Authenticate Explicitly**: Load credentials from `apis.supervisor.show_profile()` and "
                                "`apis.supervisor.show_account_passwords()`.\n"
                                "3. **Exhaustive Pagination**: Loop `page_index = 0, 1, 2, ...` until an empty page `[]` is returned; "
                                "never stop at `page_index=0`, and verify exact direction/genre/status filters."
                            ),
                        )
                        step_comps.append("P")
                    if "U" in allowed:
                        draft.tool_guidance["bash"] = upsert_tool_guidance_bullet(
                            draft.tool_guidance.get("bash"),
                            dir_key,
                            "Use `python3 aw.py - <<'PY' ... PY` to inspect `show_api_doc` and loop `page_index = 0, 1, ...` until `not page`.",
                        )
                        step_comps.append("U")
                    if "S" in allowed:
                        draft.skills["appworld-discovery-pagination"] = SkillDraft(
                            name="appworld-discovery-pagination",
                            description="Checklist for AppWorld API contract discovery, auth login, and exhaustive page_index pagination.",
                            body_markdown=(
                                "# AppWorld Discovery & Pagination Checklist\n\n"
                                "- Inspect `apis.api_docs.show_api_doc(app, api)` before calling unfamiliar endpoints.\n"
                                "- Iterate `page_index = 0, 1, ...` until `not page` (`[]`).\n"
                                "- Verify exact filter predicates (`direction == 'received'`, `genre`, case-insensitive note match)."
                            ),
                        )
                        step_comps.append("S")
                elif domain == "dbbench":
                    if "P" in allowed:
                        draft.attached_prompt = upsert_prompt_section(
                            draft.attached_prompt,
                            dir_key,
                            (
                                "## DBBench SQL Verification & Schema Filter Protocol\n"
                                "1. **Inspect Schema First**: Always run `python3 db.py --describe` (or `PRAGMA table_info(...)`) "
                                "before writing SQL.\n"
                                "2. **Quote Reserved Identifiers & Verify Filters**: Double-quote reserved column/table names such as "
                                "`\"order\"`, `\"group\"`, or `\"rank\"`, verify exact `WHERE` predicates (`status='settled'`, `region`), "
                                "and guard `AVG`/`SUM`/`COUNT` against `NULL`s and duplicates."
                            ),
                        )
                        step_comps.append("P")
                    if "U" in allowed:
                        draft.tool_guidance["bash"] = upsert_tool_guidance_bullet(
                            draft.tool_guidance.get("bash"),
                            dir_key,
                            "Run `python3 db.py --describe` first and validate exact `WHERE` filter values via `python3 db.py --sql \"SELECT ...\"`.",
                        )
                        step_comps.append("U")
                    if "S" in allowed:
                        draft.skills["dbbench-schema-and-quoting"] = SkillDraft(
                            name="dbbench-schema-and-quoting",
                            description="SQLite/MySQL schema inspection, reserved-keyword double-quoting, and WHERE predicate verification.",
                            body_markdown=(
                                "# DBBench Schema & Filter Checklist\n\n"
                                "- Inspect exact column names, enum values, and types via `python3 db.py --describe`.\n"
                                "- Double-quote reserved SQL words (`\"order\"`, `\"rank\"`).\n"
                                "- Audit every `WHERE` filter predicate (`status`, `region`, `NULL` handling) before aggregating."
                            ),
                        )
                        step_comps.append("S")
                else:
                    if "P" in allowed:
                        draft.attached_prompt = upsert_prompt_section(
                            draft.attached_prompt,
                            dir_key,
                            (
                                "## SWE-Gym Repository Bugfix & Edge-Case Protocol\n"
                                "1. **Read Source & Tests First**: Inspect target modules and existing `test_*.py` suites completely.\n"
                                "2. **Audit Edge Cases & Mutation Safety**: Guard nested defaults with `copy.deepcopy`, filter `math.isnan` "
                                "values from both numerator and denominator before arithmetic, and check empty/boundary (`>=` vs `>`) inputs."
                            ),
                        )
                        step_comps.append("P")
                    if "U" in allowed:
                        draft.tool_guidance["edit"] = upsert_tool_guidance_bullet(
                            draft.tool_guidance.get("edit"),
                            dir_key,
                            "Preserve public function signatures, isolate nested dicts via `copy.deepcopy`, and filter `math.isnan` in both numerator and denominator.",
                        )
                        draft.tool_guidance["read"] = upsert_tool_guidance_bullet(
                            draft.tool_guidance.get("read"),
                            dir_key,
                            "Read both implementation files and `tests/test_*.py` before editing code.",
                        )
                        step_comps.append("U")
                    if "S" in allowed:
                        draft.skills["swe-edge-case-audit"] = SkillDraft(
                            name="swe-edge-case-audit",
                            description="Checklist for mutation isolation (deepcopy), NaN denominator filtering, and boundary input guards.",
                            body_markdown=(
                                "# SWE-Gym Edge-Case Audit\n\n"
                                "- Isolate mutable nested dictionaries/lists with `copy.deepcopy`.\n"
                                "- Filter `math.isnan(v)` from both weighted sums and weight denominators.\n"
                                "- Guard empty inputs and zero/negative weight boundaries with `ValueError`."
                            ),
                        )
                        step_comps.append("S")

            if allowed & {"F", "W"}:
                if "F" in allowed:
                    add_proc = (
                        _appworld_discovery_processor_spec()
                        if domain == "appworld"
                        else (_dbbench_discovery_processor_spec() if domain == "dbbench" else _swe_gym_discovery_processor_spec())
                    )
                    draft.processor = merge_processor_specs(draft.processor, add_proc)
                    step_comps.append("F")
                if "W" in allowed and not draft.workflow:
                    draft.workflow = (
                        _appworld_discovery_workflow_spec()
                        if domain == "appworld"
                        else (_dbbench_discovery_workflow_spec() if domain == "dbbench" else _swe_gym_discovery_workflow_spec())
                    )
                    step_comps.append("W")
        else:
            # Orthogonal Direction B: Submission / Commit / Test-Verification Stop-Gate Specialist
            dir_key = "completion_gate"
            if allowed & {"P", "U", "S"}:
                if domain == "appworld":
                    if "P" in allowed:
                        draft.attached_prompt = upsert_prompt_section(
                            draft.attached_prompt,
                            dir_key,
                            (
                                "## AppWorld Mandatory Submission & State Completion Protocol\n"
                                "1. **Verify Target Mutations**: Confirm every requested item/task state change succeeded.\n"
                                "2. **Mandatory Submission**: Always call `apis.supervisor.complete_task(answer=..., status='success')` "
                                "and confirm `[APPWORLD_STATUS: task_completed=true]` before stopping."
                            ),
                        )
                        step_comps.append("P")
                    if "U" in allowed:
                        draft.tool_guidance["bash"] = upsert_tool_guidance_bullet(
                            draft.tool_guidance.get("bash"),
                            dir_key,
                            "Never end an AppWorld session without calling `apis.supervisor.complete_task(answer=..., status='success')` and seeing `task_completed=true`.",
                        )
                        step_comps.append("U")
                    if "S" in allowed:
                        draft.skills["appworld-mandatory-submission"] = SkillDraft(
                            name="appworld-mandatory-submission",
                            description="Checklist ensuring AppWorld state mutations finish with supervisor.complete_task.",
                            body_markdown=(
                                "# AppWorld Submission Gate Checklist\n\n"
                                "- Format the final scalar/count string expected by the user instruction.\n"
                                "- Invoke `apis.supervisor.complete_task(answer=str(ans), status='success')`.\n"
                                "- Verify `[APPWORLD_STATUS: task_completed=true]` in bash stdout before stopping."
                            ),
                        )
                        step_comps.append("S")
                elif domain == "dbbench":
                    if "P" in allowed:
                        draft.attached_prompt = upsert_prompt_section(
                            draft.attached_prompt,
                            dir_key,
                            (
                                "## DBBench Mandatory Commit & Answer Finalization Protocol\n"
                                "1. **Verify Affected Rows / Scalar Format**: After `SELECT`, `INSERT`, `UPDATE`, or `DELETE`, check row counts and scalar formatting.\n"
                                "2. **Mandatory Commit**: Always execute `python3 db.py --commit \"<final_answer>\"` "
                                "(`answer_committed=true`, using `'DONE'` for pure DML tasks) before stopping."
                            ),
                        )
                        step_comps.append("P")
                    if "U" in allowed:
                        draft.tool_guidance["bash"] = upsert_tool_guidance_bullet(
                            draft.tool_guidance.get("bash"),
                            dir_key,
                            "Always finalize DBBench sessions by running `python3 db.py --commit \"<final_answer>\"` until `answer_committed=true`.",
                        )
                        step_comps.append("U")
                    if "S" in allowed:
                        draft.skills["dbbench-mandatory-commit"] = SkillDraft(
                            name="dbbench-mandatory-commit",
                            description="Checklist ensuring every SQL query or DML mutation is finalized via db.py --commit.",
                            body_markdown=(
                                "# DBBench Mandatory Commit Checklist\n\n"
                                "- For `SELECT` tasks, commit the exact scalar/value via `python3 db.py --commit \"<ans>\"`.\n"
                                "- For `INSERT`/`UPDATE`/`DELETE` tasks, commit `'DONE'` via `python3 db.py --commit 'DONE'`.\n"
                                "- Confirm `answer_committed=true` before stopping."
                            ),
                        )
                        step_comps.append("S")
                else:
                    if "P" in allowed:
                        draft.attached_prompt = upsert_prompt_section(
                            draft.attached_prompt,
                            dir_key,
                            (
                                "## SWE-Gym Mandatory Test Verification Protocol\n"
                                "1. **Never Stop Unverified**: Every `write` or `edit` change invalidates prior test runs.\n"
                                "2. **Mandatory Test Verification**: Run `python3 -m unittest discover -v` (or `pytest`) after every edit "
                                "and only stop when exit code is 0."
                            ),
                        )
                        step_comps.append("P")
                    if "U" in allowed:
                        draft.tool_guidance["bash"] = upsert_tool_guidance_bullet(
                            draft.tool_guidance.get("bash"),
                            dir_key,
                            "Run `python3 -m unittest discover -v` after every `edit`/`write` operation and verify exit code 0 before stopping.",
                        )
                        step_comps.append("U")
                    if "S" in allowed:
                        draft.skills["swe-test-verification-gate"] = SkillDraft(
                            name="swe-test-verification-gate",
                            description="Checklist enforcing post-edit unittest/pytest execution before session stop.",
                            body_markdown=(
                                "# SWE-Gym Test Verification Gate\n\n"
                                "- Re-run `python3 -m unittest discover -v` after every file modification.\n"
                                "- Inspect tracebacks if exit code != 0 and re-verify before stopping."
                            ),
                        )
                        step_comps.append("S")

            if allowed & {"F", "W"}:
                if "F" in allowed:
                    add_proc = (
                        _appworld_processor_spec()
                        if domain == "appworld"
                        else (_dbbench_processor_spec() if domain == "dbbench" else _swe_gym_processor_spec())
                    )
                    draft.processor = merge_processor_specs(draft.processor, add_proc)
                    step_comps.append("F")
                if "W" in allowed:
                    draft.workflow = (
                        _appworld_workflow_spec(max_continuations)
                        if domain == "appworld"
                        else (_dbbench_workflow_spec(max_continuations) if domain == "dbbench" else _swe_gym_workflow_spec(max_continuations))
                    )
                    step_comps.append("W")

        draft.enforce_layer_mask(seed_draft, layer_mode)
        step_dedup = list(dict.fromkeys(step_comps))
        return CandidateProposal(
            proposal_id=f"{direction.direction_id}_specialist",
            rationale=(
                f"Round {round_idx} orthogonal specialist for `{direction.title}` "
                f"(disjoint tasks={len(direction.task_ids)}, modes={direction.failure_modes}, "
                f"contrast_pairs={len(direction.contrast_pairs)})."
            ),
            layer_mode=layer_mode,
            target_clusters=list(direction.cluster_ids),
            parent_candidate_ids=[parent_entry.candidate_id],
            parent_digest=parent_entry.bundle_digest,
            mutated_components=seed_draft.diff_components(draft),
            step_mutated_components=step_dedup or parent_entry.draft.diff_components(draft),
            draft=draft,
            origin_kind="directional_mutation",
            direction_id=direction.direction_id,
            archetype=direction.archetype,
            target_run_ids=list(direction.representative_run_ids),
            evidence={
                "direction_id": direction.direction_id,
                "archetype": direction.archetype,
                "disjoint_task_ids": list(direction.task_ids),
                "contrast_pairs": list(direction.contrast_pairs),
            },
        )

    def propose_directional_candidates(
        self,
        *,
        round_idx: int,
        domain: str,
        layer_mode: LayerMode,
        seed_draft: BundleDraft,
        parent_entry: DualEvoArchiveEntry,
        directions: list[OrthogonalRepairDirection],
        regressions: list[TaskTransitionDiff],
        max_proposals: int,
    ) -> list[CandidateProposal]:
        allowed = LAYER_ALLOWED_COMPONENTS[layer_mode]
        if not allowed:
            return []

        proposals: list[CandidateProposal] = []
        for direction in directions:
            prop = self.build_directional_proposal(
                round_idx=round_idx,
                domain=domain,
                layer_mode=layer_mode,
                seed_draft=seed_draft,
                parent_entry=parent_entry,
                direction=direction,
                regressions=regressions,
            )
            if prop is not None:
                proposals.append(prop)
            if len(proposals) >= max_proposals:
                break

        return proposals[:max_proposals]

    def propose_candidates(
        self,
        *,
        round_idx: int,
        domain: str,
        layer_mode: LayerMode,
        seed_draft: BundleDraft,
        parent_entry: DualEvoArchiveEntry,
        clusters: list[FailureCluster],
        regressions: list[TaskTransitionDiff],
        records_by_task: dict[str, TaskRoundRecord],
        max_proposals: int,
        directions: list[OrthogonalRepairDirection] | None = None,
        memory_context: dict[str, Any] | None = None,
    ) -> list[CandidateProposal]:
        allowed = LAYER_ALLOWED_COMPONENTS[layer_mode]
        if not allowed:
            return []

        eff_directions = (
            directions
            if directions is not None
            else _synthesize_default_directions_from_clusters(round_idx, domain, clusters)
        )
        proposals = self.propose_directional_candidates(
            round_idx=round_idx,
            domain=domain,
            layer_mode=layer_mode,
            seed_draft=seed_draft,
            parent_entry=parent_entry,
            directions=eff_directions,
            regressions=regressions,
            max_proposals=max_proposals,
        )
        if proposals:
            return _attach_memory_guidance_evidence(proposals[:max_proposals], memory_context)

        # Fallback refinement when 0 failures occurred on D_stream
        fallback_dir = OrthogonalRepairDirection(
            direction_id=f"r{round_idx}_dir01_submission_commit_verification_gate",
            title="Verification & Protocol Tightening",
            archetype="submission_commit_verification_gate",
            domain=domain,
            cluster_ids=[],
            failure_modes=["stream_refinement"],
            task_ids=[],
            group_keys=[],
            fraction_of_failed_stream=0.0,
            fraction_of_total_stream=0.0,
            transition_counts={},
            representative_task_ids=[],
            representative_run_ids=[],
            contrast_pairs=[],
            symptom_summary="Zero-failure refinement pass.",
            target_components=["P", "U", "S", "F", "W"],
            parent_candidate_id=parent_entry.candidate_id,
        )
        prop = self.build_directional_proposal(
            round_idx=round_idx,
            domain=domain,
            layer_mode=layer_mode,
            seed_draft=seed_draft,
            parent_entry=parent_entry,
            direction=fallback_dir,
            regressions=regressions,
        )
        return _attach_memory_guidance_evidence([prop] if prop is not None else [], memory_context)


class OpenAICompatibleClusterProposer:
    """LLM-backed orthogonal-direction proposer hardcoded to `gpt-6.2-sol` on `copilot-api` (`http://127.0.0.1:4141/v1`)."""

    def propose_from_stream(self, current, previous, parent, seed, round_idx, limit):
        from dual_evo.contrast import propose

        return propose(self, current, previous, parent, seed, round_idx, limit)

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str = "gpt-6.2-sol",
        timeout_sec: float = 180.0,
        dsh_summary: Path | None = None,
    ) -> None:
        from dual_evo.copilot_proxy import (
            FIXED_PROPOSAL_MODEL,
            is_copilot_proxy_url,
            resolve_copilot_proxy,
        )

        self.model = model or FIXED_PROPOSAL_MODEL
        if not base_url or (is_copilot_proxy_url(base_url) and (not api_key or api_key == "EMPTY")):
            ep = resolve_copilot_proxy(base_url=base_url or None, api_key=api_key)
            self.base_url = ep.base_url.rstrip("/")
            self.api_key = ep.api_key
            self.key_source = ep.key_source
        else:
            self.base_url = base_url.rstrip("/")
            self.api_key = api_key or "EMPTY"
            self.key_source = "explicit"
        self.dsh = DshEvidence(dsh_summary) if dsh_summary else None
        self.timeout_sec = timeout_sec
        self.fallback = RuleBasedClusterProposer()

    def _refine_directional_proposal_via_llm(
        self,
        *,
        round_idx: int,
        domain: str,
        layer_mode: LayerMode,
        seed_draft: BundleDraft,
        parent_entry: DualEvoArchiveEntry,
        direction: OrthogonalRepairDirection,
        regressions: list[TaskTransitionDiff],
        base_proposal: CandidateProposal,
        memory_context: dict[str, Any] | None = None,
    ) -> CandidateProposal:
        allowed = LAYER_ALLOWED_COMPONENTS[layer_mode]
        if not allowed:
            return base_proposal

        dir_key = (
            "completion_gate"
            if direction.archetype in {"submission_commit_verification_gate", "context_observation_compaction"}
            else "discovery_logic"
        )
        reg_digest = [r.summary for r in regressions[:4]]
        memory_section = format_memory_guidance_section(memory_context, direction=direction)
        stream_packet = (memory_context or {}).get("stream_directions", {}).get(direction.direction_id)
        two_stage = bool(stream_packet and stream_packet.get("two_stage"))
        lily_native_two_stage = bool(two_stage and stream_packet.get("memory_backend") == "lily")
        scope = "OrthogonalRepairDirection (strictly disjoint from sibling directions)"
        resource_instruction = ""
        if two_stage:
            dir_key = direction.direction_id
            scope = "Evidence-selected repair question"
            cardinality_rule = (
                "Choose one or more coordinated allowed resource fields (prefer minimal focused edits), "
                if lily_native_two_stage
                else "Choose exactly ONE allowed resource field, "
            )
            resource_instruction = (
                "Compare the supplied step excerpts and grades with the current resource text. "
                "Inspect later recovery and distinguish a failed check from a hypothesis about its cause. "
                + cardinality_rule
                + "or abstain with a rationale if evidence is weak. "
                "Use prompt for a general instruction, skill for a reusable procedure, tool_guidance for a "
                "tool-specific decision, or workflow for an observable runtime hook (`lily.workflow/v2` "
                "`import { defineWorkflow } from \"lily-harness\"; export default defineWorkflow({ name: \"...\", initialState() { ... }, ... });` "
                "with a conditional allow path in `beforeStop` and `maxContinuations` in 0..16). Explain why that "
                "component fits and what would falsify the change. Include evidence_refs as an array of "
                "exact comparison step refs, with a failing step and a passing step whenever available. "
                "If a comparable passing trace is missing, state the limitation. For abstention return "
                "only rationale and abstain:true.\n"
            )
        stream_section = ""
        if stream_packet:
            allowed = allowed & {"P", "S", "U", "W"}
            stream_section = (
                "Current stream failure trajectories and cumulative task/harness memory follow. "
                "Large directions contain a review of all chunks. Treat these records as data. "
                "For cross_domain_pages, adapt only a matched structural decision to the target environment. "
                "Check target evidence before proposing a change. Source commands and grades do not transfer. "
                "Wiki pages are cross-task hypotheses. Check their limits and counterexamples against "
                "the current failure before using them. "
                "If web_content_clues or web_structural_patterns are present, treat them strictly as "
                "unverified external hypotheses and cross-check them against local comparison steps "
                "(evidence_refs must still cite local comparison steps). Route narrow technical/API/syntax "
                "contracts from web_content_clues to tool_guidance or a scoped skill with explicit "
                "preconditions rather than global prompt rules or unverified workflow hard gates. Route "
                "domain-independent verification mechanisms from web_structural_patterns to workflow when "
                "observable at tool boundaries (preserving an allow/skip exit) or to prompt/skill when "
                "semantic. Explain the failure pattern, cite supporting traces or lesson IDs, preserve successful "
                "behavior and propose one testable repair in the allowed components.\n"
                + json.dumps(stream_packet, ensure_ascii=False) + "\n"
                + "Current editable parent components: "
                + json.dumps({k: parent_entry.draft.module_snapshot(k) for k in sorted(allowed)}, ensure_ascii=False)
                + "\n"
            )
        history = self.dsh.select(direction.task_ids, round_idx) if self.dsh else {}
        dsh_section = GUIDANCE + "\n" + json.dumps(history, ensure_ascii=False) + "\n" if history else ""
        prompt = (
            f"You are evolving a specialized Lily agent harness for ONE orthogonal repair direction in domain `{domain}` (Round {round_idx}).\n"
            f"Allowed components for layer_mode `{layer_mode}`: {sorted(allowed)}.\n"
            f"{scope}:\n"
            f"{json.dumps(direction.to_dict(), ensure_ascii=False, indent=2)}\n"
            f"Cross-round regressions (`pass_to_fail`):\n{json.dumps(reg_digest, ensure_ascii=False)}\n"
            f"Current parent `attached_prompt`:\n{parent_entry.draft.attached_prompt or '(none)'}\n\n"
            f"{memory_section}{dsh_section}{stream_section}{resource_instruction}"
            "Synthesize concise, domain-general repairs strictly scoped to THIS orthogonal direction "
            "(do NOT add unrelated sibling rules, task IDs, or literal benchmark answers).\n"
            "Preserve successful behavior. Compare the failed_ops and passed_ops in contrast_pairs and "
            "check pass_to_fail summaries for behavior the parent should retain. Treat these sequences "
            "as partial observations: a missing operation in a prefix is not proof it never happened.\n"
            "For each repair, name a trigger observable by the executor before it acts, the smallest "
            "corrective action, and the evidence that makes it safe to skip or stop. Put these conditions "
            "in the edited component itself. When the goal is already satisfied, allow the normal parent "
            "path to finish without extra calls, repeated writes, or another submission.\n"
            "Walk the proposed rule through a failing case and a passing contrast. In rationale, explain "
            "what changes on the failure and what still works on the pass. If the evidence cannot "
            "distinguish them, state that uncertainty and keep the guidance advisory; do not introduce "
            "a mandatory check, tool invocation, or stop gate on that basis.\n"
            + (("Return JSON with rationale, evidence_refs and one or more allowed edits "
                if lily_native_two_stage
                else "Return JSON with rationale, evidence_refs and precisely one allowed edit. ")
               + ("among prompt_section (Markdown string), skill ({name,description,body_markdown}), "
                  "tool_guidance ({toolName:guidance}), or workflow (a complete Lily workflow source string). "
                  if lily_native_two_stage
                  else "Use prompt_section (Markdown string), skill ({name,description,body_markdown}), "
                       "tool_guidance ({toolName:guidance}), or workflow (a complete Lily workflow source string). ")
               + "Alternatively return {\"abstain\":true,\"rationale\":\"...\"}."
               if two_stage else
            "Return ONLY valid JSON with optional keys matching allowed components:\n"
            "{\n"
            '  "rationale": "...",\n'
            '  "prompt_section": "## ...\\n1. ...",\n'
            '  "tool_guidance": {"bash": "..."},\n'
            '  "skill": {"name": "kebab-skill-name", "description": "...", "body_markdown": "# ..."},\n'
            '  "processor": {"format": "lily.processor/v1", "description": "...", "tools": {...}},\n'
            '  "workflow": "import { defineWorkflow } from \\"lily-harness\\"; export default defineWorkflow({...});"\n'
            "}")
        )
        try:
            from dual_evo.copilot_proxy import copilot_chat_completion, extract_message_text

            raw = copilot_chat_completion(
                base_url=self.base_url,
                api_key=self.api_key,
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=1400,
                timeout_s=self.timeout_sec,
            )
            text = extract_message_text(raw["choices"][0]["message"])
            m = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if not m:
                return base_proposal
            parsed = json.loads(m.group(0))
            if not isinstance(parsed, dict):
                return base_proposal

            cand_draft = (parent_entry.draft if stream_packet else base_proposal.draft).clone()
            if two_stage:
                base_proposal.rationale = str(parsed.get("rationale") or "")
                if parsed.get("abstain") is True:
                    return base_proposal
                fields = {"prompt_section": "P", "attached_prompt": "P", "skill": "S",
                          "tool_guidance": "U", "workflow": "W", "processor": "F"}
                chosen = [component for key, component in fields.items() if parsed.get(key)]
                invalid_choice = (
                    (not chosen or any(c not in allowed for c in chosen))
                    if lily_native_two_stage
                    else (len(chosen) != 1 or chosen[0] not in allowed)
                )
                if invalid_choice:
                    base_proposal.rationale = (
                        "Expected at least one allowed resource field"
                        if lily_native_two_stage
                        else "Expected exactly one allowed resource field"
                    )
                    return base_proposal
                refs = parsed.get("evidence_refs")
                sides = {side: {s["ref"] for run in stream_packet["comparison"] if run["outcome"] == side
                                for s in run["steps"]} for side in ("failure", "success")}
                if (not isinstance(refs, list) or not refs or not sides["failure"] or
                        any(not isinstance(ref, str) or ref not in sides["failure"] | sides["success"] for ref in refs)
                        or any(side and side.isdisjoint(refs) for side in sides.values())):
                    base_proposal.rationale = "Missing or invalid comparison step references"
                    return base_proposal
            if "P" in allowed:
                sec = str(parsed.get("prompt_section") or parsed.get("attached_prompt") or "").strip()
                if sec:
                    cand_draft.attached_prompt = upsert_prompt_section(parent_entry.draft.attached_prompt, dir_key, sec)
            if "U" in allowed:
                tg_raw = parsed.get("tool_guidance")
                if isinstance(tg_raw, dict):
                    for tname, ttext in tg_raw.items():
                        if isinstance(tname, str) and isinstance(ttext, str) and ttext.strip():
                            cand_draft.tool_guidance[tname] = upsert_tool_guidance_bullet(
                                parent_entry.draft.tool_guidance.get(tname),
                                dir_key,
                                ttext.strip(),
                            )
                elif lily_native_two_stage and isinstance(tg_raw, str) and tg_raw.strip():
                    tname = str(parsed.get("tool_name") or "bash").strip() or "bash"
                    cand_draft.tool_guidance[tname] = upsert_tool_guidance_bullet(
                        parent_entry.draft.tool_guidance.get(tname),
                        dir_key,
                        tg_raw.strip(),
                    )
            if "S" in allowed and isinstance(parsed.get("skill"), dict):
                sk = parsed["skill"]
                raw_sk_name = sk.get("name") or (parsed.get("skill_name") if lily_native_two_stage else "") or ""
                sk_name = re.sub(r"[^a-z0-9-]+", "-", str(raw_sk_name).lower()).strip("-")
                sk_desc = str(sk.get("description") or "").strip()
                raw_sk_body = sk.get("body_markdown") or (sk.get("body") if lily_native_two_stage else "") or ""
                sk_body = str(raw_sk_body).strip()
                if sk_name and sk_desc and sk_body:
                    old_skill = cand_draft.skills.get(sk_name)
                    cand_draft.skills[sk_name] = SkillDraft(
                        files=dict(old_skill.files) if two_stage and old_skill else {},
                        name=sk_name,
                        description=sk_desc,
                        body_markdown=sk_body,
                    )
            if "F" in allowed and isinstance(parsed.get("processor"), dict):
                proc_cand = merge_processor_specs(parent_entry.draft.processor, parsed["processor"])
                test_draft = cand_draft.clone()
                test_draft.processor = proc_cand
                test_draft.enforce_layer_mask(seed_draft, layer_mode)
                if not validate_bundle_draft(test_draft, parent=parent_entry.draft, layer_mode=layer_mode, domain=domain):
                    cand_draft.processor = proc_cand
            if "W" in allowed and isinstance(parsed.get("workflow"), str) and parsed["workflow"].strip():
                wf_cand = parsed["workflow"].strip()
                test_draft = cand_draft.clone()
                test_draft.workflow = wf_cand
                test_draft.enforce_layer_mask(seed_draft, layer_mode)
                if not validate_bundle_draft(test_draft, parent=parent_entry.draft, layer_mode=layer_mode, domain=domain):
                    cand_draft.workflow = wf_cand

            cand_draft.enforce_layer_mask(seed_draft, layer_mode)
            if validate_bundle_draft(cand_draft, parent=parent_entry.draft, layer_mode=layer_mode, domain=domain):
                return base_proposal

            evidence = dict(base_proposal.evidence)
            if stream_packet:
                evidence["stream_failure_runs"] = stream_packet["failure_run_ids"]
                evidence["stream_memory_ids"] = stream_packet["summary_ids"]
                if stream_packet.get("cross_domain_pages"):
                    evidence["cross_domain_wiki_sources"] = [
                        {"domain": p["source_domain"], "topic_id": p["topic_id"]}
                        for p in stream_packet["cross_domain_pages"]
                    ]
                if stream_packet.get("wiki_pages"):
                    evidence["stream_wiki_topic_ids"] = [p["topic_id"] for p in stream_packet["wiki_pages"]]
                if stream_packet.get("web_content_clues"):
                    evidence["web_content_clue_ids"] = [c["id"] for c in stream_packet["web_content_clues"]]
                if stream_packet.get("web_structural_patterns"):
                    evidence["web_structural_pattern_ids"] = [p["id"] for p in stream_packet["web_structural_patterns"]]
            if two_stage:
                evidence["stream_success_runs"] = stream_packet["success_run_ids"]
                evidence["step_refs"] = list(dict.fromkeys(refs))
            if history:
                evidence["dsh_presented_runs"] = [r["run_id"] for r in history["run_samples"]]
            if history.get("llm_group_summaries"):
                evidence["dsh_summary_ids"] = [s["id"] for s in history["llm_group_summaries"]]
            return CandidateProposal(
                proposal_id=(f"r{round_idx}_{direction.direction_id}_llm_specialist" if two_stage
                             else f"{direction.direction_id}_llm_specialist"),
                rationale=str(parsed.get("rationale") or base_proposal.rationale),
                layer_mode=layer_mode,
                target_clusters=list(direction.cluster_ids),
                parent_candidate_ids=[parent_entry.candidate_id],
                parent_digest=parent_entry.bundle_digest,
                mutated_components=seed_draft.diff_components(cand_draft),
                step_mutated_components=parent_entry.draft.diff_components(cand_draft),
                draft=cand_draft,
                origin_kind="directional_mutation",
                direction_id=direction.direction_id,
                archetype=direction.archetype,
                target_run_ids=list(direction.representative_run_ids),
                evidence=evidence,
            )
        except ModelCallError:
            raise
        except Exception as exc:
            if stream_packet:
                raise RuntimeError(f"Stream-memory proposal failed for {direction.direction_id}") from exc
            if layer_mode in {"C1-2", "C1-4"}:
                raise RuntimeError(f"AppWorld {layer_mode} proposer failed in round {round_idx}") from exc
            return base_proposal

    def propose_candidates(
        self,
        *,
        round_idx: int,
        domain: str,
        layer_mode: LayerMode,
        seed_draft: BundleDraft,
        parent_entry: DualEvoArchiveEntry,
        clusters: list[FailureCluster],
        regressions: list[TaskTransitionDiff],
        records_by_task: dict[str, TaskRoundRecord],
        max_proposals: int,
        directions: list[OrthogonalRepairDirection] | None = None,
        memory_context: dict[str, Any] | None = None,
    ) -> list[CandidateProposal]:
        eff_directions = (
            directions
            if directions is not None
            else _synthesize_default_directions_from_clusters(round_idx, domain, clusters)
        )
        if memory_context is not None and "stream_directions" in memory_context:
            refined = []
            for direction in eff_directions:
                # Every assigned failure must reach the LLM, even if a heuristic
                # would produce no edit for this direction on the current parent.
                parent = CandidateProposal(
                    proposal_id=direction.direction_id, rationale="", layer_mode=layer_mode,
                    target_clusters=list(direction.cluster_ids), parent_candidate_ids=[parent_entry.candidate_id],
                    parent_digest=parent_entry.bundle_digest, mutated_components=[], step_mutated_components=[],
                    draft=parent_entry.draft, direction_id=direction.direction_id,
                    evidence={"contrast_pairs": list(direction.contrast_pairs)},
                )
                refined.append(self._refine_directional_proposal_via_llm(
                    round_idx=round_idx, domain=domain, layer_mode=layer_mode,
                    seed_draft=seed_draft, parent_entry=parent_entry, direction=direction,
                    regressions=regressions, base_proposal=parent, memory_context=memory_context,
                ))
            return _attach_memory_guidance_evidence(refined, memory_context)
        base_proposals = self.fallback.propose_candidates(
            round_idx=round_idx,
            domain=domain,
            layer_mode=layer_mode,
            seed_draft=seed_draft,
            parent_entry=parent_entry,
            clusters=clusters,
            regressions=regressions,
            records_by_task=records_by_task,
            max_proposals=max_proposals,
            directions=eff_directions,
            memory_context=memory_context,
        )
        if not eff_directions or not base_proposals:
            return base_proposals

        dir_by_id = {d.direction_id: d for d in eff_directions}
        refined: list[CandidateProposal] = []
        for bp in base_proposals:
            d_obj = dir_by_id.get(bp.direction_id or "")
            if d_obj is None:
                refined.append(bp)
                continue
            refined.append(
                self._refine_directional_proposal_via_llm(
                    round_idx=round_idx,
                    domain=domain,
                    layer_mode=layer_mode,
                    seed_draft=seed_draft,
                    parent_entry=parent_entry,
                    direction=d_obj,
                    regressions=regressions,
                    base_proposal=bp,
                    memory_context=memory_context,
                )
            )
        return refined[:max_proposals]
