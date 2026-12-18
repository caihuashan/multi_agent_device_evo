"""Static validators for `lily.processor/v1`, `lily.workflow/v2` (`workflow.ts`), C0/C1 layer isolation, and 3-benchmark safety."""

from __future__ import annotations

import re
from typing import Any

from dual_evo.types import BundleDraft, KERNEL_TOOLS, LAYER_ALLOWED_COMPONENTS, LayerMode


class SpecValidationError(ValueError):
    """Raised when a candidate processor/workflow spec or domain bundle violates invariants."""


_PROCESSOR_OPS = {
    "stripAnsi",
    "dropLines",
    "keepLines",
    "truncateLines",
    "dedupe",
    "collapseBlank",
    "head",
    "tail",
    "headTail",
    "maxChars",
    "prepend",
    "append",
    "note",
}

_WORKFLOW_MAX_BYTES = 64 * 1024
_FORBIDDEN_SANDBOX_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\beval\s*\("), "eval() is forbidden inside lily.workflow/v2 VM sandbox"),
    (re.compile(r"\bnew\s+Function\s*\("), "new Function() is forbidden inside lily.workflow/v2 VM sandbox"),
    (re.compile(r"\bWebAssembly\b"), "WebAssembly is forbidden inside lily.workflow/v2 VM sandbox"),
    (re.compile(r"\bprocess\s*\."), "process.* is unavailable inside lily.workflow/v2 VM sandbox"),
    (re.compile(r"\brequire\s*\("), "CommonJS require() is unavailable inside lily.workflow/v2 VM sandbox"),
    (re.compile(r"\bimport\s*\("), "dynamic import() is forbidden inside lily.workflow/v2 VM sandbox"),
    (re.compile(r"\b(?:fetch|XMLHttpRequest)\s*\("), "network APIs are forbidden inside lily.workflow/v2 VM sandbox"),
    (re.compile(r"\b(?:setTimeout|setInterval|setImmediate)\s*\("), "async timers are forbidden inside lily.workflow/v2"),
    (
        re.compile(r"""from\s+["']node:(?:fs|child_process|net|http|https|worker_threads|vm)["']"""),
        "host Node.js built-in modules are forbidden inside lily.workflow/v2",
    ),
)

_NEGATION_RE = re.compile(r"\b(?:do\s+not|don't|never|must\s+not|forbid|forbidden|avoid)\b", re.IGNORECASE)
_AW_EDIT_CLAUSE_RE = re.compile(
    r"(?:\b(?:edit|modify|patch|overwrite|rewrite|update)\b[^.!?\n]{0,80}\baw\.py\b"
    r"|\baw\.py\b[^.!?\n]{0,80}\b(?:edit|modify|patch|overwrite|rewrite)\b"
    r"|\bensure\s+`?aw\.py`?\s+handles\b)",
    re.IGNORECASE,
)
_DB_EDIT_CLAUSE_RE = re.compile(
    r"(?:\b(?:edit|modify|patch|overwrite|rewrite|update)\b[^.!?\n]{0,80}\bdb\.py\b"
    r"|\bdb\.py\b[^.!?\n]{0,80}\b(?:edit|modify|patch|overwrite|rewrite)\b)",
    re.IGNORECASE,
)
_CAUSAL_DEADLOCK_RE = re.compile(
    r"(?:before\s+calling\s+(?:`?apis\.supervisor\.)?complete_task[^.!?\n]*task_completed\s*=\s*true"
    r"|task_completed\s*=\s*true[^.!?\n]*before\s+calling\s+(?:`?apis\.supervisor\.)?complete_task)",
    re.IGNORECASE,
)


def _check_safe_regex(pattern: Any, where: str, max_len: int = 256) -> None:
    if not isinstance(pattern, str) or not (1 <= len(pattern) <= max_len):
        raise SpecValidationError(f"{where}: pattern must be a non-empty string of <= {max_len} chars")
    if re.search(r"\\[1-9]", pattern) or re.search(r"\(\?<?[=!]", pattern):
        raise SpecValidationError(f"{where}: backreferences and lookarounds are forbidden")
    if re.search(r"\([^()]*[+*][^()]*\)\s*[+*{]", pattern):
        raise SpecValidationError(f"{where}: nested quantifiers are forbidden")
    try:
        re.compile(pattern)
    except re.error as exc:
        raise SpecValidationError(f"{where}: invalid regex: {exc}") from exc


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and 0 <= val <= 10_000_000


def validate_processor_spec(spec: Any) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise SpecValidationError("processor spec must be a JSON object")
    if spec.get("format") != "lily.processor/v1":
        raise SpecValidationError('processor.format must equal "lily.processor/v1"')
    unknown_top = set(spec.keys()) - {"format", "description", "tools"}
    if unknown_top:
        raise SpecValidationError(f"processor has unknown top-level keys: {sorted(unknown_top)}")

    tools = spec.get("tools")
    if tools is not None:
        if not isinstance(tools, dict):
            raise SpecValidationError("processor.tools must be an object")
        for tool_name, rules in tools.items():
            if tool_name not in KERNEL_TOOLS:
                raise SpecValidationError(f"processor.tools: unknown kernel tool {tool_name!r}")
            if not isinstance(rules, list) or len(rules) > 32:
                raise SpecValidationError(f"processor.tools.{tool_name}: expected list of <= 32 rules")
            for idx, rule in enumerate(rules):
                where = f"processor.tools.{tool_name}[{idx}]"
                if not isinstance(rule, dict):
                    raise SpecValidationError(f"{where}: rule must be an object")
                extra = set(rule.keys()) - {"name", "when", "steps"}
                if extra:
                    raise SpecValidationError(f"{where}: unknown keys {sorted(extra)}")
                when = rule.get("when")
                if when is not None:
                    if not isinstance(when, dict):
                        raise SpecValidationError(f"{where}.when must be an object")
                    unknown_when = set(when.keys()) - {
                        "command",
                        "path",
                        "exitCode",
                        "outputLinesGt",
                        "outputBytesGt",
                        "error",
                    }
                    if unknown_when:
                        raise SpecValidationError(f"{where}.when: unknown keys {sorted(unknown_when)}")
                    if "command" in when:
                        _check_safe_regex(when["command"], f"{where}.when.command")
                    if "path" in when:
                        _check_safe_regex(when["path"], f"{where}.when.path")
                steps = rule.get("steps")
                if steps == "baseline":
                    continue
                if not isinstance(steps, list) or not (1 <= len(steps) <= 32):
                    raise SpecValidationError(f"{where}.steps must be 'baseline' or non-empty list of <= 32 steps")
                for s_idx, step in enumerate(steps):
                    s_where = f"{where}.steps[{s_idx}]"
                    if not isinstance(step, dict) or step.get("op") not in _PROCESSOR_OPS:
                        raise SpecValidationError(f"{s_where}: invalid op {step!r}")
                    op = step["op"]
                    if op in {"dropLines", "keepLines"}:
                        _check_safe_regex(step.get("pattern"), f"{s_where}.pattern")
                    elif op == "truncateLines" and not _is_nonneg_int(step.get("maxChars")):
                        raise SpecValidationError(f"{s_where}.maxChars must be a non-negative integer")
                    elif op == "headTail" and not (
                        _is_nonneg_int(step.get("head")) and _is_nonneg_int(step.get("tail"))
                    ):
                        raise SpecValidationError(f"{s_where}: head and tail must be non-negative integers")
                    elif op == "maxChars" and not _is_nonneg_int(step.get("chars")):
                        raise SpecValidationError(f"{s_where}.chars must be a non-negative integer")
                    elif op in {"prepend", "append"} and not isinstance(step.get("text"), str):
                        raise SpecValidationError(f"{s_where}.text must be a string")
    return spec


def validate_workflow_spec(spec: Any) -> str:
    """Validate `lily.workflow/v2` TypeScript/JS workflow module source (`workflow/workflow.ts`)."""
    if isinstance(spec, dict):
        raise SpecValidationError(
            "legacy JSON workflow (`lily.workflow/v1`) is no longer supported; "
            "provide TypeScript/JS module source (`lily.workflow/v2` `workflow/workflow.ts`)."
        )
    if not isinstance(spec, str) or not spec.strip():
        raise SpecValidationError("workflow spec must be a non-empty TypeScript/JS module string (`workflow.ts`)")

    encoded = spec.encode("utf-8")
    if len(encoded) > _WORKFLOW_MAX_BYTES:
        raise SpecValidationError(f"workflow source exceeds {_WORKFLOW_MAX_BYTES} bytes ({len(encoded)} bytes)")

    for pat, msg in _FORBIDDEN_SANDBOX_PATTERNS:
        if pat.search(spec):
            raise SpecValidationError(f"workflow sandbox violation: {msg}")

    for m in re.finditer(r"""\bimport\s+(?:[^"']*?\s+from\s+)?["']([^"']+)["']""", spec):
        specifier = m.group(1)
        if specifier != "lily-harness":
            raise SpecValidationError(
                f"workflow may only import from 'lily-harness' (found import from {specifier!r})"
            )

    if not re.search(r"\bexport\s+default\b", spec):
        raise SpecValidationError("workflow module must contain `export default defineWorkflow({ ... })`")

    if not re.search(r"""\bname\s*:\s*["'`][A-Za-z0-9._-]{1,80}["'`]""", spec):
        raise SpecValidationError("workflow definition must declare a non-empty `name` string (1..80 chars)")

    if not re.search(r"\binitialState\s*(?::|\()", spec):
        raise SpecValidationError("workflow definition must declare `initialState()`")

    if re.search(r"\bmaxResamples\s*:", spec):
        raise SpecValidationError("`maxResamples` was replaced by `maxContinuations` in `lily.workflow/v2`")

    mc_match = re.search(r"\bmaxContinuations\s*:\s*(-?\d+)", spec)
    if mc_match:
        mc_val = int(mc_match.group(1))
        if not (0 <= mc_val <= 16):
            raise SpecValidationError("workflow.maxContinuations must be an integer in 0..16")

    oe_match = re.search(r"""\bonExhausted\s*:\s*["']([^"']+)["']""", spec)
    if oe_match:
        oe_val = oe_match.group(1)
        if oe_val not in {"block_run", "allow"}:
            raise SpecValidationError('workflow.onExhausted must be "block_run" or "allow"')

    for arr_match in re.finditer(r"activeTools[\s\S]{0,240}?\[([^\]]*)\]", spec):
        items = re.findall(r"""["']([^"']+)["']""", arr_match.group(1))
        for t in items:
            if t not in KERNEL_TOOLS:
                raise SpecValidationError(f"workflow.activeTools references unknown kernel tool {t!r}")

    return spec


def _check_stop_gate_has_allow_path(wf: str, domain_label: str) -> None:
    bs_idx = wf.find("beforeStop")
    if bs_idx == -1:
        return
    bs_tail = wf[bs_idx:]
    blocks_stop = bool(
        re.search(r"\bblock\s*:", bs_tail)
        or re.search(r"""action\s*:\s*["']block["']""", bs_tail)
    )
    allows_stop = (
        bool(re.search(r"\bif\s*\(|\?", bs_tail))
        or bool(re.search(r"\breturn\s+undefined\b|\breturn\s*;", bs_tail))
    )
    if blocks_stop and not allows_stop:
        raise SpecValidationError(
            f"{domain_label} workflow `beforeStop` unconditionally blocks stopping without a reachable allow path (deadlock)."
        )


def _validate_repl_bridge_bundle(
    draft: BundleDraft,
    *,
    domain_label: str,
    client_script: str,
    status_marker: str,
    done_regex_token: str,
    edit_clause_re: re.Pattern[str],
) -> None:
    def _check_text(text: str, where: str) -> None:
        for raw_clause in re.split(r"[.!?\n]+", text):
            clause = raw_clause.strip()
            if not clause:
                continue
            if client_script == "aw.py" and _CAUSAL_DEADLOCK_RE.search(clause):
                raise SpecValidationError(
                    f"{where}: causal deadlock — `{status_marker}` is only printed AFTER `complete_task(...)`."
                )
            if edit_clause_re.search(clause) and not _NEGATION_RE.search(clause):
                raise SpecValidationError(
                    f"{where}: `{client_script}` is a read-only session bridge client; never instruct modifying it."
                )

    if draft.attached_prompt:
        _check_text(draft.attached_prompt, "attached_prompt")
    for tool_name, guidance in draft.tool_guidance.items():
        _check_text(guidance, f"tool_guidance.{tool_name}")
        if tool_name in {"edit", "write"} and re.search(rf"\b{re.escape(client_script)}\b", guidance, re.IGNORECASE):
            if not _NEGATION_RE.search(guidance):
                raise SpecValidationError(
                    f"tool_guidance.{tool_name}: must not instruct editing `{client_script}` in {domain_label}."
                )
    for skill_name, skill in draft.skills.items():
        _check_text(skill.body_markdown, f"skills.{skill_name}")

    if draft.processor is not None:
        bash_rules = (draft.processor.get("tools") or {}).get("bash") or []
        for idx, rule in enumerate(bash_rules):
            where = f"processor.tools.bash[{idx}]"
            steps = rule.get("steps")
            if steps == "baseline":
                continue
            when = rule.get("when") or {}
            if "outputLinesGt" in when and "outputBytesGt" not in when:
                raise SpecValidationError(
                    f"{where}.when: {domain_label} bash rules must include `outputBytesGt` so long single-line "
                    "outputs also trigger compaction."
                )
            for s_idx, step in enumerate(steps):
                s_where = f"{where}.steps[{s_idx}]"
                op = step.get("op")
                if op == "head":
                    raise SpecValidationError(
                        f"{s_where}: `head` truncates the trailing `{status_marker}` line; use `headTail` or `tail`."
                    )
                if op == "maxChars" and step.get("keep") != "tail":
                    raise SpecValidationError(
                        f"{s_where}: {domain_label} `maxChars` must specify `\"keep\": \"tail\"`."
                    )
                if op == "headTail" and int(step.get("tail", 0)) < 2:
                    raise SpecValidationError(f"{s_where}: {domain_label} `headTail.tail` must be >= 2.")

    if draft.workflow is not None:
        wf = draft.workflow
        _check_stop_gate_has_allow_path(wf, domain_label)
        if re.search(r"\b(?:pytest|unittest\s+discover|cargo\s+test)\b", wf):
            raise SpecValidationError(
                f"workflow: coding-only test runner checks (`pytest`/`unittest`) are invalid in {domain_label}."
            )
        for arr_match in re.finditer(r"activeTools[\s\S]{0,240}?\[([^\]]*)\]", wf):
            items = re.findall(r"""["']([^"']+)["']""", arr_match.group(1))
            if items and "bash" not in items:
                raise SpecValidationError(
                    f"{domain_label} workflow `activeTools` must always include 'bash' so `{client_script}` remains callable."
                )
        if re.search(r"\bbeforeStop\s*(?::|\()", wf) and re.search(r"\bblock\s*:", wf):
            if done_regex_token not in wf:
                raise SpecValidationError(
                    f"{domain_label} workflow `beforeStop` gate must track `{done_regex_token}` so completed runs can stop."
                )


def validate_bundle_draft(
    draft: BundleDraft,
    *,
    parent: BundleDraft | None = None,
    layer_mode: LayerMode | None = None,
    domain: str | None = None,
) -> list[str]:
    """Return list of validation errors (empty list == valid)."""
    errors: list[str] = []
    try:
        if draft.processor is not None:
            validate_processor_spec(draft.processor)
        if draft.workflow is not None:
            validate_workflow_spec(draft.workflow)
            if domain in {"swe_gym", "coding"}:
                _check_stop_gate_has_allow_path(draft.workflow, domain)
        if domain == "appworld":
            _validate_repl_bridge_bundle(
                draft,
                domain_label="AppWorld",
                client_script="aw.py",
                status_marker="[APPWORLD_STATUS: task_completed=true]",
                done_regex_token="task_completed=true",
                edit_clause_re=_AW_EDIT_CLAUSE_RE,
            )
        elif domain == "dbbench":
            _validate_repl_bridge_bundle(
                draft,
                domain_label="DBBench",
                client_script="db.py",
                status_marker="[DBBENCH_STATUS: answer_committed=true]",
                done_regex_token="answer_committed=true",
                edit_clause_re=_DB_EDIT_CLAUSE_RE,
            )
        if parent is not None and layer_mode is not None:
            changed = set(parent.diff_components(draft))
            allowed = LAYER_ALLOWED_COMPONENTS[layer_mode]
            forbidden = changed - allowed
            if forbidden:
                raise SpecValidationError(
                    f"LayerMode {layer_mode!r} forbids mutating components {sorted(forbidden)} "
                    f"(allowed: {sorted(allowed)})"
                )
    except SpecValidationError as exc:
        errors.append(str(exc))
    return errors
