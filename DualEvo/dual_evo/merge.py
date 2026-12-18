"""Orthogonal C0/C1 bundle composition & modular intra-round merge helpers for DualEvo."""

from __future__ import annotations

import copy
import re
from typing import Any

from dual_evo.lily_client import LilyClient
from dual_evo.proposer import merge_processor_specs
from dual_evo.types import (
    BundleDraft,
    Component,
    DualEvoArchiveEntry,
    LAYER_ALLOWED_COMPONENTS,
    LayerMode,
)
from dual_evo.validators import validate_bundle_draft

_SECTION_EXTRACT_RE = re.compile(
    r"(<!--\s*dualevo:direction=([a-z0-9_-]+)\s*-->\s*.*?)(?=(?:<!--\s*dualevo:direction=[a-z0-9_-]+\s*-->)|\Z)",
    flags=re.DOTALL,
)


def compose_c0_c1_bundles(
    client: LilyClient,
    *,
    c0_entry: DualEvoArchiveEntry,
    c1_entry: DualEvoArchiveEntry,
    base_digest: str | None = None,
    label: str = "dualevo_c0_x_c1",
) -> tuple[str, BundleDraft]:
    """Compose `C0 = (P, U, S)` from `c0_entry` with `C1 = (F, W)` from `c1_entry` for post-hoc ablation."""
    if not c0_entry.bundle_digest or not c1_entry.bundle_digest:
        raise ValueError("Both `c0_entry` and `c1_entry` must have imported Lily bundle digests.")
    parts = {
        "M": str(base_digest or c0_entry.bundle_digest),
        "P": str(c0_entry.bundle_digest),
        "U": str(c0_entry.bundle_digest),
        "S": str(c0_entry.bundle_digest),
        "F": str(c1_entry.bundle_digest),
        "W": str(c1_entry.bundle_digest),
    }
    res = client.compose_bundle(
        parts,
        label=label,
        note=f"Orthogonal C0×C1 composition ({c0_entry.candidate_id} × {c1_entry.candidate_id})",
    )
    merged = c0_entry.draft.clone()
    merged.copy_component_from(c1_entry.draft, "F")
    merged.copy_component_from(c1_entry.draft, "W")
    digest = str(res.get("digest") or (res.get("bundle") or {}).get("digest"))
    return digest, merged


def _merge_prompt_texts(base_prompt: str | None, candidate_prompts: list[str | None]) -> str | None:
    sections_by_key: dict[str, str] = {}
    ordered_keys: list[str] = []
    unkeyed_blocks: list[str] = []

    for txt in [base_prompt, *candidate_prompts]:
        if not txt or not txt.strip():
            continue
        raw = txt.strip()
        matches = list(_SECTION_EXTRACT_RE.finditer(raw))
        if matches:
            prefix = raw[: matches[0].start()].strip()
            if prefix and prefix not in unkeyed_blocks:
                unkeyed_blocks.append(prefix)
            for m in matches:
                block = m.group(1).strip()
                key = m.group(2).strip()
                if key not in sections_by_key:
                    ordered_keys.append(key)
                sections_by_key[key] = block
        else:
            if raw not in unkeyed_blocks:
                unkeyed_blocks.append(raw)

    parts = [*unkeyed_blocks, *(sections_by_key[k] for k in ordered_keys)]
    return "\n\n".join(parts).strip() if parts else None


def _merge_tool_guidance(
    base_guidance: dict[str, str],
    candidate_guidances: list[dict[str, str]],
) -> dict[str, str]:
    merged: dict[str, list[str]] = {}
    for gmap in [base_guidance, *candidate_guidances]:
        for tool_name, text in (gmap or {}).items():
            if not text or not text.strip():
                continue
            bucket = merged.setdefault(tool_name, [])
            for ln in text.splitlines():
                clean = ln.strip()
                if not clean:
                    continue
                tag_match = re.match(r"^(\[[a-z0-9_-]+\])\s+", clean)
                if tag_match:
                    tag = tag_match.group(1)
                    replaced = False
                    for idx, existing in enumerate(bucket):
                        if existing.startswith(tag + " "):
                            bucket[idx] = clean
                            replaced = True
                            break
                    if not replaced:
                        bucket.append(clean)
                elif clean not in bucket:
                    bucket.append(clean)
    return {t: "\n".join(lines) for t, lines in merged.items() if lines}


def merge_orthogonal_entries(
    *,
    entries: list[DualEvoArchiveEntry],
    base_entry: DualEvoArchiveEntry,
    seed_draft: BundleDraft,
    layer_mode: LayerMode,
    domain: str,
) -> dict[str, Any] | None:
    """Synthesize a modular orthogonal merged `BundleDraft` from >=2 specialist `DualEvoArchiveEntry`s.

    Returns `None` if fewer than 2 distinct specialists exist, if the merged draft is identical to one
    of the specialists, or if static validation fails.
    """
    allowed = LAYER_ALLOWED_COMPONENTS[layer_mode]
    if not allowed:
        return None

    distinct: list[DualEvoArchiveEntry] = []
    seen_digests: set[str] = set()
    for e in entries:
        key = e.bundle_digest or e.candidate_id
        if key in seen_digests:
            continue
        seen_digests.add(key)
        distinct.append(e)

    if len(distinct) < 2:
        return None

    merged = base_entry.draft.clone()

    if "P" in allowed:
        merged.attached_prompt = _merge_prompt_texts(
            base_entry.draft.attached_prompt,
            [e.draft.attached_prompt for e in distinct],
        )

    if "U" in allowed:
        merged.tool_guidance = _merge_tool_guidance(
            base_entry.draft.tool_guidance,
            [e.draft.tool_guidance for e in distinct],
        )

    if "S" in allowed:
        for e in distinct:
            for sk_name, sk_draft in e.draft.skills.items():
                merged.skills[sk_name] = copy.deepcopy(sk_draft)

    if "F" in allowed:
        proc = merged.processor
        for e in distinct:
            if isinstance(e.draft.processor, dict):
                proc = merge_processor_specs(proc, e.draft.processor)
        merged.processor = proc

    if "W" in allowed:
        # Prefer blocking stop-gate workflows (`block:`) over advisory workflows so completion gates survive merging.
        blocking_wfs = [
            e.draft.workflow
            for e in distinct
            if isinstance(e.draft.workflow, str) and "block:" in e.draft.workflow
        ]
        any_wfs = [
            e.draft.workflow
            for e in distinct
            if isinstance(e.draft.workflow, str) and e.draft.workflow.strip()
        ]
        if blocking_wfs:
            merged.workflow = blocking_wfs[0]
        elif any_wfs:
            merged.workflow = any_wfs[0]

    merged.enforce_layer_mask(seed_draft, layer_mode)

    # Skip if identical to one of the constituent specialists
    for e in distinct:
        if not e.draft.diff_components(merged):
            return None

    errs = validate_bundle_draft(
        merged,
        parent=base_entry.draft,
        layer_mode=layer_mode,
        domain=domain,
    )
    if errs:
        return None

    target_clusters: list[str] = []
    parent_ids: list[str] = []
    parent_digests: list[str] = []
    step_comps: list[Component] = base_entry.draft.diff_components(merged)
    for e in distinct:
        parent_ids.append(e.candidate_id)
        if e.bundle_digest:
            parent_digests.append(e.bundle_digest)
        for cid in e.target_clusters:
            if cid not in target_clusters:
                target_clusters.append(cid)

    return {
        "draft": merged,
        "parent_ids": parent_ids,
        "parent_digests": parent_digests,
        "target_clusters": target_clusters,
        "mutated_components": seed_draft.diff_components(merged),
        "step_mutated_components": step_comps,
    }
