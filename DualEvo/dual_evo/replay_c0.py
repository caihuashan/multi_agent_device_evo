"""Generate C0 proposals from historical stream rounds, each against its recorded parent."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from dual_evo import contrast
from dual_evo.engine import _extract_digest
from dual_evo.lily_client import LilyClient
from dual_evo.proposer import OpenAICompatibleClusterProposer
from dual_evo.types import BundleDraft
from dual_evo.validators import validate_bundle_draft


def replay(arm, output, proposer, client, limit):
    manifest = json.loads((arm / "trajectories/manifest.json").read_text())
    sweeps = sorted((s for s in manifest["sweeps"] if s["phase"] == "stream"), key=lambda s: s["round_idx"])
    if not sweeps or len({s["round_idx"] for s in sweeps}) != len(sweeps) or limit < 1:
        raise ValueError("Expected unique training stream rounds and a positive candidate limit.")
    seen, previous = [], []
    seed_path = arm / "bundles/seed_appworld_h_base"
    if not (seed_path / "manifest.json").is_file():
        raise ValueError("Missing archived seed bundle")
    seed = BundleDraft.from_bundle_dir(seed_path)
    output.mkdir(parents=True, exist_ok=False)
    previous_raw_by_run: dict[str, dict] = {}
    for sweep in sweeps:
        current, ids = [], set()
        raw_by_run: dict[str, dict] = dict(previous_raw_by_run)
        idx, label = sweep["round_idx"], sweep["candidate_id"]
        file = arm / "trajectories" / sweep["file"]
        with file.open(encoding="utf-8") as source:
            for line in source:
                r = json.loads(line)
                t, e = r["task"], r["eval_result"]
                if not (
                    r["phase"] == "stream"
                    and r["round_idx"] == idx
                    and t["split"] == "train"
                    and t["domain"] == "appworld"
                    and t["task_id"] == e["task_id"]
                    and t["task_id"] not in ids
                    and r["bundle_digest"] == sweep["bundle_digest"]
                ):
                    raise ValueError(f"Inconsistent D_stream input in {file.name}")
                ids.add(t["task_id"])
                if e.get("run_id") and isinstance(r.get("raw_trajectory"), dict):
                    raw_by_run[e["run_id"]] = r["raw_trajectory"]
                current.append(
                    contrast.trace(
                        t["task_id"], t["group_key"], e["run_id"], e["passed"], r["raw_trajectory"],
                        contrast.training_checks(arm.parent, t["task_id"], e.get("verify_stdout", ""))
                    )
                )
        if len(current) != sweep["num_tasks"]:
            raise ValueError(f"Incomplete stream {file.name}")
        if label != "phi_0_seed" and not (arm / "bundles" / label / "manifest.json").is_file():
            raise ValueError(f"Missing archived parent bundle {label}")
        draft = seed if label == "phi_0_seed" else BundleDraft.from_bundle_dir(arm / "bundles" / label)
        parent = SimpleNamespace(draft=draft, candidate_id=label, bundle_digest=sweep["bundle_digest"])
        proposals, audit = proposer.propose_from_stream(current, previous, parent, seed, idx, limit)
        rd = output / f"round_{idx:02d}"
        rd.mkdir()
        results = []
        for p in proposals:
            errors = validate_bundle_draft(p.draft, parent=seed, layer_mode="C0", domain="appworld")
            row = dict(candidate=p.proposal_id, evidence=p.evidence, validation_errors=errors)
            results.append(row)
            if errors:
                continue
            folder = rd / p.proposal_id
            p.draft.materialize(folder, name=p.proposal_id, description=p.rationale[:180])
            p.bundle_digest = (
                _extract_digest(client.import_bundle(folder, label=p.proposal_id))
                if client is not None
                else f"local:{p.proposal_id}"
            )
            row["screen"] = contrast.screen(
                client,
                p,
                parent_draft=parent.draft,
                trajectories_by_run_id=raw_by_run,
            ).to_dict()
        seen.append(
            dict(
                round=idx,
                source=file.name,
                parent=label,
                records=len(current),
                passed=sum(r["passed"] for r in current),
                candidates=results,
                audit=audit,
            )
        )
        (output / "replay.json").write_text(json.dumps(seen, indent=2, ensure_ascii=True))
        print(f"round {idx}: {len(results)} candidates", flush=True)
        previous = current
        previous_raw_by_run = raw_by_run


if __name__ == "__main__":
    from dual_evo.copilot_proxy import FIXED_PROPOSAL_MODEL

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--proposer-base-url",
        default=None,
        help="Optional override URL for `copilot-api` (default: auto `http://127.0.0.1:4141/v1`)",
    )
    parser.add_argument("--proposer-api-key", default=None)
    parser.add_argument(
        "--model",
        default=FIXED_PROPOSAL_MODEL,
        help=f"Hardcoded to `{FIXED_PROPOSAL_MODEL}` on `copilot-api`",
    )
    parser.add_argument(
        "--lily-url", default=None, help="Optional Lily serve URL for bundle import (screening runs locally)"
    )
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()
    replay(
        args.arm_dir,
        args.output_dir,
        OpenAICompatibleClusterProposer(
            base_url=args.proposer_base_url,
            api_key=args.proposer_api_key,
            model=FIXED_PROPOSAL_MODEL,
        ),
        LilyClient(args.lily_url) if args.lily_url else None,
        args.limit,
    )
