"""Self-contained 3-benchmark E2E demonstration of DualEvo on real `lily serve`."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dual_evo.cli import _default_lily_repo, run_mock_domain
from dual_evo.distiller import distill_from_trajectory_dir



def main() -> int:
    lily_repo = _default_lily_repo()
    summary_by_domain = {}
    with tempfile.TemporaryDirectory(prefix="demo_dualevo_all_") as tmp:
        root = Path(tmp)
        for domain in ("appworld", "dbbench", "swe_gym"):
            domain_dir = root / domain
            # Stage 1: Pure C0/C1 evolution + full per-round raw trajectory archiving (`lily_home` exits after this call)
            rep = run_mock_domain(
                domain=domain,
                layer_mode="C0+C1",
                rounds=2,
                pareto_size=2,
                lily_repo=lily_repo,
                output_dir=domain_dir,
                concurrency=2,
            )
            # Stage 2: Post-hoc offline C2/C3 distillation directly from saved `trajectories/*.jsonl` (zero Lily/container calls)
            posthoc = distill_from_trajectory_dir(
                domain_dir / "trajectories",
                domain_dir / "posthoc_kb",
            )
            skills_kb = json.loads(Path(posthoc["artifacts"]["skills_kb_json"]).read_text(encoding="utf-8"))
            exp_bank = json.loads(Path(posthoc["artifacts"]["experience_bank_json"]).read_text(encoding="utf-8"))
            summary_by_domain[domain] = {
                "seed_pareto_pass_rate": rep["seed_pareto"]["pass_rate"],
                "final_pareto_pass_rate": rep["final_pareto"]["pass_rate"],
                "seed_test_pass_rate": rep["seed_test"]["pass_rate"] if rep["seed_test"] else None,
                "final_test_pass_rate": rep["final_test"]["pass_rate"] if rep["final_test"] else None,
                "archived_stream_files": rep["trajectory_archive"]["stream_files"],
                "round2_transitions": rep["round_logs"][-1]["transition_counts"] if rep["round_logs"] else {},
                "posthoc_skills_by_level": skills_kb["by_level"],
                "posthoc_experience_pairs_by_tier": exp_bank["by_evidence_tier"],
            }
    print(json.dumps(summary_by_domain, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
