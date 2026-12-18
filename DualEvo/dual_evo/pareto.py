"""Pure single-incumbent monotonic holdout promotion gate over $D_{\\text{pareto}}$ for DualEvo."""

from __future__ import annotations

from typing import Any

from dual_evo.types import BundleEvalSummary, DualEvoArchiveEntry


def compute_eval_transitions(
    candidate_summary: BundleEvalSummary | None,
    baseline_summary: BundleEvalSummary | None,
) -> dict[str, Any]:
    """Compute zero-LLM-cost task-level gain/loss decomposition between two BundleEvalSummary objects."""
    if candidate_summary is None or baseline_summary is None:
        return {
            "shared_tasks": 0,
            "fail_to_pass": [],
            "pass_to_fail": [],
            "pass_to_pass_count": 0,
            "fail_to_fail_count": 0,
            "net_pass_delta": 0,
            "mean_score_delta": 0.0,
        }

    def _pass_by_task(summary: BundleEvalSummary) -> dict[str, bool]:
        grouped: dict[str, list[bool]] = {}
        for r in summary.results:
            grouped.setdefault(r.task_id, []).append(bool(r.passed))
        return {tid: (sum(1 for ok in vals if ok) * 2 > len(vals)) for tid, vals in grouped.items()}

    cand_pass = _pass_by_task(candidate_summary)
    base_pass = _pass_by_task(baseline_summary)
    shared_ids = sorted(set(cand_pass) & set(base_pass))

    fail_to_pass: list[str] = []
    pass_to_fail: list[str] = []
    pass_to_pass_count = 0
    fail_to_fail_count = 0

    for tid in shared_ids:
        b_ok = base_pass[tid]
        c_ok = cand_pass[tid]
        if not b_ok and c_ok:
            fail_to_pass.append(tid)
        elif b_ok and not c_ok:
            pass_to_fail.append(tid)
        elif b_ok and c_ok:
            pass_to_pass_count += 1
        else:
            fail_to_fail_count += 1

    return {
        "shared_tasks": len(shared_ids),
        "fail_to_pass": fail_to_pass,
        "pass_to_fail": pass_to_fail,
        "pass_to_pass_count": pass_to_pass_count,
        "fail_to_fail_count": fail_to_fail_count,
        "net_pass_delta": len(fail_to_pass) - len(pass_to_fail),
        "mean_score_delta": round(
            candidate_summary.mean_instance_score - baseline_summary.mean_instance_score,
            6,
        ),
    }


class MonotonicHoldoutGate:
    """Tracks evaluated candidates on $D_{\\text{pareto}}$ and enforces pure monotonic base promotion.

    Promotion rule (`should_promote`):
      A candidate $\\Phi'$ replaces the current mounted base $\\Phi^{(e-1)}$ iff:
        1. $\\bar{\\mu}(\\Phi', D_{\\text{pareto}}) > \\bar{\\mu}(\\Phi^{(e-1)}, D_{\\text{pareto}})$, OR
        2. $\\bar{\\mu}(\\Phi', D_{\\text{pareto}}) == \\bar{\\mu}(\\Phi^{(e-1)}, D_{\\text{pareto}})$ with strictly lower mean token cost.
      Otherwise $\\Phi^{(e)} = \\Phi^{(e-1)}$ is preserved unchanged.
    """

    def __init__(self, *, score_eps: float = 1e-6, token_eps: float = 1e-6) -> None:
        self.score_eps = score_eps
        self.token_eps = token_eps
        self.entries: list[DualEvoArchiveEntry] = []
        self._by_id: dict[str, DualEvoArchiveEntry] = {}

    def add(self, entry: DualEvoArchiveEntry) -> None:
        if not entry.instance_scores and entry.pareto_summary.results:
            entry.instance_scores = entry.pareto_summary.instance_score_map()
        self.entries.append(entry)
        self._by_id[entry.candidate_id] = entry

    def get(self, candidate_id: str) -> DualEvoArchiveEntry:
        return self._by_id[candidate_id]

    def should_promote(
        self,
        candidate: DualEvoArchiveEntry,
        incumbent: DualEvoArchiveEntry,
    ) -> tuple[bool, str]:
        """Decide whether `candidate` strictly improves over `incumbent` on $D_{\\text{pareto}}$."""
        cand_mean = candidate.pareto_summary.mean_instance_score
        inc_mean = incumbent.pareto_summary.mean_instance_score

        if cand_mean > inc_mean + self.score_eps:
            return (
                True,
                f"accepted: holdout mean_instance_score improved {inc_mean:.4f} -> {cand_mean:.4f}",
            )

        if abs(cand_mean - inc_mean) <= self.score_eps:
            cand_tok = candidate.pareto_summary.mean_total_tokens
            inc_tok = incumbent.pareto_summary.mean_total_tokens
            if inc_tok > 0 and cand_tok < inc_tok - self.token_eps:
                return (
                    True,
                    f"accepted: equal holdout mean_instance_score ({cand_mean:.4f}) "
                    f"with lower mean_total_tokens {inc_tok:.1f} -> {cand_tok:.1f}",
                )

        return (
            False,
            f"rejected: candidate holdout mean_instance_score={cand_mean:.4f} vs incumbent={inc_mean:.4f}",
        )

    def best_entry(self) -> DualEvoArchiveEntry:
        if not self.entries:
            raise RuntimeError("Gate history is empty.")
        return max(
            self.entries,
            key=lambda e: (
                round(e.pareto_summary.mean_instance_score, 6),
                -e.pareto_summary.mean_total_tokens,
                e.round_idx,
            ),
        )

    def summary_dict(self) -> dict[str, Any]:
        return {
            "gate_type": "monotonic_holdout_gate",
            "total_entries": len(self.entries),
            "best_candidate_id": self.best_entry().candidate_id if self.entries else None,
            "entries": [
                {
                    "candidate_id": e.candidate_id,
                    "bundle_digest": e.bundle_digest,
                    "round_idx": e.round_idx,
                    "layer_mode": e.layer_mode,
                    "origin_kind": e.origin_kind,
                    "parent_ids": e.parent_ids,
                    "mutated_components": e.mutated_components,
                    "pareto_pass_rate": round(e.pareto_summary.pass_rate, 4),
                    "pareto_mean_instance_score": round(e.pareto_summary.mean_instance_score, 4),
                    "pareto_mean_total_tokens": round(e.pareto_summary.mean_total_tokens, 2),
                    "promoted_as_round_base": e.promoted_as_round_base,
                }
                for e in self.entries
            ],
        }
