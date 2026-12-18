import json
from pathlib import Path
import tempfile
import unittest

from dual_evo.trajectory_bank import ingest_archive, recall


class TrajectoryBankTest(unittest.TestCase):
    def test_reimport_unavailable_capture_and_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp) / "trajectories.sqlite"
            archive = Path(tmp) / "sweep.jsonl"
            base = dict(schema="dualevo.trajectory_record/v1", phase="pareto", round_idx=0,
                        candidate_id="H0", bundle_digest="digest", task={"task_id": "same"})
            rows = [{**base, "eval_result": {"run_id": rid, "passed": success, "trial_index": i},
                     "raw_trajectory": raw} for i, (rid, success, raw) in enumerate(
                         [("run1", True, {"steps": [1]}), ("run2", False, {"steps": [2]}), (None, False, None)])]
            archive.write_text("".join(json.dumps(r) + "\n" for r in rows))
            ingest_archive(bank, archive)
            ingest_archive(bank, archive)
            self.assertEqual(len(list(recall(bank, phase="pareto", round_id=0))), 3)
            found = list(recall(bank, task_id="same", round_id=0, harness_id="digest", outcome="failure", full=True))
            self.assertEqual([r["record"] for r in found], rows[1:])
            self.assertFalse(found[-1]["has_raw"])
            self.assertEqual(list(recall(bank, round_id=1)), [])
            archive.write_text(json.dumps({**rows[0], "round_idx": 2}) + "\ninvalid-json")
            with self.assertRaises(ValueError):
                ingest_archive(bank, archive)
            archive.unlink()
            self.assertFalse(list(recall(bank, round_id=2)))
            self.assertEqual(next(recall(bank, run_id="run1", full=True))["record"], rows[0])
