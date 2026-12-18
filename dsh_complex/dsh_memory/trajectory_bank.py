"""Local, queryable storage of complete evaluated runs for one DualEvo experiment."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import zlib


def ingest_archive(bank, archive):
    """Commit an entire JSONL sweep atomically; reimporting a sweep is idempotent."""
    with Path(archive).open("rb") as lines:
        return ingest_lines(bank, lines, archive)


def ingest_lines(bank, lines, source):
    bank = Path(bank)
    bank.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(bank, timeout=30)) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS runs (
                phase TEXT NOT NULL, round_id INTEGER NOT NULL, candidate_id TEXT NOT NULL,
                harness_id TEXT NOT NULL, task_id TEXT NOT NULL, run_id TEXT NOT NULL,
                outcome TEXT NOT NULL, trial INTEGER NOT NULL, has_raw INTEGER NOT NULL,
                payload BLOB NOT NULL,
                PRIMARY KEY(phase, round_id, candidate_id, task_id, run_id)
            );
            CREATE INDEX IF NOT EXISTS runs_task ON runs(task_id);
            CREATE INDEX IF NOT EXISTS runs_round ON runs(round_id);
            CREATE INDEX IF NOT EXISTS runs_harness ON runs(harness_id);
        """)
        count = 0
        with db:
            for number, line in enumerate(lines, 1):
                row = json.loads(line)
                if row.get("schema") != "dualevo.trajectory_record/v1":
                    raise ValueError(f"Unexpected trajectory schema in {source} line {number}")
                phase, current_round = row["phase"], row["round_idx"]
                result, task = row["eval_result"], row["task"]["task_id"]
                route = result.get("routing_decision") or {}
                harness = result.get("bundle_digest") or route.get("selected_bundle_digest") or row["bundle_digest"]
                candidate = route.get("selected_candidate_id") or row["candidate_id"]
                if not harness:
                    raise ValueError(f"Missing harness digest in {source} line {number}")
                if phase == "stream":
                    fallback = f"round-{current_round}-row-{number}"
                else:
                    fallback = f"archive:{phase}:{current_round}:{candidate}:{number}"
                run = result.get("run_id") or fallback
                db.execute("""
                    INSERT INTO runs VALUES(?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(phase,round_id,candidate_id,task_id,run_id) DO UPDATE SET
                        payload=excluded.payload, has_raw=excluded.has_raw, outcome=excluded.outcome,
                        harness_id=excluded.harness_id, trial=excluded.trial
                    WHERE excluded.has_raw >= runs.has_raw
                """, (phase, current_round, candidate, harness, task, run,
                      "success" if result["passed"] else "failure", result.get("trial_index", 0),
                      int(row["raw_trajectory"] is not None), zlib.compress(line, 1)))
                count += 1
        return count


def recall(bank, *, task_id=None, round_id=None, harness_id=None, candidate_id=None,
           phase=None, outcome=None, run_id=None, full=False):
    filters = {"task_id": task_id, "round_id": round_id, "harness_id": harness_id,
               "candidate_id": candidate_id, "phase": phase, "outcome": outcome, "run_id": run_id}
    selected = {key: value for key, value in filters.items() if value is not None}
    columns = "run_id,task_id,round_id,harness_id,candidate_id,phase,outcome,trial,has_raw"
    query = "SELECT " + columns + (",payload" if full else "") + " FROM runs"
    if selected:
        query += " WHERE " + " AND ".join(f"{key}=?" for key in selected)
    query += " ORDER BY round_id,phase,candidate_id,task_id,trial,run_id"
    with closing(sqlite3.connect(Path(bank).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        for row in db.execute(query, list(selected.values())):
            item = dict(row)
            if full:
                item["record"] = json.loads(zlib.decompress(item.pop("payload")))
            yield item
