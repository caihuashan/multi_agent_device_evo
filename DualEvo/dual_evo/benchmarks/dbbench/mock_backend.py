"""SQLite-backed DBBench task hydrator supporting both real AgentBench JSONL files and deterministic mocks."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any


def _quote_ident(name: str) -> str:
    escaped = str(name).replace('"', '""')
    return f'"{escaped}"'


def _normalize_sql_type(raw_type: str) -> str:
    upper = str(raw_type or "TEXT").upper()
    if "INT" in upper:
        return "INTEGER"
    if any(t in upper for t in ("FLOAT", "DOUBLE", "REAL", "DEC", "NUM")):
        return "REAL"
    return "TEXT"


def _normalize_scalar(val: Any) -> str:
    if val is None:
        return "NULL"
    s = str(val).strip()
    if (s.startswith("'") and s.endswith("'")) or (s.startswith('"') and s.endswith('"')):
        s = s[1:-1].strip()
    try:
        f = float(s)
        if f.is_integer():
            return str(int(f))
        return f"{f:.4f}".rstrip("0").rstrip(".")
    except ValueError:
        return s


class DBBenchSQLiteSession:
    """Isolated per-session SQLite database for a single DBBench task (`<source_file>:<line_idx>`)."""

    def __init__(
        self,
        *,
        task_id: str,
        description: str,
        task_type: str,
        tables: list[dict[str, Any]],
        expected_label: Any = None,
        answer_md5: str | None = None,
        expected_table_snapshot: list[tuple[Any, ...]] | None = None,
        verify_table_name: str | None = None,
    ) -> None:
        self.task_id = task_id
        self.description = description
        self.task_type = task_type
        self._expected_label = expected_label
        self._answer_md5 = answer_md5
        self._expected_table_snapshot = expected_table_snapshot
        self._verify_table_name = verify_table_name

        self.committed = False
        self.committed_answer: str | None = None
        self.steps = 0

        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._table_names: list[str] = []
        self._hydrate_tables(tables)

    def _hydrate_tables(self, tables: list[dict[str, Any]]) -> None:
        cur = self._conn.cursor()
        for idx, tbl in enumerate(tables):
            tname = str(tbl.get("table_name") or tbl.get("name") or f"table_{idx}")
            self._table_names.append(tname)
            raw_cols = tbl.get("table_info", {}).get("columns") if isinstance(tbl.get("table_info"), dict) else tbl.get("columns", [])
            col_defs: list[str] = []
            col_names: list[str] = []
            for c in raw_cols or []:
                if isinstance(c, dict):
                    cname = str(c.get("name") or c.get("Field") or f"col_{len(col_names)}")
                    ctype = _normalize_sql_type(str(c.get("type") or c.get("Type") or "TEXT"))
                elif isinstance(c, (list, tuple)) and len(c) >= 1:
                    cname = str(c[0])
                    ctype = _normalize_sql_type(str(c[1]) if len(c) > 1 else "TEXT")
                else:
                    cname = str(c)
                    ctype = "TEXT"
                col_names.append(cname)
                col_defs.append(f"{_quote_ident(cname)} {ctype}")

            rows = (
                tbl.get("table_info", {}).get("entry")
                if isinstance(tbl.get("table_info"), dict)
                else tbl.get("entry", tbl.get("rows", []))
            ) or []
            if not col_defs and rows and isinstance(rows[0], (list, tuple)):
                for c_idx in range(len(rows[0])):
                    cname = f"col_{c_idx}"
                    col_names.append(cname)
                    col_defs.append(f"{_quote_ident(cname)} TEXT")

            cur.execute(f"CREATE TABLE {_quote_ident(tname)} ({', '.join(col_defs)})")
            if rows and col_names:
                placeholders = ", ".join(["?"] * len(col_names))
                quoted_cols = ", ".join(_quote_ident(c) for c in col_names)
                cur.executemany(
                    f"INSERT INTO {_quote_ident(tname)} ({quoted_cols}) VALUES ({placeholders})",
                    [tuple(r) for r in rows],
                )
        self._conn.commit()

    def describe_schema(self) -> str:
        cur = self._conn.cursor()
        blocks: list[str] = []
        for tname in self._table_names:
            cur.execute(f"PRAGMA table_info({_quote_ident(tname)})")
            cols = [(row[1], row[2]) for row in cur.fetchall()]
            cur.execute(f"SELECT * FROM {_quote_ident(tname)} LIMIT 5")
            sample = cur.fetchall()
            blocks.append(
                json.dumps(
                    {
                        "table_name": tname,
                        "columns": [{"name": c[0], "type": c[1]} for c in cols],
                        "sample_rows": [list(r) for r in sample],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        return "\n".join(blocks)

    def execute_sql(self, sql: str) -> str:
        stmt = sql.strip()
        # Normalize common MySQL backtick identifiers to SQLite double quotes if needed.
        stmt_norm = re.sub(r"`([^`]+)`", r'"\1"', stmt)
        cur = self._conn.cursor()
        cur.execute(stmt_norm)
        if cur.description is not None:
            headers = [d[0] for d in cur.description]
            rows = cur.fetchall()
            self._conn.commit()
            return json.dumps(
                {"columns": headers, "rows": [list(r) for r in rows], "row_count": len(rows)},
                ensure_ascii=False,
            )
        self._conn.commit()
        return json.dumps({"affected_rows": cur.rowcount, "status": "ok"}, ensure_ascii=False)

    def commit_final_answer(self, answer: str) -> str:
        self.committed = True
        self.committed_answer = str(answer).strip()
        return f"Committed final answer: {self.committed_answer}"

    def evaluate(self) -> dict[str, Any]:
        if not self.committed:
            return {
                "task_id": self.task_id,
                "success": False,
                "answer_committed": False,
                "steps": self.steps,
                "reason": "commit_final_answer was never called",
            }

        is_mutation = self.task_type.upper() in {"INSERT", "UPDATE", "DELETE"}
        if is_mutation:
            tname = self._verify_table_name or (self._table_names[0] if self._table_names else "")
            cur = self._conn.cursor()
            cur.execute(f"SELECT * FROM {_quote_ident(tname)}")
            actual_rows = cur.fetchall()
            if self._expected_table_snapshot is not None:
                norm_actual = [[_normalize_scalar(v) for v in r] for r in actual_rows]
                norm_expected = [[_normalize_scalar(v) for v in r] for r in self._expected_table_snapshot]
                ok = sorted(norm_actual) == sorted(norm_expected)
            elif self._answer_md5:
                rendered = str([list(r) for r in actual_rows])
                digest = hashlib.md5(rendered.encode("utf-8")).hexdigest()
                ok = digest == self._answer_md5
            else:
                ok = True
            return {
                "task_id": self.task_id,
                "success": bool(ok),
                "answer_committed": True,
                "steps": self.steps,
                "task_type": self.task_type,
            }

        # Read/query task: compare committed answer against expected_label
        ans_raw = self.committed_answer or ""
        expected = self._expected_label
        ok = False
        if isinstance(expected, list):
            # Accept JSON list, comma/newline-separated tokens, or scalar when single-item list
            parsed_tokens: list[str]
            try:
                loaded = json.loads(ans_raw)
                if isinstance(loaded, list):
                    flat: list[Any] = []
                    for item in loaded:
                        if isinstance(item, list) and len(item) == 1:
                            flat.append(item[0])
                        else:
                            flat.append(item)
                    parsed_tokens = [_normalize_scalar(x) for x in flat]
                else:
                    parsed_tokens = [_normalize_scalar(loaded)]
            except Exception:
                parts = [p.strip() for p in re.split(r"[,\n]+", ans_raw.strip("[]() ")) if p.strip()]
                parsed_tokens = [_normalize_scalar(p) for p in parts]

            exp_flat: list[Any] = []
            for item in expected:
                if isinstance(item, (list, tuple)) and len(item) == 1:
                    exp_flat.append(item[0])
                else:
                    exp_flat.append(item)
            exp_tokens = [_normalize_scalar(x) for x in exp_flat]
            ok = parsed_tokens == exp_tokens
        else:
            ok = _normalize_scalar(ans_raw) == _normalize_scalar(expected)

        return {
            "task_id": self.task_id,
            "success": bool(ok),
            "answer_committed": True,
            "steps": self.steps,
            "task_type": self.task_type,
        }

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass


def load_real_dbbench_session(task_id: str, dbbench_root: Path) -> DBBenchSQLiteSession:
    """Hydrate a `DBBenchSQLiteSession` from `data/{db_out_new.jsonl,standard.jsonl}`."""
    if ":" not in task_id:
        raise ValueError(f"Expected DBBench task_id '<source_file>:<line_idx>', got {task_id!r}")
    src_file, line_str = task_id.split(":", 1)
    line_idx = int(line_str)
    data_path = dbbench_root / "data" / src_file
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Missing DBBench data file {data_path}. Place upstream JSONL files under {dbbench_root / 'data'} "
            "or enable `--mock` for local testing."
        )

    record: dict[str, Any] | None = None
    with data_path.open("r", encoding="utf-8") as fh:
        for idx, raw_line in enumerate(fh):
            if idx == line_idx:
                record = json.loads(raw_line)
                break
    if record is None:
        raise IndexError(f"Line index {line_idx} out of range in {data_path}")

    raw_type = record.get("type", "SELECT")
    task_type = str(raw_type[0] if isinstance(raw_type, list) and raw_type else raw_type)
    raw_table = record.get("table")
    if isinstance(raw_table, list):
        tables = raw_table
    elif isinstance(raw_table, dict):
        tables = [raw_table]
    else:
        tables = []

    return DBBenchSQLiteSession(
        task_id=task_id,
        description=str(record.get("description", "")),
        task_type=task_type,
        tables=tables,
        expected_label=record.get("label"),
        answer_md5=record.get("answer_md5"),
    )


def build_mock_dbbench_session(task_id: str) -> DBBenchSQLiteSession:
    """Create a realistic deterministic SQLite DBBench task covering SELECT/AGG, UPDATE, and INSERT."""
    bucket = int(hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:8], 16) % 3

    if bucket == 0:
        # Multi-condition aggregation query (mirrors `aggregation-SUM` / `SELECT`)
        tables = [
            {
                "table_name": "enterprise_orders",
                "columns": [
                    {"name": "order_id", "type": "INT"},
                    {"name": "region", "type": "VARCHAR(32)"},
                    {"name": "status", "type": "VARCHAR(32)"},
                    {"name": "net_amount", "type": "FLOAT"},
                ],
                "rows": [
                    [1001, "APAC", "settled", 120.5],
                    [1002, "APAC", "cancelled", 85.0],
                    [1003, "EMEA", "settled", 210.0],
                    [1004, "APAC", "settled", 79.5],
                    [1005, "AMER", "refunded", 50.0],
                ],
            }
        ]
        return DBBenchSQLiteSession(
            task_id=task_id,
            description=(
                "Query the database to find the total `net_amount` of all orders in region `'APAC'` "
                "whose `status` is `'settled'`, and commit that exact numeric sum."
            ),
            task_type="aggregation-SUM",
            tables=tables,
            expected_label=["200"],
        )

    if bucket == 1:
        # Stateful UPDATE mutation task
        base_rows = [
            [1, "DataCore", "bronze", 4],
            [2, "CloudPeak", "silver", 12],
            [3, "MetricPulse", "bronze", 11],
            [4, "SignalGrid", "gold", 20],
        ]
        expected_rows = [
            (1, "DataCore", "bronze", 4),
            (2, "CloudPeak", "silver", 12),
            (3, "MetricPulse", "silver", 11),
            (4, "SignalGrid", "gold", 20),
        ]
        tables = [
            {
                "table_name": "customer_tiers",
                "columns": [
                    {"name": "account_id", "type": "INT"},
                    {"name": "company", "type": "VARCHAR(64)"},
                    {"name": "tier", "type": "VARCHAR(32)"},
                    {"name": "TenureMonths", "type": "INT"},
                ],
                "rows": base_rows,
            }
        ]
        return DBBenchSQLiteSession(
            task_id=task_id,
            description=(
                "Update the `customer_tiers` table: upgrade `tier` from `'bronze'` to `'silver'` for every "
                "account with `TenureMonths >= 10`, then commit `'DONE'`."
            ),
            task_type="UPDATE",
            tables=tables,
            expected_table_snapshot=expected_rows,
            verify_table_name="customer_tiers",
        )

    # Bucket 2: Stateful INSERT mutation task
    base_rows = [
        [10, "us-east", "redis-cache", 1],
        [11, "eu-west", "pg-primary", 1],
    ]
    expected_rows = [
        (10, "us-east", "redis-cache", 1),
        (11, "eu-west", "pg-primary", 1),
        (12, "ap-south", "vector-index", 1),
    ]
    tables = [
        {
            "table_name": "service_deployments",
            "columns": [
                {"name": "deploy_id", "type": "INT"},
                {"name": "cluster_region", "type": "VARCHAR(32)"},
                {"name": "service_name", "type": "VARCHAR(64)"},
                {"name": "active", "type": "INT"},
            ],
            "rows": base_rows,
        }
    ]
    return DBBenchSQLiteSession(
        task_id=task_id,
        description=(
            "Insert a new row into `service_deployments` with `deploy_id=12`, "
            "`cluster_region='ap-south'`, `service_name='vector-index'`, and `active=1`, "
            "then commit `'DONE'`."
        ),
        task_type="INSERT",
        tables=tables,
        expected_table_snapshot=expected_rows,
        verify_table_name="service_deployments",
    )
