"""Capability-isolated HTTP SQL bridge & `db.py` client generator for DBBench."""

from __future__ import annotations

import json
import secrets
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from dual_evo.benchmarks.dbbench.mock_backend import (
    DBBenchSQLiteSession,
    build_mock_dbbench_session,
    load_real_dbbench_session,
)


@dataclass(frozen=True)
class OpenedDBBenchSession:
    session_token: str
    task_id: str
    description: str
    task_type: str
    sql_base_url: str
    max_interactions: int = 20


def render_db_client_script(sql_base_url: str) -> str:
    """Generate the capability-scoped `db.py` helper inside Lily's workspace.

    Contains ONLY `/sql/<session_token>` — never `X-Admin-Secret` or ground-truth answers.
    """
    return f'''#!/usr/bin/env python3
"""DBBench SQL client for the current isolated database session.

Usage examples via bash:
  python3 db.py --describe
  python3 db.py --sql 'SELECT COUNT(*) FROM "orders"'
  python3 db.py --commit '42'
"""
import argparse
import json
import sys
import urllib.error
import urllib.request

SQL_BASE_URL = {sql_base_url!r}


def _post(route: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"{{SQL_BASE_URL}}/{{route}}",
        data=json.dumps(payload).encode("utf-8"),
        headers={{"Content-Type": "application/json"}},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="DBBench session client")
    parser.add_argument("positional_sql", nargs="?", default=None, help="Optional inline SQL statement")
    parser.add_argument("--describe", action="store_true", help="Inspect table schemas and 5 sample rows")
    parser.add_argument("--sql", default=None, help="Execute a SQL statement against the task database")
    parser.add_argument("--commit", default=None, help="Commit the final scalar/list answer (or 'DONE' for mutations)")
    args = parser.parse_args()

    try:
        if args.describe:
            res = _post("describe", {{}})
        elif args.commit is not None:
            res = _post("commit", {{"answer": args.commit}})
        else:
            sql_text = args.sql if args.sql is not None else (args.positional_sql or "")
            if not sql_text and not sys.stdin.isatty():
                sql_text = sys.stdin.read()
            if not sql_text.strip():
                parser.error("Pass `--describe`, `--sql '<SQL>'`, or `--commit '<ANSWER>'`.")
                return 2
            res = _post("execute", {{"sql": sql_text}})
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        print(f"DBBench bridge HTTP {{exc.code}}: {{detail}}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"DBBench bridge connection error: {{exc}}", file=sys.stderr)
        return 2

    output = str(res.get("output", "")).rstrip("\\n")
    committed = bool(res.get("answer_committed", False))
    status_str = "true" if committed else "false"
    steps = res.get("steps")
    remaining = res.get("remaining_steps")
    if output:
        print(output)
    if steps is not None and remaining is not None:
        print(f"[DBBENCH_META: steps={{steps}} remaining_steps={{remaining}}]")
    print(f"[DBBENCH_STATUS: answer_committed={{status_str}}]")
    return 1 if bool(res.get("isError", False)) else 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


class DBBenchBridgeServer:
    """Thread-safe HTTP server managing isolated per-task SQLite sessions for DBBench."""

    def __init__(
        self,
        *,
        mock: bool = False,
        dbbench_root: str | Path | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        max_interactions: int = 20,
        output_char_cap: int = 12_000,
    ) -> None:
        self.mock = mock
        self.dbbench_root = Path(dbbench_root).expanduser().resolve() if dbbench_root else None
        self.host = host
        self.port = int(port)
        self.max_interactions = max(1, int(max_interactions))
        self.output_char_cap = max(512, int(output_char_cap))

        self._admin_secret = secrets.token_urlsafe(32)
        self._lock = threading.Lock()
        self._sessions: dict[str, tuple[threading.Lock, DBBenchSQLiteSession]] = {}
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url: str = ""

    def start(self) -> str:
        if self.base_url:
            return self.base_url

        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _read_body(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0:
                    return {}
                raw = self.rfile.read(length).decode("utf-8")
                return json.loads(raw) if raw.strip() else {}

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    self._send_json(200, {"ok": True, "mock": outer.mock})
                    return
                self._send_json(404, {"error": f"Unknown route {self.path}"})

            def do_POST(self) -> None:  # noqa: N802
                if not self.path.startswith("/sql/"):
                    self._send_json(404, {"error": f"Unknown route {self.path}"})
                    return
                parts = self.path.strip("/").split("/")
                if len(parts) != 3 or parts[0] != "sql":
                    self._send_json(404, {"error": f"Malformed route {self.path}"})
                    return
                token, action = parts[1], parts[2]
                with outer._lock:
                    entry = outer._sessions.get(token)
                if entry is None:
                    self._send_json(403, {"error": "Invalid or expired DBBench session token."})
                    return

                sess_lock, sess = entry
                body = self._read_body()
                with sess_lock:
                    if action == "describe":
                        out = sess.describe_schema()
                        self._send_json(
                            200,
                            {
                                "output": out[: outer.output_char_cap],
                                "answer_committed": sess.committed,
                                "steps": sess.steps,
                                "remaining_steps": max(0, outer.max_interactions - sess.steps),
                                "isError": False,
                            },
                        )
                        return

                    if action == "commit":
                        out = sess.commit_final_answer(str(body.get("answer", "")))
                        self._send_json(
                            200,
                            {
                                "output": out,
                                "answer_committed": True,
                                "steps": sess.steps,
                                "remaining_steps": max(0, outer.max_interactions - sess.steps),
                                "isError": False,
                            },
                        )
                        return

                    if action == "execute":
                        if sess.committed:
                            self._send_json(
                                200,
                                {
                                    "output": "Final answer already committed; database state frozen.",
                                    "answer_committed": True,
                                    "steps": sess.steps,
                                    "remaining_steps": max(0, outer.max_interactions - sess.steps),
                                    "isError": False,
                                },
                            )
                            return
                        if sess.steps >= outer.max_interactions:
                            self._send_json(
                                200,
                                {
                                    "output": f"Maximum SQL step budget ({outer.max_interactions}) reached before commit.",
                                    "answer_committed": False,
                                    "steps": sess.steps,
                                    "remaining_steps": 0,
                                    "isError": True,
                                },
                            )
                            return
                        sess.steps += 1
                        try:
                            out = sess.execute_sql(str(body.get("sql", "")))
                            if len(out) > outer.output_char_cap:
                                out = f"{out[:outer.output_char_cap]}\n...[truncated]"
                            self._send_json(
                                200,
                                {
                                    "output": out,
                                    "answer_committed": sess.committed,
                                    "steps": sess.steps,
                                    "remaining_steps": max(0, outer.max_interactions - sess.steps),
                                    "isError": False,
                                },
                            )
                        except Exception as exc:
                            self._send_json(
                                200,
                                {
                                    "output": f"SQL Execution Error: {exc}",
                                    "answer_committed": sess.committed,
                                    "steps": sess.steps,
                                    "remaining_steps": max(0, outer.max_interactions - sess.steps),
                                    "isError": True,
                                },
                            )
                        return

                self._send_json(404, {"error": f"Unsupported action {action}"})

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        actual_port = self._server.server_address[1]
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="dualevo-dbbench-bridge",
            daemon=True,
        )
        self._thread.start()
        self.base_url = f"http://{self.host}:{actual_port}"
        return self.base_url

    def open_session(self, task_id: str) -> OpenedDBBenchSession:
        self.start()
        if self.mock:
            sess = build_mock_dbbench_session(task_id)
        else:
            if self.dbbench_root is None:
                raise ValueError("`dbbench_root` is required when `mock=False`.")
            sess = load_real_dbbench_session(task_id, self.dbbench_root)

        token = secrets.token_urlsafe(24)
        with self._lock:
            self._sessions[token] = (threading.Lock(), sess)
        return OpenedDBBenchSession(
            session_token=token,
            task_id=task_id,
            description=sess.description,
            task_type=sess.task_type,
            sql_base_url=f"{self.base_url}/sql/{token}",
            max_interactions=self.max_interactions,
        )

    def evaluate_and_close(self, session_token: str) -> dict[str, Any]:
        with self._lock:
            entry = self._sessions.pop(session_token, None)
        if entry is None:
            raise KeyError(f"Unknown DBBench session_token: {session_token}")
        sess_lock, sess = entry
        with sess_lock:
            try:
                return sess.evaluate()
            finally:
                sess.close()

    def close(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        with self._lock:
            entries = list(self._sessions.values())
            self._sessions.clear()
        for _, sess in entries:
            sess.close()
        self.base_url = ""

    def __enter__(self) -> DBBenchBridgeServer:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
