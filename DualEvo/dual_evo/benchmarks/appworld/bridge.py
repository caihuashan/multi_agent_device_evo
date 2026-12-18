"""Host-side AppWorld Bridge controller, worker pool, & capability-scoped `aw.py` generator."""

from __future__ import annotations

import json
import os
import queue
import secrets
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dual_evo.benchmarks.appworld.worker import AppWorldWorkerState, build_worker_http_server


@dataclass(frozen=True)
class OpenedAppWorldSession:
    session_token: str
    task_id: str
    experiment_name: str
    instruction: str
    repl_url: str
    supervisor: dict[str, str] = field(default_factory=dict)
    datetime_str: str = ""
    max_interactions: int = 30
    worker_index: int = 0


def render_aw_client_script(repl_url: str) -> str:
    """Generate the capability-scoped `aw.py` helper placed inside Lily's isolated workspace.

    Contains ONLY the per-session `/repl/<session_token>/execute` URL — never `X-Admin-Secret` or `APPWORLD_ROOT`.
    """
    return f'''#!/usr/bin/env python3
"""AppWorld stateful Python REPL client for the current task session.

Usage examples via bash:
  python3 aw.py "print(apis.api_docs.show_app_descriptions())"
  python3 aw.py - <<'PY'
  profile = apis.supervisor.show_profile()
  print(profile)
  PY
  python3 aw.py --file solve_step.py
"""
import argparse
import json
import sys
import urllib.error
import urllib.request

REPL_URL = {repl_url!r}

ERROR_MARKERS = (
    "Execution failed",
    "Traceback (most recent call last):",
    "SyntaxError:",
    "IndentationError:",
    "UsageError:",
)


def _read_code(argv: list[str]) -> str:
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("code", nargs="?", default=None, help="Inline Python snippet or '-' for stdin")
    parser.add_argument("--file", "-f", default=None, help="Read Python code from file")
    args = parser.parse_args(argv)

    if args.file:
        with open(args.file, "r", encoding="utf-8") as fh:
            return fh.read()
    if args.code is not None and args.code != "-":
        return args.code
    if not sys.stdin.isatty():
        return sys.stdin.read()
    parser.error("Provide inline Python code, `--file path.py`, or pipe stdin with `-`.")
    return ""


def main() -> int:
    code = _read_code(sys.argv[1:])
    if not code.strip():
        print("Empty Python snippet; nothing executed.", file=sys.stderr)
        return 2

    req = urllib.request.Request(
        REPL_URL,
        data=json.dumps({{"code": code}}).encode("utf-8"),
        headers={{"Content-Type": "application/json"}},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        print(f"AppWorld REPL bridge HTTP {{exc.code}}: {{detail}}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"AppWorld REPL bridge connection error: {{exc}}", file=sys.stderr)
        return 2

    output = str(payload.get("output", "")).rstrip("\\n")
    completed = bool(payload.get("task_completed", False))
    status_str = "true" if completed else "false"
    steps = payload.get("steps")
    remaining = payload.get("remaining_steps")
    done = payload.get("done")
    if output:
        print(output)
    if steps is not None and remaining is not None:
        done_str = "true" if bool(done) else "false"
        print(f"[APPWORLD_META: steps={{steps}} remaining_steps={{remaining}} done={{done_str}}]")
    print(f"[APPWORLD_STATUS: task_completed={{status_str}}]")

    if bool(payload.get("isError", False)):
        return 1
    if any(marker in output for marker in ERROR_MARKERS):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


class AppWorldBridgeServer:
    """Lifecycle manager for either an in-process Mock worker or an external Python 3.11 AppWorld worker."""

    def __init__(
        self,
        *,
        mock: bool = False,
        appworld_root: str | Path | None = None,
        appworld_python: str | Path | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        max_interactions: int = 30,
        output_char_cap: int = 16_000,
        startup_timeout_sec: float = 45.0,
    ) -> None:
        self.mock = mock
        self.appworld_root = Path(appworld_root).expanduser().resolve() if appworld_root else None
        self.appworld_python = Path(appworld_python).expanduser().absolute() if appworld_python else None
        self.host = host
        self.port = int(port)
        self.max_interactions = max(1, int(max_interactions))
        self.output_char_cap = max(512, int(output_char_cap))
        self.startup_timeout_sec = startup_timeout_sec

        self._admin_secret = secrets.token_urlsafe(32)
        self._proc: subprocess.Popen[str] | None = None
        self._inproc_state: AppWorldWorkerState | None = None
        self._inproc_server: Any = None
        self._inproc_thread: threading.Thread | None = None
        self._port_file: Path | None = None
        self.base_url: str = ""

    def start(self) -> str:
        if self.base_url:
            return self.base_url

        if self.mock and self.appworld_python is None:
            self._inproc_state = AppWorldWorkerState(
                admin_secret=self._admin_secret,
                backend="mock",
                appworld_root=self.appworld_root,
                max_interactions=self.max_interactions,
                output_char_cap=self.output_char_cap,
            )
            self._inproc_server = build_worker_http_server(self._inproc_state, host=self.host, port=self.port)
            port = self._inproc_server.server_address[1]
            self._inproc_thread = threading.Thread(
                target=self._inproc_server.serve_forever,
                name="dualevo-appworld-mock-bridge",
                daemon=True,
            )
            self._inproc_thread.start()
            self.base_url = f"http://{self.host}:{port}"
            return self.base_url

        py_bin = str(self.appworld_python) if self.appworld_python else self._autodetect_python()
        repo_root = Path(__file__).resolve().parents[3]
        fd, port_file_str = tempfile.mkstemp(prefix="dualevo_aw_bridge_port_", suffix=".txt")
        os.close(fd)
        self._port_file = Path(port_file_str)
        self._port_file.write_text("", encoding="utf-8")

        env = os.environ.copy()
        env["APPWORLD_BRIDGE_ADMIN_SECRET"] = self._admin_secret
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else str(repo_root)
        if self.appworld_root is not None:
            env["APPWORLD_ROOT"] = str(self.appworld_root)

        cmd = [
            py_bin,
            "-m",
            "dual_evo.benchmarks.appworld.worker",
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--backend",
            "mock" if self.mock else "appworld",
            "--port-file",
            str(self._port_file),
            "--max-interactions",
            str(self.max_interactions),
            "--output-char-cap",
            str(self.output_char_cap),
        ]
        if self.appworld_root is not None:
            cmd.extend(["--appworld-root", str(self.appworld_root)])

        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )

        deadline = time.monotonic() + self.startup_timeout_sec
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                stderr_out = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(
                    f"AppWorld worker exited prematurely (code {self._proc.returncode}): {stderr_out.strip()}"
                )
            txt = self._port_file.read_text(encoding="utf-8").strip()
            if txt.isdigit():
                self.base_url = f"http://{self.host}:{int(txt)}"
                if self._check_health():
                    return self.base_url
            time.sleep(0.1)

        self.close()
        raise TimeoutError(f"Timed out waiting for AppWorld bridge worker after {self.startup_timeout_sec}s.")

    def _autodetect_python(self) -> str:
        if self.appworld_root is not None:
            for name in (".venv", "app-env"):
                venv_py = self.appworld_root / name / "bin" / "python"
                if venv_py.is_file():
                    return str(venv_py)
        return "python3"

    def _check_health(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/health", timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return bool(data.get("ok"))
        except Exception:
            return False

    def _admin_post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.base_url:
            self.start()
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "X-Admin-Secret": self._admin_secret,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=300.0) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"AppWorld bridge {path} HTTP {exc.code}: {detail}") from exc

    def open_world(self, *, task_id: str, experiment_name: str, worker_index: int = 0) -> OpenedAppWorldSession:
        res = self._admin_post(
            "/admin/open",
            {"task_id": task_id, "experiment_name": experiment_name},
        )
        token = str(res["session_token"])
        raw_sup = res.get("supervisor")
        sup = {str(k): str(v) for k, v in raw_sup.items()} if isinstance(raw_sup, dict) else {}
        return OpenedAppWorldSession(
            session_token=token,
            task_id=str(res["task_id"]),
            experiment_name=str(res["experiment_name"]),
            instruction=str(res["instruction"]),
            repl_url=f"{self.base_url}/repl/{token}/execute",
            supervisor=sup,
            datetime_str=str(res.get("datetime", "") or ""),
            max_interactions=int(res.get("max_interactions", self.max_interactions)),
            worker_index=worker_index,
        )

    def evaluate_and_close(self, session_token: str) -> dict[str, Any]:
        return self._admin_post("/admin/evaluate_and_close", {"session_token": session_token})

    def close(self) -> None:
        if self._inproc_server is not None:
            try:
                self._inproc_server.shutdown()
                self._inproc_server.server_close()
            except Exception:
                pass
            self._inproc_server = None
        if self._inproc_state is not None:
            self._inproc_state.close_all()
            self._inproc_state = None
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._proc = None
        if self._port_file is not None:
            try:
                self._port_file.unlink(missing_ok=True)
            except Exception:
                pass
            self._port_file = None
        self.base_url = ""

    def __enter__(self) -> AppWorldBridgeServer:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class AppWorldBridgePool:
    """Process-isolated pool of `AppWorldBridgeServer` instances for concurrent full-stream rollouts."""

    def __init__(
        self,
        *,
        num_workers: int = 1,
        mock: bool = False,
        appworld_root: str | Path | None = None,
        appworld_python: str | Path | None = None,
        max_interactions: int = 30,
        output_char_cap: int = 16_000,
    ) -> None:
        # In mock mode, a single ThreadingHTTPServer handles arbitrary concurrency safely.
        effective_workers = 1 if mock else max(1, int(num_workers))
        self.mock = mock
        self.servers = [
            AppWorldBridgeServer(
                mock=mock,
                appworld_root=appworld_root,
                appworld_python=appworld_python,
                max_interactions=max_interactions,
                output_char_cap=output_char_cap,
            )
            for _ in range(effective_workers)
        ]
        self._free_indices: queue.Queue[int] = queue.Queue()
        self._session_to_idx: dict[str, int] = {}
        self._lock = threading.Lock()
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        for idx, srv in enumerate(self.servers):
            srv.start()
            if not self.mock:
                self._free_indices.put(idx)
        self._started = True

    def open_world(self, *, task_id: str, experiment_name: str) -> OpenedAppWorldSession:
        self.start()
        if self.mock:
            return self.servers[0].open_world(task_id=task_id, experiment_name=experiment_name, worker_index=0)
        idx = self._free_indices.get()
        try:
            opened = self.servers[idx].open_world(task_id=task_id, experiment_name=experiment_name, worker_index=idx)
            with self._lock:
                self._session_to_idx[opened.session_token] = idx
            return opened
        except Exception:
            self._free_indices.put(idx)
            raise

    def evaluate_and_close(self, session_token: str) -> dict[str, Any]:
        if self.mock:
            return self.servers[0].evaluate_and_close(session_token)
        with self._lock:
            idx = self._session_to_idx.pop(session_token, None)
        if idx is None:
            raise KeyError(f"Unknown or already closed session_token: {session_token}")
        try:
            return self.servers[idx].evaluate_and_close(session_token)
        finally:
            self._free_indices.put(idx)

    def close(self) -> None:
        for srv in self.servers:
            srv.close()
        self._started = False

    def __enter__(self) -> AppWorldBridgePool:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
