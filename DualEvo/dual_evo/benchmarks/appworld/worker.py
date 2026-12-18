"""Standalone HTTP REPL worker process hosting `appworld.AppWorld` (or `MockAppWorldInstance`)."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import secrets
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from typing import Any


class _ActiveWorldSession:
    def __init__(self, token: str, task_id: str, experiment_name: str, world: Any) -> None:
        self.token = token
        self.task_id = task_id
        self.experiment_name = experiment_name
        self.world = world
        self.steps = 0


class AppWorldWorkerState:
    def __init__(
        self,
        *,
        admin_secret: str,
        backend: str,
        appworld_root: Path | None,
        max_interactions: int = 30,
        output_char_cap: int = 16_000,
    ) -> None:
        self.admin_secret = admin_secret
        self.backend = backend
        self.appworld_root = appworld_root
        self.max_interactions = max(1, int(max_interactions))
        self.output_char_cap = max(512, int(output_char_cap))
        self.lock = threading.Lock()
        self.sessions: dict[str, _ActiveWorldSession] = {}

        if backend == "appworld":
            if appworld_root is not None:
                os.environ["APPWORLD_ROOT"] = str(appworld_root.resolve())
                os.chdir(appworld_root.resolve())
            try:
                import appworld  # type: ignore  # noqa: F401
            except ImportError as exc:
                raise RuntimeError(
                    "Failed to import `appworld`. Install `appworld==0.1.3.post1` in `--appworld-python` "
                    "or pass `--mock-appworld` for local verification."
                ) from exc

    def open_session(self, *, task_id: str, experiment_name: str) -> dict[str, Any]:
        if self.backend == "appworld":
            from appworld import AppWorld  # type: ignore

            init_kwargs: dict[str, Any] = {
                "task_id": task_id,
                "experiment_name": experiment_name,
            }
            sig_params = inspect.signature(AppWorld).parameters
            optional_kwargs = {
                "max_interactions": self.max_interactions,
                "max_output_chars": self.output_char_cap,
                "show_api_response_schemas": True,
                "ground_truth_mode": "minimal",
            }
            for k, v in optional_kwargs.items():
                if k in sig_params:
                    init_kwargs[k] = v
            world = AppWorld(**init_kwargs)
            world.__enter__()
        else:
            from dual_evo.benchmarks.appworld.mock_backend import MockAppWorldInstance

            world = MockAppWorldInstance(
                task_id=task_id,
                experiment_name=experiment_name,
                output_root=self.appworld_root,
            )
            world.__enter__()

        token = secrets.token_urlsafe(24)
        task_obj = getattr(world, "task", None)
        instruction = str(getattr(task_obj, "instruction", ""))
        raw_sup = getattr(task_obj, "supervisor", None)
        supervisor: dict[str, str] = {}
        if isinstance(raw_sup, dict):
            supervisor = {str(k): str(v) for k, v in raw_sup.items() if v is not None}
        elif raw_sup is not None:
            for key in ("first_name", "last_name", "email", "phone_number"):
                val = getattr(raw_sup, key, None)
                if val is not None:
                    supervisor[key] = str(val)
        datetime_str = str(getattr(task_obj, "datetime", "") or "")

        with self.lock:
            self.sessions[token] = _ActiveWorldSession(
                token=token,
                task_id=task_id,
                experiment_name=experiment_name,
                world=world,
            )
        return {
            "session_token": token,
            "task_id": task_id,
            "experiment_name": experiment_name,
            "instruction": instruction,
            "supervisor": supervisor,
            "datetime": datetime_str,
            "max_interactions": self.max_interactions,
        }

    def execute_repl(self, *, token: str, code: str) -> dict[str, Any]:
        with self.lock:
            sess = self.sessions.get(token)
        if sess is None:
            raise PermissionError("Invalid or expired AppWorld REPL session token.")

        with self.lock:
            if bool(sess.world.task_completed()):
                remaining = max(0, self.max_interactions - sess.steps)
                return {
                    "output": "Task is already marked completed via complete_task(); world state preserved.",
                    "task_completed": True,
                    "done": True,
                    "steps": sess.steps,
                    "remaining_steps": remaining,
                    "isError": False,
                }

            if sess.steps >= self.max_interactions:
                return {
                    "output": (
                        f"Maximum AppWorld REPL interaction limit ({self.max_interactions}) "
                        "reached before complete_task()."
                    ),
                    "task_completed": False,
                    "done": True,
                    "steps": sess.steps,
                    "remaining_steps": 0,
                    "isError": True,
                }

            sess.steps += 1
            output = str(sess.world.execute(code))
            if len(output) > self.output_char_cap:
                output = (
                    f"{output[:self.output_char_cap]}\n"
                    f"...[truncated to {self.output_char_cap} chars]"
                )
            completed = bool(sess.world.task_completed())
            steps = sess.steps
            remaining = max(0, self.max_interactions - steps)
            done = completed or (remaining == 0)
        return {
            "output": output,
            "task_completed": completed,
            "done": done,
            "steps": steps,
            "remaining_steps": remaining,
            "isError": False,
        }

    def evaluate_and_close(self, *, token: str) -> dict[str, Any]:
        with self.lock:
            sess = self.sessions.pop(token, None)
        if sess is None:
            raise KeyError(f"Unknown session token: {token}")

        try:
            completed = bool(sess.world.task_completed())
            tracker = sess.world.evaluate()
            success = bool(getattr(tracker, "success", False))
            pass_pct = float(getattr(tracker, "pass_percentage", 100.0 if success else 0.0))
            return {
                "task_id": sess.task_id,
                "experiment_name": sess.experiment_name,
                "success": success,
                "pass_percentage": pass_pct,
                "task_completed": completed,
                "steps": sess.steps,
            }
        finally:
            try:
                sess.world.__exit__(None, None, None)
            except Exception:
                try:
                    sess.world.close()
                except Exception:
                    pass

    def close_all(self) -> None:
        with self.lock:
            items = list(self.sessions.values())
            self.sessions.clear()
        for sess in items:
            try:
                sess.world.__exit__(None, None, None)
            except Exception:
                pass


def build_worker_http_server(
    state: AppWorldWorkerState,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
) -> HTTPServer:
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

        def _require_admin(self) -> bool:
            provided = self.headers.get("X-Admin-Secret", "")
            if not secrets.compare_digest(provided, state.admin_secret):
                self._send_json(403, {"error": "Forbidden: invalid or missing X-Admin-Secret"})
                return False
            return True

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(200, {"ok": True, "backend": state.backend})
                return
            self._send_json(404, {"error": f"Unknown route {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                body = self._read_body()
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
                return

            if self.path == "/admin/open":
                if not self._require_admin():
                    return
                try:
                    res = state.open_session(
                        task_id=str(body["task_id"]),
                        experiment_name=str(body.get("experiment_name", "default")),
                    )
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if self.path == "/admin/evaluate_and_close":
                if not self._require_admin():
                    return
                try:
                    res = state.evaluate_and_close(token=str(body["session_token"]))
                    self._send_json(200, res)
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if self.path.startswith("/repl/") and self.path.endswith("/execute"):
                parts = self.path.strip("/").split("/")
                if len(parts) == 3 and parts[0] == "repl" and parts[2] == "execute":
                    token = parts[1]
                    try:
                        res = state.execute_repl(token=token, code=str(body.get("code", "")))
                        self._send_json(200, res)
                    except PermissionError as exc:
                        self._send_json(403, {"error": str(exc)})
                    except Exception as exc:
                        self._send_json(500, {"error": str(exc)})
                    return

            self._send_json(404, {"error": f"Unknown route {self.path}"})

    server_cls = HTTPServer if state.backend == "appworld" else ThreadingHTTPServer
    return server_cls((host, port), Handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Host-side AppWorld REPL bridge worker")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--backend", choices=["appworld", "mock"], default="appworld")
    parser.add_argument("--appworld-root", default="")
    parser.add_argument("--port-file", default="")
    parser.add_argument("--max-interactions", type=int, default=30)
    parser.add_argument("--output-char-cap", type=int, default=16_000)
    args = parser.parse_args(argv)

    admin_secret = os.environ.get("APPWORLD_BRIDGE_ADMIN_SECRET", "")
    if not admin_secret:
        print("Missing APPWORLD_BRIDGE_ADMIN_SECRET", file=sys.stderr)
        return 2

    root = Path(args.appworld_root).expanduser().resolve() if args.appworld_root else None
    state = AppWorldWorkerState(
        admin_secret=admin_secret,
        backend=args.backend,
        appworld_root=root,
        max_interactions=args.max_interactions,
        output_char_cap=args.output_char_cap,
    )
    server = build_worker_http_server(state, host=args.host, port=args.port)
    actual_port = server.server_address[1]
    if args.port_file:
        Path(args.port_file).write_text(str(actual_port), encoding="utf-8")
    print(json.dumps({"port": actual_port, "backend": args.backend}), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        state.close_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
