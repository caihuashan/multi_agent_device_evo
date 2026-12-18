"""Zero-dependency HTTP client & optional server process manager for Lily (`lily serve`)."""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


class LilyAPIError(RuntimeError):
    def __init__(self, status: int, code: str, message: str, path: str) -> None:
        super().__init__(f"Lily API {status} ({code}) on {path}: {message}")
        self.status = status
        self.code = code
        self.api_message = message
        self.path = path


class LilyClient:
    """Thread-safe typed client covering Lily's `/api/*` bundle, session, trajectory, and counterfactual endpoints."""

    def __init__(self, base_url: str = "http://127.0.0.1:7777", timeout_sec: float = 180.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec

    def _request_raw(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        content_type: str | None = None,
        timeout_sec: float | None = None,
    ) -> bytes:
        url = f"{self.base_url}{path}"
        headers: dict[str, str] = {"Accept": "application/json, text/plain, */*"}
        if content_type:
            headers["Content-Type"] = content_type
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec or self.timeout_sec) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            raw_err = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw_err)
                err_obj = parsed.get("error") or {}
                code = str(err_obj.get("code") or "HTTP_ERROR")
                msg = str(err_obj.get("message") or raw_err)
            except json.JSONDecodeError:
                code = "HTTP_ERROR"
                msg = raw_err
            raise LilyAPIError(exc.code, code, msg, path) from exc

    def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        timeout_sec: float | None = None,
    ) -> Any:
        data_bytes = json.dumps(body).encode("utf-8") if body is not None else None
        ctype = "application/json" if body is not None else None
        raw = self._request_raw(
            method,
            path,
            body=data_bytes,
            content_type=ctype,
            timeout_sec=timeout_sec,
        )
        text = raw.decode("utf-8") if raw else ""
        return json.loads(text) if text.strip() else {}

    def status(self) -> dict[str, Any]:
        return self._request("GET", "/api/status", timeout_sec=10.0)

    def list_memory_banks(self) -> list[str]:
        res = self._request("GET", "/api/memory/banks")
        return list(res) if isinstance(res, list) else []

    def get_memory_bank(self, bank_id: str) -> dict[str, Any]:
        enc = urllib.parse.quote(bank_id, safe="")
        return self._request("GET", f"/api/memory/banks/{enc}")

    def get_memory_entries(
        self,
        bank_id: str,
        *,
        layer: str | None = None,
        status: str | None = None,
        domain: str | None = None,
    ) -> list[dict[str, Any]]:
        enc = urllib.parse.quote(bank_id, safe="")
        params: dict[str, str] = {}
        if layer:
            params["layer"] = layer
        if status:
            params["status"] = status
        if domain:
            params["domain"] = domain
        suffix = f"?{urllib.parse.urlencode(params)}" if params else ""
        res = self._request("GET", f"/api/memory/banks/{enc}/entries{suffix}")
        return list(res) if isinstance(res, list) else []

    def ingest_memory(
        self,
        bank_id: str,
        *,
        selector: dict[str, Any],
        transforms: list[str],
        episode_dimensions: list[str] | None = None,
        run_ids: list[str] | None = None,
        domain: str | None = None,
        split: str | None = None,
        eval_annotation: str = "dualevo_eval",
        service_model: str | None = None,
        dream_after_ingest: bool = False,
        timeout_sec: float = 1800.0,
    ) -> dict[str, Any]:
        enc = urllib.parse.quote(bank_id, safe="")
        payload: dict[str, Any] = {
            "selector": selector,
            "transforms": list(transforms),
            "evalAnnotation": eval_annotation,
            "dreamAfterIngest": bool(dream_after_ingest),
        }
        if episode_dimensions is not None:
            payload["episodeDimensions"] = list(episode_dimensions)
        if run_ids is not None:
            payload["runIds"] = list(run_ids)
        if domain is not None:
            payload["domain"] = domain
        if split is not None:
            payload["split"] = split
        if service_model is not None:
            payload["serviceModel"] = service_model
        return self._request("POST", f"/api/memory/banks/{enc}/ingest", payload, timeout_sec=timeout_sec)

    def ingest_appworld_memory(self, bank_id: str, run_ids: list[str]) -> dict[str, Any]:
        return self.ingest_memory(
            bank_id,
            run_ids=run_ids,
            domain="appworld",
            split="train",
            eval_annotation="dualevo_eval",
            selector={"kind": "failed_only"},
            transforms=["episode"],
            timeout_sec=1800.0,
        )

    def dream_memory(
        self,
        bank_id: str,
        *,
        strict_evidence_check: bool = True,
        similarity_threshold: float | None = None,
        max_index_lines: int | None = None,
        max_index_bytes: int | None = None,
        timeout_sec: float = 600.0,
    ) -> dict[str, Any]:
        enc = urllib.parse.quote(bank_id, safe="")
        payload: dict[str, Any] = {"strictEvidenceCheck": bool(strict_evidence_check)}
        if similarity_threshold is not None:
            payload["similarityThreshold"] = float(similarity_threshold)
        if max_index_lines is not None:
            payload["maxIndexLines"] = int(max_index_lines)
        if max_index_bytes is not None:
            payload["maxIndexBytes"] = int(max_index_bytes)
        return self._request("POST", f"/api/memory/banks/{enc}/dream", payload, timeout_sec=timeout_sec)

    def search_memory(
        self,
        query: str,
        *,
        policy: dict[str, Any] | None = None,
        trigger: str = "manual",
        error_context: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"query": query, "trigger": trigger}
        if policy is not None:
            payload["policy"] = policy
        if error_context is not None:
            payload["errorContext"] = error_context
        return self._request("POST", "/api/memory/search", payload)

    def get_config(self) -> dict[str, Any]:
        return self._request("GET", "/api/config")

    def put_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        return self._request("PUT", "/api/config", patch)

    def list_bundles(self) -> list[dict[str, Any]]:
        return self._request("GET", "/api/bundles").get("bundles", [])

    def get_bundle(self, digest_or_prefix: str) -> dict[str, Any]:
        enc = urllib.parse.quote(digest_or_prefix, safe="")
        return self._request("GET", f"/api/bundles/{enc}")

    def get_bundle_file_text(self, digest_or_prefix: str, rel_path: str) -> str:
        enc_ref = urllib.parse.quote(digest_or_prefix, safe="")
        enc_path = "/".join(urllib.parse.quote(part, safe="") for part in rel_path.split("/"))
        raw = self._request_raw("GET", f"/api/bundles/{enc_ref}/files/{enc_path}")
        return raw.decode("utf-8")

    def import_bundle(
        self,
        bundle_dir: Path,
        *,
        label: str | None = None,
        parent_digest: str | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"path": str(bundle_dir.resolve())}
        if label:
            payload["ref"] = re.sub(r"[^A-Za-z0-9._-]+", "_", label).strip("_") or "dualevo_bundle"
        if parent_digest:
            payload["parents"] = [parent_digest]
        if note:
            payload["data"] = {"note": note}
        return self._request("POST", "/api/bundles/import", payload)

    def compose_bundle(
        self,
        parts: dict[str, str],
        *,
        base_digest: str | None = None,
        model_hint: str | None = None,
        label: str | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        merged_parts = dict(parts)
        if base_digest:
            for comp in ("P", "M", "S", "U", "F", "W"):
                merged_parts.setdefault(comp, base_digest)
        payload: dict[str, Any] = {"parts": merged_parts}
        if label:
            safe_ref = re.sub(r"[^A-Za-z0-9._-]+", "_", label).strip("_") or "dualevo_compose"
            payload["name"] = safe_ref
            payload["ref"] = safe_ref
        if note:
            payload["description"] = note
        if model_hint:
            payload["model"] = {"hint": model_hint}
        return self._request("POST", "/api/bundles/compose", payload)

    def create_session(
        self,
        *,
        mode: str = "batch",
        backend: str = "local",
        source_workspace: Path | None = None,
        image: str | None = None,
        bundle: str | None = None,
        model: str | None = None,
        max_turns: int | None = None,
        timeout_ms: int | None = None,
        labels: dict[str, str] | None = None,
        search: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "mode": mode,
            "prepare": True,
            "backend": backend,
        }
        if search is not None:
            payload["search"] = search
        if bundle is not None:
            payload["bundle"] = bundle
        if source_workspace is not None:
            payload["workspace"] = str(source_workspace.resolve())
        if image is not None:
            payload["image"] = image
        if model is not None:
            payload["model"] = model
        budget: dict[str, int] = {}
        if max_turns is not None:
            budget["maxTurns"] = max_turns
        if timeout_ms is not None:
            budget["timeoutMs"] = timeout_ms
        if budget:
            payload["budget"] = budget
        if labels:
            payload["labels"] = labels
        return self._request("POST", "/api/sessions", payload)

    def write_session_file(self, session_id: str, rel_path: str, content: str | bytes) -> None:
        enc = urllib.parse.quote(session_id, safe="")
        q = urllib.parse.urlencode({"path": rel_path})
        data = content.encode("utf-8") if isinstance(content, str) else content
        self._request_raw(
            "PUT",
            f"/api/sessions/{enc}/files?{q}",
            body=data,
            content_type="application/octet-stream",
        )

    def read_session_file(self, session_id: str, rel_path: str) -> str:
        enc = urllib.parse.quote(session_id, safe="")
        q = urllib.parse.urlencode({"path": rel_path})
        raw = self._request_raw("GET", f"/api/sessions/{enc}/files?{q}")
        return raw.decode("utf-8", errors="replace")

    def put_session_files(self, session_id: str, files: dict[str, str]) -> None:
        for rel_path, content in files.items():
            self.write_session_file(session_id, rel_path, content)

    def prompt_session(
        self,
        session_id: str,
        text: str,
        *,
        max_turns: int | None = None,
        timeout_ms: int | None = None,
        labels: dict[str, str] | None = None,
        search: dict[str, Any] | None = None,
    ) -> str:
        enc = urllib.parse.quote(session_id, safe="")
        payload: dict[str, Any] = {"text": text}
        budget: dict[str, int] = {}
        if max_turns is not None:
            budget["maxTurns"] = max_turns
        if timeout_ms is not None:
            budget["timeoutMs"] = timeout_ms
        if budget:
            payload["budget"] = budget
        if labels:
            payload["labels"] = labels
        if search is not None:
            payload["search"] = search
        res = self._request("POST", f"/api/sessions/{enc}/prompt", payload)
        return str(res["runId"])

    def get_run(self, run_id: str) -> dict[str, Any]:
        enc = urllib.parse.quote(run_id, safe="")
        return self._request("GET", f"/api/runs/{enc}")

    def wait_for_run(
        self,
        run_id: str,
        *,
        poll_interval_sec: float = 0.08,
        timeout_sec: float = 180.0,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_sec
        while True:
            info = self.get_run(run_id)
            if info.get("outcome") is not None:
                return info
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Run {run_id} did not finish within {timeout_sec}s")
            time.sleep(poll_interval_sec)

    def exec_in_session(
        self,
        session_id: str,
        command: str,
        timeout_ms: int = 30_000,
    ) -> dict[str, Any]:
        enc = urllib.parse.quote(session_id, safe="")
        return self._request(
            "POST",
            f"/api/sessions/{enc}/exec",
            {"command": command, "timeoutMs": timeout_ms},
        )

    def delete_session(self, session_id: str) -> None:
        enc = urllib.parse.quote(session_id, safe="")
        self._request("DELETE", f"/api/sessions/{enc}")

    def get_trajectory(self, run_id: str, *, include_raw: bool = True) -> dict[str, Any]:
        enc = urllib.parse.quote(run_id, safe="")
        suffix = "?raw=1" if include_raw else ""
        return self._request("GET", f"/api/runs/{enc}/trajectory{suffix}")

    def call_view(self, run_id: str, call_id: str, spec: dict[str, Any]) -> dict[str, Any]:
        """Counterfactual re-render via `POST /api/runs/:id/calls/:callId/view`."""
        r_enc = urllib.parse.quote(run_id, safe="")
        c_enc = urllib.parse.quote(call_id, safe="")
        return self._request("POST", f"/api/runs/{r_enc}/calls/{c_enc}/view", spec)

    def put_run_annotation(self, run_id: str, namespace: str, value: dict[str, Any]) -> None:
        r_enc = urllib.parse.quote(run_id, safe="")
        ns_enc = urllib.parse.quote(namespace, safe="")
        self._request("PUT", f"/api/runs/{r_enc}/annotations/{ns_enc}", value)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _find_node_binary() -> str:
    found = shutil.which("node")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/node", "/usr/local/bin/node", "/usr/bin/node"):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    raise RuntimeError("Could not find `node` binary to start `lily serve`.")


class LilyServerProcess:
    """Context manager that boots an isolated `lily serve` daemon on a free localhost port."""

    def __init__(
        self,
        lily_repo_dir: Path,
        *,
        lily_home: Path | None = None,
        host: str = "127.0.0.1",
        port: int | None = None,
        config: dict[str, Any] | None = None,
        extra_env: dict[str, str] | None = None,
        startup_timeout_sec: float = 25.0,
    ) -> None:
        self.lily_repo_dir = lily_repo_dir.resolve()
        self.host = host
        self.port = port or _find_free_port()
        self._owns_temp_home = lily_home is None
        self.lily_home = (
            lily_home.resolve()
            if lily_home is not None
            else Path(tempfile.mkdtemp(prefix="dualevo-lily-home-"))
        )
        self.config = config
        self.extra_env = extra_env or {}
        self.startup_timeout_sec = startup_timeout_sec
        self.proc: subprocess.Popen[str] | None = None
        self.log_path = self.lily_home / "lily-serve.log"
        self._log_fh: Any = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> LilyClient:
        self.lily_home.mkdir(parents=True, exist_ok=True)
        if self.config is not None:
            (self.lily_home / "config.json").write_text(
                json.dumps(self.config, indent=2) + "\n",
                encoding="utf-8",
            )

        node_bin = _find_node_binary()
        entry = self.lily_repo_dir / "bin" / "lily.mjs"
        if not entry.is_file():
            raise FileNotFoundError(f"Lily entry not found at {entry}")

        env = dict(os.environ)
        env["LILY_HOME"] = str(self.lily_home)
        env.update(self.extra_env)

        pkg_root = Path(__file__).resolve().parent.parent
        fallback_dirs = (
            pkg_root / "deploy" / "lily_portable_fallback",
            pkg_root.parent / "GEPA" / "deploy" / "lily_portable_fallback",
            pkg_root.parent / "MetaHarness" / "deploy" / "lily_portable_fallback",
        )
        fallback_dir = next((d for d in fallback_dirs if (d / "register.mjs").is_file()), None)

        node_args = [node_bin, "--no-warnings"]
        pi_core_pkg = self.lily_repo_dir / "node_modules" / "@earendil-works" / "pi-agent-core"
        if not pi_core_pkg.exists() and fallback_dir is not None:
            node_args.append(f"--import={(fallback_dir / 'register.mjs').resolve().as_uri()}")

        if "LILY_ENVD_DIR" not in env and "LILY_ENVD" not in env:
            import platform as _platform

            _sys = "darwin" if _platform.system().lower() == "darwin" else "linux"
            _mach = _platform.machine().lower()
            _arch = "arm64" if _mach in ("arm64", "aarch64") else "amd64"
            _host_envd = self.lily_repo_dir / "dist" / "envd" / f"{_sys}-{_arch}" / "lily-envd"
            if not _host_envd.is_file() and fallback_dir is not None and (fallback_dir / "envd").is_dir():
                env["LILY_ENVD_DIR"] = str((fallback_dir / "envd").resolve())

        cmd = [
            *node_args,
            str(entry),
            "serve",
            "--home",
            str(self.lily_home),
            "--host",
            self.host,
            "--port",
            str(self.port),
        ]

        self._log_fh = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(self.lily_repo_dir),
            env=env,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )

        client = LilyClient(self.base_url)
        deadline = time.monotonic() + self.startup_timeout_sec
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                log_tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                raise RuntimeError(
                    f"`lily serve` exited prematurely with code {self.proc.returncode}:\n{log_tail}"
                )
            try:
                client.status()
                return client
            except Exception as exc:
                last_err = exc
                time.sleep(0.1)

        self.stop()
        log_tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
        raise TimeoutError(f"Timed out waiting for `lily serve` on {self.base_url}: {last_err}\n{log_tail}")

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3.0)
        self.proc = None
        if self._log_fh is not None:
            self._log_fh.close()
            self._log_fh = None
        if self._owns_temp_home and self.lily_home.exists():
            shutil.rmtree(self.lily_home, ignore_errors=True)

    def __enter__(self) -> LilyClient:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
