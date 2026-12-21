"""`copilot-api` reverse-proxy resolver & resilient OpenAI client. Set COPILOT_JUMP_HOST to enable SSH.

Fixed model policy across all harness variants (`MetaHarness`, `GEPA`, `DualEvo`, `HarnessS`):
  - Offline proposal / evolution model (`service-model` / `proposer-model` / `evolver-model`):
      HARDCODED to `gpt-6.2-sol` served by `copilot-api` at `http://127.0.0.1:4141/v1`.
  - Multi-model `router-model` voter ensemble (`HarnessS`):
      HARDCODED 4-voter cross-family ensemble served by `copilot-api` at `http://127.0.0.1:4141/v1`,
      verified dynamically against `GET /v1/models` at startup.
  - `executor-model`:
      NEVER hardcoded; always specified by the user at runtime.
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FIXED_PROPOSAL_MODEL: str = "gpt-6.2-sol"

COPILOT_JUMP_HOST: str = ""
COPILOT_SSH_KEY_PATH: str = "~/.ssh/id_rsa"
COPILOT_LOCAL_PORT: int = 4141
COPILOT_DEFAULT_BASE_URL: str = f"http://127.0.0.1:{COPILOT_LOCAL_PORT}/v1"
COPILOT_REMOTE_ENV_FILE: str = "~/copilot-api.env"

FIXED_COPILOT_ROUTER_VOTER_SLOTS: tuple[tuple[str, ...], ...] = (
    (
        "claude-sonnet-4.6",
        "claude-sonnet-4.5",
        "claude-sonnet-4",
        "claude-3.7-sonnet",
        "claude-3.5-sonnet",
    ),
    (
        "gemini-3.1-pro",
        "gemini-3-pro",
        "gemini-2.5-pro",
        "gemini-2.5-flash",
        "gemini-2.0-flash",
    ),
    (
        "gpt-5.4",
        "gpt-5.2",
        "gpt-5.1",
        "gpt-5",
        "gpt-5-mini",
        "gpt-4.1",
        "o4-mini",
        "o3-mini",
        "gpt-4o",
    ),
    (
        "claude-haiku-4.5",
        "grok-code-fast-1",
        "grok-3",
        "deepseek-v3",
        "gpt-6.2-sol",
    ),
)

DEFAULT_COPILOT_ROUTER_MODELS: tuple[str, ...] = (
    "claude-sonnet-4.5",
    "gemini-2.5-pro",
    "gpt-4.1",
    "gpt-6.2-sol",
)

_SLOT_FAMILY_PREFIXES: tuple[tuple[str, ...], ...] = (
    ("claude-sonnet", "claude-opus", "claude-"),
    ("gemini-",),
    ("gpt-5", "gpt-4.1", "o4-", "o3-", "gpt-4o"),
    ("claude-haiku", "grok-", "deepseek-", "gpt-6"),
)

_NON_CHAT_KEYWORDS: tuple[str, ...] = (
    "embed",
    "tts",
    "whisper",
    "moderation",
    "dall-e",
    "image",
    "rerank",
    "realtime",
    "audio",
    "transcribe",
)


@dataclass(frozen=True)
class CopilotProxyEndpoint:
    """Resolved connection parameters for the `copilot-api` OpenAI-compatible proxy."""

    base_url: str
    api_key: str
    key_source: str
    via_ssh_tunnel: bool = False
    jump_host: str = COPILOT_JUMP_HOST

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "base_url": self.base_url,
            "api_key_loaded": bool(self.api_key and self.api_key != "EMPTY"),
            "key_source": self.key_source,
            "via_ssh_tunnel": self.via_ssh_tunnel,
            "jump_host": self.jump_host,
        }


_PROXY_LOCK = threading.Lock()
_CACHED_ENDPOINT: CopilotProxyEndpoint | None = None
_TUNNEL_PROC: subprocess.Popen[bytes] | None = None
_CACHED_MODELS_BY_URL: dict[str, list[str]] = {}


def _is_tcp_open(host: str, port: int, timeout_s: float = 0.8) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _pick_local_tunnel_port(preferred: int = COPILOT_LOCAL_PORT) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])


def _read_key_from_local_env_file(env_path: Path) -> str | None:
    if not env_path.is_file():
        return None
    try:
        proc = subprocess.run(
            [
                "bash",
                "-c",
                'source "$1" >/dev/null 2>&1 && printf "%s" "${OPENAI_API_KEY:-}"',
                "_",
                str(env_path),
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        val = (proc.stdout or "").strip()
        if val:
            return val
    except OSError:
        pass
    return None


def _ssh_base_cmd(ssh_key: Path, jump_host: str) -> list[str] | None:
    ssh_bin = shutil.which("ssh")
    if not ssh_bin or not ssh_key.is_file():
        return None
    return [
        ssh_bin,
        "-i",
        str(ssh_key),
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=6",
        "-o",
        "StrictHostKeyChecking=accept-new",
    ]


def _read_key_via_ssh(ssh_key: Path, jump_host: str) -> str | None:
    base = _ssh_base_cmd(ssh_key, jump_host)
    if base is None:
        return None
    try:
        proc = subprocess.run(
            [
                *base,
                jump_host,
                'source ~/copilot-api.env >/dev/null 2>&1 && printf "%s" "${OPENAI_API_KEY:-}"',
            ],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if proc.returncode == 0:
            val = (proc.stdout or "").strip()
            if val:
                return val
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _cleanup_tunnel() -> None:
    global _TUNNEL_PROC
    proc = _TUNNEL_PROC
    _TUNNEL_PROC = None
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=2.0)
        except Exception:  # noqa: BLE001
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass


atexit.register(_cleanup_tunnel)


def _ensure_ssh_tunnel(ssh_key: Path, jump_host: str) -> tuple[str, bool]:
    global _TUNNEL_PROC
    if _is_tcp_open("127.0.0.1", COPILOT_LOCAL_PORT):
        return COPILOT_DEFAULT_BASE_URL, False

    base = _ssh_base_cmd(ssh_key, jump_host)
    if base is None:
        return COPILOT_DEFAULT_BASE_URL, False

    local_port = _pick_local_tunnel_port(COPILOT_LOCAL_PORT)
    cmd = [
        *base,
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ServerAliveInterval=30",
        "-N",
        "-L",
        f"127.0.0.1:{local_port}:127.0.0.1:{COPILOT_LOCAL_PORT}",
        jump_host,
    ]
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return COPILOT_DEFAULT_BASE_URL, False

    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        if _is_tcp_open("127.0.0.1", local_port, timeout_s=0.3):
            _TUNNEL_PROC = proc
            return f"http://127.0.0.1:{local_port}/v1", True
        time.sleep(0.15)

    if proc.poll() is None:
        proc.terminate()
    return COPILOT_DEFAULT_BASE_URL, False


def resolve_copilot_proxy(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    jump_host: str | None = None,
    ssh_key_path: str | Path | None = None,
    allow_ssh: bool = True,
) -> CopilotProxyEndpoint:
    """Resolve `copilot-api` (`http://127.0.0.1:4141/v1` + `$OPENAI_API_KEY` from `~/copilot-api.env`)."""
    global _CACHED_ENDPOINT

    eff_jump = jump_host or os.environ.get("COPILOT_JUMP_HOST") or COPILOT_JUMP_HOST
    eff_ssh_key = Path(ssh_key_path or os.environ.get("COPILOT_SSH_KEY") or COPILOT_SSH_KEY_PATH).expanduser()

    explicit_url = (base_url or os.environ.get("COPILOT_BASE_URL") or "").strip()
    explicit_key = (api_key or os.environ.get("COPILOT_API_KEY") or "").strip()
    if explicit_key in {"EMPTY", "dummy"}:
        explicit_key = ""

    with _PROXY_LOCK:
        if not explicit_url and not explicit_key and _CACHED_ENDPOINT is not None:
            return _CACHED_ENDPOINT

        resolved_key = ""
        key_source = "unset"
        if explicit_key:
            resolved_key = explicit_key
            key_source = "explicit_or_COPILOT_API_KEY"
        else:
            for cand_env in (
                Path("~/copilot-api.env").expanduser(),
                Path("/root/copilot-api.env"),
            ):
                val = _read_key_from_local_env_file(cand_env)
                if val:
                    resolved_key = val
                    key_source = f"file:{cand_env}"
                    break

            if not resolved_key:
                env_oai = os.environ.get("OPENAI_API_KEY", "").strip()
                if env_oai and env_oai not in {"EMPTY", "dummy"}:
                    resolved_key = env_oai
                    key_source = "env:OPENAI_API_KEY"

            if not resolved_key and allow_ssh and eff_jump:
                ssh_val = _read_key_via_ssh(eff_ssh_key, eff_jump)
                if ssh_val:
                    resolved_key = ssh_val
                    key_source = f"ssh:{eff_jump}:~/copilot-api.env"

        if not resolved_key:
            resolved_key = "EMPTY"

        via_tunnel = False
        if explicit_url:
            resolved_url = explicit_url.rstrip("/")
        elif allow_ssh and eff_jump:
            resolved_url, via_tunnel = _ensure_ssh_tunnel(eff_ssh_key, eff_jump)
        else:
            resolved_url = COPILOT_DEFAULT_BASE_URL

        endpoint = CopilotProxyEndpoint(
            base_url=resolved_url,
            api_key=resolved_key,
            key_source=key_source,
            via_ssh_tunnel=via_tunnel,
            jump_host=eff_jump,
        )
        if not explicit_url and not explicit_key:
            _CACHED_ENDPOINT = endpoint
        return endpoint


def is_copilot_proxy_url(base_url: str) -> bool:
    u = base_url.lower()
    return ":4141" in u or "copilot" in u


def fetch_copilot_available_models(
    endpoint: CopilotProxyEndpoint,
    *,
    timeout_s: float = 8.0,
    force_refresh: bool = False,
) -> list[str]:
    """Query `GET {base_url}/models` on `copilot-api` and return chat-capable model IDs."""
    with _PROXY_LOCK:
        if not force_refresh and endpoint.base_url in _CACHED_MODELS_BY_URL:
            return list(_CACHED_MODELS_BY_URL[endpoint.base_url])

    req = urllib.request.Request(
        f"{endpoint.base_url.rstrip('/')}/models",
        headers={"Authorization": f"Bearer {endpoint.api_key}"},
        method="GET",
    )
    models: list[str] = []
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        raw_items = payload.get("data") if isinstance(payload, dict) else None
        if isinstance(raw_items, list):
            seen: set[str] = set()
            for item in raw_items:
                mid = str(item.get("id") or "").strip() if isinstance(item, dict) else ""
                if not mid or mid in seen:
                    continue
                low = mid.lower()
                if any(kw in low for kw in _NON_CHAT_KEYWORDS):
                    continue
                seen.add(mid)
                models.append(mid)
    except Exception:  # noqa: BLE001
        return []

    with _PROXY_LOCK:
        if models:
            _CACHED_MODELS_BY_URL[endpoint.base_url] = list(models)
    return models


def select_router_ensemble_from_catalog(
    available_models: list[str],
    *,
    desired_voters: int = 4,
) -> tuple[str, ...]:
    """Deterministically pick `desired_voters` distinct cross-family voter models from `available_models`."""
    if not available_models:
        return DEFAULT_COPILOT_ROUTER_MODELS[: max(1, desired_voters)]

    avail_set = set(available_models)
    chosen: list[str] = []

    for slot_idx, candidates in enumerate(FIXED_COPILOT_ROUTER_VOTER_SLOTS):
        if len(chosen) >= desired_voters:
            break
        picked: str | None = None
        for cand in candidates:
            if cand in avail_set and cand not in chosen:
                picked = cand
                break
        if picked is None and slot_idx < len(_SLOT_FAMILY_PREFIXES):
            prefixes = _SLOT_FAMILY_PREFIXES[slot_idx]
            for mid in available_models:
                if mid not in chosen and any(mid.lower().startswith(p) for p in prefixes):
                    picked = mid
                    break
        if picked is not None:
            chosen.append(picked)

    for mid in available_models:
        if len(chosen) >= desired_voters:
            break
        if mid not in chosen:
            chosen.append(mid)

    return tuple(chosen) if chosen else DEFAULT_COPILOT_ROUTER_MODELS[: max(1, desired_voters)]


def resolve_copilot_router_models(
    endpoint: CopilotProxyEndpoint | None = None,
    *,
    desired_voters: int = 4,
) -> tuple[str, ...]:
    """Resolve the hardcoded multi-model `router-model` ensemble against live `copilot-api` `/v1/models`."""
    ep = endpoint or resolve_copilot_proxy()
    catalog = fetch_copilot_available_models(ep)
    return select_router_ensemble_from_catalog(catalog, desired_voters=desired_voters)


def extract_message_text(choice_message: dict[str, Any]) -> str:
    """Extract assistant text from either string `content` or structured content blocks."""
    raw_content = choice_message.get("content")
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return ""


def copilot_chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float | None = 0.2,
    max_tokens: int | None = 4096,
    timeout_s: float = 180.0,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """POST `/chat/completions` with automatic parameter adaptation for OpenAI / `copilot-api` models."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if temperature is not None:
        body["temperature"] = temperature
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if extra_body:
        for k, v in extra_body.items():
            if k == "chat_template_kwargs" and is_copilot_proxy_url(base_url):
                continue
            body[k] = v

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    from dual_evo.model_retry import model_call

    responses_api = model == 'gpt-6.3-astra' and is_copilot_proxy_url(base_url)

    def use_responses():
        nonlocal url, body, responses_api
        responses_api = True
        url = f"{base_url.rstrip('/')}/responses"
        body = {"model": model, "input": messages}
        if max_tokens is not None:
            body["max_output_tokens"] = max_tokens

    if responses_api:
        use_responses()

    def send(index, trace, timeout):
        req = urllib.request.Request(
            url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={**headers, **trace}, method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            try:
                result = json.loads(resp.read().decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                exc.response_audit = dict(stage="http_json_decode", api="responses" if responses_api else "chat")
                raise
        if not responses_api:
            return result
        text = "".join(
            part["text"] for item in result.get("output", []) if item.get("type") == "message"
            for part in item.get("content", []) if part.get("type") == "output_text"
        )
        return {"choices": [{"message": {"role": "assistant", "content": text}}],
                "api": "responses", **{k: result[k] for k in ("status", "incomplete_details", "usage")
                                      if k in result}}

    def adapt(exc):
        nonlocal url, body, responses_api
        if exc.code != 400 or responses_api:
            return False
        low = exc.read(65536).decode("utf-8", errors="replace").lower()
        if "unsupported_api_for_model" in low and model == FIXED_PROPOSAL_MODEL:
            use_responses()
            return True
        modified = False
        if "max_completion_tokens" in low and "max_tokens" in body:
            body["max_completion_tokens"] = body.pop("max_tokens")
            modified = True
        for key in ("temperature", "chat_template_kwargs"):
            if key in low and key in body:
                body.pop(key)
                modified = True
        return modified

    return model_call(send, role="copilot_chat", timeout_s=timeout_s, adapt=adapt)
