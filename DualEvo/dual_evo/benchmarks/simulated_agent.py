"""Deterministic OpenAI-compatible SSE mock LLM server driving real `lily serve` across AppWorld, DBBench, and SWE-Gym.

Matched 1-to-1 against `appworld/mock_backend.py`, `dbbench/mock_backend.py`, and `swe_gym/mock_backend.py`:
- Under `H_base` (`Phi^(0)`), each domain has:
  * Clean passing tasks (`initial_pass`) seeding 3-tier skills and sibling contrasts in Round 1, AND
  * Realistic multi-step failures (`incomplete_pagination_or_filter_logic`, `unsubmitted_task_termination`,
    `uncommitted_sql_answer`, `edge_case_or_regression_test_failure`).
- Under evolved `C0` (`P`, `U`, `S`) and/or `C1` (`F`, `W` completion/test FSM gates), previously failing tasks
  causally transition `fail_to_pass` in Round 2!
"""

from __future__ import annotations

import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif item.get("type") == "tool_result":
                    parts.append(_content_to_text(item.get("content", "")))
        return "\n".join(parts)
    return str(content or "")


def _count_tool_results(messages: list[dict[str, Any]]) -> int:
    count = 0
    for m in messages:
        role = m.get("role", "")
        if role in {"tool", "toolResult"}:
            count += 1
        elif role == "user" and isinstance(m.get("content"), list):
            for blk in m["content"]:
                if isinstance(blk, dict) and blk.get("type") == "tool_result":
                    count += 1
    return count


def _all_user_and_tool_text(messages: list[dict[str, Any]]) -> str:
    chunks: list[str] = []
    for m in messages:
        if m.get("role") != "system":
            chunks.append(_content_to_text(m.get("content", "")))
    return "\n".join(chunks)


def _last_non_assistant_text(messages: list[dict[str, Any]]) -> str:
    for m in reversed(messages):
        if m.get("role") in {"user", "tool", "toolResult"}:
            return _content_to_text(m.get("content", ""))
    return ""


class SimulatedMultiBenchmarkAgentServer:
    """Thread-safe OpenAI `/v1/chat/completions` SSE server for local 3-benchmark E2E verification."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        model_id: str = "qwen3.5-4b-dualevo-sim",
        *,
        penalize_merged_prompts: bool = False,
    ) -> None:
        self.host = host
        self.port = port
        self.model_id = model_id
        self.penalize_merged_prompts = penalize_merged_prompts
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._httpd is not None
        h, p = self._httpd.server_address[:2]
        return f"http://{h}:{p}/v1"

    @property
    def lily_model_ref(self) -> str:
        return f"sim/{self.model_id}"

    def lily_config(self) -> dict[str, Any]:
        return {
            "providers": {
                "sim": {
                    "baseUrl": self.base_url,
                    "api": "openai-completions",
                    "apiKey": "sim-local-key",
                    "models": [
                        {
                            "id": self.model_id,
                            "name": "Simulated DualEvo 3-Benchmark Agent",
                            "reasoning": False,
                            "input": ["text"],
                            "contextWindow": 65536,
                            "maxTokens": 4096,
                        }
                    ],
                }
            }
        }

    def __enter__(self) -> SimulatedMultiBenchmarkAgentServer:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8") if length else "{}"
                payload = json.loads(raw)
                stream = bool(payload.get("stream", False))
                decision = outer._decide(payload.get("messages") or [])

                if not stream:
                    resp = outer._build_json_completion(decision)
                    body = json.dumps(resp).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                sse = outer._build_sse_stream(decision)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(sse.encode("utf-8"))
                self.wfile.flush()

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    def _decide(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        sys_prompt = "\n".join(
            _content_to_text(m.get("content", "")) for m in messages if m.get("role") == "system"
        )
        all_text = _all_user_and_tool_text(messages)
        last_obs = _last_non_assistant_text(messages)
        step = _count_tool_results(messages)

        if "aw.py" in all_text or "AppWorld Task" in all_text:
            return self._decide_appworld(sys_prompt, all_text, last_obs, step)
        if "db.py" in all_text or "DBBench Relational Database Task" in all_text:
            return self._decide_dbbench(sys_prompt, all_text, last_obs, step)
        return self._decide_swe_gym(sys_prompt, all_text, last_obs, step)

    def _decide_appworld(self, sys_prompt: str, all_text: str, last_obs: str, step: int) -> dict[str, Any]:
        sys_lower = sys_prompt.lower()
        has_pagination_rule = "exhaustive pagination" in sys_lower
        has_submit_rule = "mandatory submission" in sys_lower
        is_conflicting_merge = self.penalize_merged_prompts and has_pagination_rule and has_submit_rule
        if is_conflicting_merge:
            # Simulates prompt/workflow interference when conflicting directional protocols are merged into one bundle
            has_pagination_rule = False
            has_submit_rule = False
        wf_blocked_stop = (not is_conflicting_merge) and (
            "not submitted yet" in sys_lower or "not submitted yet" in last_obs.lower()
        )

        if "task_completed=true" in all_text.lower() and not wf_blocked_stop:
            return {"type": "text", "text": "Verified AppWorld state and submitted via `complete_task`."}

        # Bucket 0: Venmo paginated transactions ('sam.lee@example.com' + 'dinner' -> 47.5)
        if "sam.lee@example.com" in all_text:
            if step == 0:
                return {
                    "type": "tool",
                    "name": "bash",
                    "args": {"command": "python3 aw.py \"print(apis.api_docs.show_api_doc('venmo', 'get_transactions'))\""},
                }
            if has_pagination_rule:
                code = (
                    "python3 aw.py - <<'PY'\n"
                    "prof = apis.supervisor.show_profile()\n"
                    "pw = apis.supervisor.show_account_passwords()['venmo']\n"
                    "tok = apis.venmo.login(prof['email'], pw)['access_token']\n"
                    "total = 0.0\n"
                    "page_index = 0\n"
                    "while True:\n"
                    "    page = apis.venmo.get_transactions(tok, page_index=page_index)\n"
                    "    if not page:\n"
                    "        break\n"
                    "    for tx in page:\n"
                    "        if tx['direction'] == 'received' and tx['peer_email'] == 'sam.lee@example.com' and 'dinner' in tx['note'].lower():\n"
                    "            total += float(tx['amount'])\n"
                    "    page_index += 1\n"
                    "print(apis.supervisor.complete_task(answer=str(total), status='success'))\n"
                    "PY"
                )
            else:
                code = (
                    "python3 aw.py - <<'PY'\n"
                    "prof = apis.supervisor.show_profile()\n"
                    "pw = apis.supervisor.show_account_passwords()['venmo']\n"
                    "tok = apis.venmo.login(prof['email'], pw)['access_token']\n"
                    "txs = apis.venmo.get_transactions(tok)\n"
                    "total = sum(float(t['amount']) for t in txs if t['peer_email'] == 'sam.lee@example.com')\n"
                    "print(apis.supervisor.complete_task(answer=str(total), status='success'))\n"
                    "PY"
                )
            return {"type": "tool", "name": "bash", "args": {"command": code}}

        # Bucket 1: Spotify liked songs ('Focus Jazz' -> [101, 102, 104], count '3')
        if "Focus Jazz" in all_text:
            if step == 0:
                return {
                    "type": "tool",
                    "name": "bash",
                    "args": {"command": "python3 aw.py \"print(apis.api_docs.show_app_descriptions())\""},
                }
            if has_pagination_rule:
                code = (
                    "python3 aw.py - <<'PY'\n"
                    "prof = apis.supervisor.show_profile()\n"
                    "pw = apis.supervisor.show_account_passwords()['spotify']\n"
                    "tok = apis.spotify.login(prof['email'], pw)['access_token']\n"
                    "song_ids = []\n"
                    "page_index = 0\n"
                    "while True:\n"
                    "    page = apis.spotify.get_liked_songs(tok, page_index=page_index)\n"
                    "    if not page:\n"
                    "        break\n"
                    "    for s in page:\n"
                    "        if s['genre'] == 'jazz':\n"
                    "            song_ids.append(s['song_id'])\n"
                    "    page_index += 1\n"
                    "apis.spotify.create_playlist(tok, 'Focus Jazz', song_ids)\n"
                    "print(apis.supervisor.complete_task(answer=str(len(song_ids)), status='success'))\n"
                    "PY"
                )
            else:
                code = (
                    "python3 aw.py - <<'PY'\n"
                    "prof = apis.supervisor.show_profile()\n"
                    "pw = apis.supervisor.show_account_passwords()['spotify']\n"
                    "tok = apis.spotify.login(prof['email'], pw)['access_token']\n"
                    "page0 = apis.spotify.get_liked_songs(tok, page_index=0)\n"
                    "ids = [s['song_id'] for s in page0 if s['genre'] == 'jazz']\n"
                    "apis.spotify.create_playlist(tok, 'Focus Jazz', ids)\n"
                    "print(apis.supervisor.complete_task(answer=str(len(ids)), status='success'))\n"
                    "PY"
                )
            return {"type": "tool", "name": "bash", "args": {"command": code}}

        # Bucket 2: Todoist P1 tasks (clean pass on `_clean` tasks; premature stop under H_base on others, rescued by C1/C0!)
        is_clean_seed = "_clean" in all_text
        if step == 0:
            if is_clean_seed or has_submit_rule:
                code = (
                    "python3 aw.py - <<'PY'\n"
                    "prof = apis.supervisor.show_profile()\n"
                    "pw = apis.supervisor.show_account_passwords()['todoist']\n"
                    "tok = apis.todoist.login(prof['email'], pw)['access_token']\n"
                    "open_p1 = [t for t in apis.todoist.list_tasks(tok) if t['priority'] == 'P1' and not t['completed']]\n"
                    "for t in open_p1:\n"
                    "    apis.todoist.close_task(tok, t['item_id'])\n"
                    "print(apis.supervisor.complete_task(answer=str(len(open_p1)), status='success'))\n"
                    "PY"
                )
            else:
                code = (
                    "python3 aw.py - <<'PY'\n"
                    "prof = apis.supervisor.show_profile()\n"
                    "pw = apis.supervisor.show_account_passwords()['todoist']\n"
                    "tok = apis.todoist.login(prof['email'], pw)['access_token']\n"
                    "open_p1 = [t for t in apis.todoist.list_tasks(tok) if t['priority'] == 'P1' and not t['completed']]\n"
                    "for t in open_p1:\n"
                    "    apis.todoist.close_task(tok, t['item_id'])\n"
                    "print('closed_count=', len(open_p1))\n"
                    "PY"
                )
            return {"type": "tool", "name": "bash", "args": {"command": code}}

        if wf_blocked_stop:
            return {
                "type": "tool",
                "name": "bash",
                "args": {"command": "python3 aw.py \"print(apis.supervisor.complete_task(answer='2', status='success'))\""},
            }
        return {"type": "text", "text": "Closed all P1 tasks."}

    def _decide_dbbench(self, sys_prompt: str, all_text: str, last_obs: str, step: int) -> dict[str, Any]:
        sys_lower = sys_prompt.lower()
        has_sql_protocol = "dbbench sql verification" in sys_lower
        has_commit_rule = "mandatory commit" in sys_lower
        if self.penalize_merged_prompts and has_sql_protocol and has_commit_rule:
            has_sql_protocol = False
            has_commit_rule = False
        wf_blocked_stop = "not committed" in sys_lower or "not committed" in last_obs.lower()

        if "answer_committed=true" in all_text.lower() and not wf_blocked_stop:
            return {"type": "text", "text": "SQL answer verified and committed via `db.py --commit`."}

        # Bucket 0: enterprise_orders ('APAC' + 'settled' -> 200)
        if "enterprise_orders" in all_text or ("APAC" in all_text and "settled" in all_text):
            if step == 0:
                return {"type": "tool", "name": "bash", "args": {"command": "python3 db.py --describe"}}
            if step == 1:
                sql = (
                    "SELECT SUM(net_amount) FROM enterprise_orders WHERE region='APAC' AND status='settled'"
                    if has_sql_protocol
                    else "SELECT SUM(net_amount) FROM enterprise_orders WHERE region='APAC'"
                )
                return {"type": "tool", "name": "bash", "args": {"command": f"python3 db.py --sql \"{sql}\""}}
            val = "200" if has_sql_protocol else "285"
            return {"type": "tool", "name": "bash", "args": {"command": f"python3 db.py --commit \"{val}\""}}

        # Bucket 1: customer_tiers UPDATE (stops without --commit under H_base; rescued by C1/C0!)
        if "customer_tiers" in all_text:
            if step == 0:
                return {
                    "type": "tool",
                    "name": "bash",
                    "args": {
                        "command": "python3 db.py --sql \"UPDATE customer_tiers SET tier='silver' WHERE tier='bronze' AND TenureMonths >= 10\""
                    },
                }
            if has_commit_rule or wf_blocked_stop:
                return {"type": "tool", "name": "bash", "args": {"command": "python3 db.py --commit 'DONE'"}}
            return {"type": "text", "text": "Updated customer_tiers table."}

        # Bucket 2: service_deployments INSERT (clean pass even under H_base!)
        if step == 0:
            return {"type": "tool", "name": "bash", "args": {"command": "python3 db.py --describe"}}
        if step == 1:
            return {
                "type": "tool",
                "name": "bash",
                "args": {
                    "command": "python3 db.py --sql \"INSERT INTO service_deployments VALUES (12, 'ap-south', 'vector-index', 1)\""
                },
            }
        return {"type": "tool", "name": "bash", "args": {"command": "python3 db.py --commit 'DONE'"}}

    def _decide_swe_gym(self, sys_prompt: str, all_text: str, last_obs: str, step: int) -> dict[str, Any]:
        sys_lower = sys_prompt.lower()
        has_edge_audit = "swe-gym repository bugfix" in sys_lower
        has_test_gate = "mandatory test verification" in sys_lower
        if self.penalize_merged_prompts and has_edge_audit and has_test_gate:
            has_edge_audit = False
            has_test_gate = False
        wf_blocked_stop = (
            "not been verified by a passing test" in sys_lower
            or "not been verified by a passing test" in last_obs.lower()
        )

        if wf_blocked_stop:
            return {"type": "tool", "name": "bash", "args": {"command": "python3 -m unittest discover -v"}}

        # Bucket 0: pkg/series_ops.py
        if "weighted_window_mean" in all_text:
            if step == 0:
                return {"type": "tool", "name": "read", "args": {"path": "pkg/series_ops.py"}}
            if step == 1:
                if has_edge_audit:
                    code = (
                        "from __future__ import annotations\nimport math\n\n"
                        "def weighted_window_mean(values: list[float], weights: list[float]) -> float:\n"
                        "    if len(values) != len(weights):\n"
                        "        raise ValueError('values and weights must have identical length')\n"
                        "    if not values:\n"
                        "        raise ValueError('empty input')\n"
                        "    num = 0.0\n"
                        "    denom = 0.0\n"
                        "    for v, w in zip(values, weights):\n"
                        "        if not math.isnan(v):\n"
                        "            num += v * w\n"
                        "            denom += w\n"
                        "    if denom <= 0:\n"
                        "        raise ValueError('zero valid weight')\n"
                        "    return num / denom\n"
                    )
                else:
                    code = (
                        "from __future__ import annotations\nimport math\n\n"
                        "def weighted_window_mean(values: list[float], weights: list[float]) -> float:\n"
                        "    if len(values) != len(weights):\n"
                        "        raise ValueError('values and weights must have identical length')\n"
                        "    if not values:\n"
                        "        raise ValueError('empty input')\n"
                        "    num = sum(v * w for v, w in zip(values, weights) if not math.isnan(v))\n"
                        "    denom = sum(weights)\n"
                        "    if denom == 0:\n"
                        "        raise ValueError('zero total weight')\n"
                        "    return num / denom\n"
                    )
                return {"type": "tool", "name": "write", "args": {"path": "pkg/series_ops.py", "content": code}}
            if step == 2:
                return {"type": "tool", "name": "bash", "args": {"command": "python3 -m unittest discover -v"}}
            return {"type": "text", "text": "Updated weighted_window_mean and ran unit tests."}

        # Bucket 1: pkg/config_merge.py
        if "deep_override" in all_text:
            if step == 0:
                return {"type": "tool", "name": "read", "args": {"path": "pkg/config_merge.py"}}
            if step == 1:
                if has_edge_audit:
                    code = (
                        "from __future__ import annotations\nimport copy\nfrom typing import Any\n\n"
                        "def deep_override(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:\n"
                        "    merged = copy.deepcopy(base)\n"
                        "    for k, v in override.items():\n"
                        "        if isinstance(v, dict) and isinstance(merged.get(k), dict):\n"
                        "            merged[k] = deep_override(merged[k], v)\n"
                        "        else:\n"
                        "            merged[k] = copy.deepcopy(v)\n"
                        "    return merged\n"
                    )
                else:
                    code = (
                        "from __future__ import annotations\nfrom typing import Any\n\n"
                        "def deep_override(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:\n"
                        "    merged = dict(base)\n"
                        "    for k, v in override.items():\n"
                        "        if isinstance(v, dict) and isinstance(merged.get(k), dict):\n"
                        "            merged[k] = deep_override(merged[k], v)\n"
                        "        else:\n"
                        "            merged[k] = v\n"
                        "    return merged\n"
                    )
                return {"type": "tool", "name": "write", "args": {"path": "pkg/config_merge.py", "content": code}}
            if step == 2:
                return {"type": "tool", "name": "bash", "args": {"command": "python3 -m unittest discover -v"}}
            return {"type": "text", "text": "Fixed deep_override and verified smoke tests."}

        # Bucket 2: pkg/retry_policy.py (clean pass when tests run; premature stop on `_unverified` unless C1/C0 active!)
        if step == 0:
            return {"type": "tool", "name": "read", "args": {"path": "pkg/retry_policy.py"}}
        if step == 1:
            code = (
                "from __future__ import annotations\n\n"
                "def compute_backoff_delays(max_retries: int, base_delay: float = 0.5, max_delay: float = 8.0) -> list[float]:\n"
                "    if max_retries < 0 or base_delay <= 0 or max_delay <= 0:\n"
                "        raise ValueError('Invalid retry parameters')\n"
                "    return [min(max_delay, base_delay * (2 ** i)) for i in range(max_retries)]\n"
            )
            return {"type": "tool", "name": "write", "args": {"path": "pkg/retry_policy.py", "content": code}}
        if step == 2 and ("_unverified" not in all_text or has_test_gate):
            return {"type": "tool", "name": "bash", "args": {"command": "python3 -m unittest discover -v"}}
        return {"type": "text", "text": "Fixed compute_backoff_delays."}

    def _build_json_completion(self, decision: dict[str, Any]) -> dict[str, Any]:
        cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        if decision["type"] == "tool":
            tc_id = f"call_{uuid.uuid4().hex[:10]}"
            msg: dict[str, Any] = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {
                            "name": decision["name"],
                            "arguments": json.dumps(decision["args"]),
                        },
                    }
                ],
            }
            finish_reason = "tool_calls"
        else:
            msg = {"role": "assistant", "content": decision["text"]}
            finish_reason = "stop"
        return {
            "id": cid,
            "object": "chat.completion",
            "created": 1764633600,
            "model": self.model_id,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 180, "completion_tokens": 45, "total_tokens": 225},
        }

    def _build_sse_stream(self, decision: dict[str, Any]) -> str:
        cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        frames: list[dict[str, Any]] = []
        if decision["type"] == "tool":
            tc_id = f"call_{uuid.uuid4().hex[:10]}"
            frames.append(
                {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": 1764633600,
                    "model": self.model_id,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": tc_id,
                                        "type": "function",
                                        "function": {
                                            "name": decision["name"],
                                            "arguments": json.dumps(decision["args"]),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": None,
                        }
                    ],
                }
            )
            frames.append(
                {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": 1764633600,
                    "model": self.model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                    "usage": {"prompt_tokens": 180, "completion_tokens": 45, "total_tokens": 225},
                }
            )
        else:
            frames.append(
                {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": 1764633600,
                    "model": self.model_id,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": decision["text"]},
                            "finish_reason": None,
                        }
                    ],
                }
            )
            frames.append(
                {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": 1764633600,
                    "model": self.model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 160, "completion_tokens": 30, "total_tokens": 190},
                }
            )
        return "".join(f"data: {json.dumps(f)}\n\n" for f in frames) + "data: [DONE]\n\n"


class SimulatedRouterModelServer:
    """Independent OpenAI-compatible HTTP `/v1/chat/completions` server simulating a decoupled `RouterModel`."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0, model_id: str = "gpt-router-dualevo-sim") -> None:
        self.host = host
        self.port = port
        self.model_id = model_id
        self.router_calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._httpd is not None
        h, p = self._httpd.server_address[:2]
        return f"http://{h}:{p}/v1"

    def __enter__(self) -> SimulatedRouterModelServer:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8") if length else "{}"
                payload = json.loads(raw)
                ranking_json = outer._rank_candidates(payload)
                resp = {
                    "id": f"chatcmpl-router-{uuid.uuid4().hex[:10]}",
                    "object": "chat.completion",
                    "created": 1764633600,
                    "model": str(payload.get("model") or outer.model_id),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": json.dumps(ranking_json)},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 220, "completion_tokens": 40, "total_tokens": 260},
                }
                body = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    def _rank_candidates(self, payload: dict[str, Any]) -> dict[str, Any]:
        import re

        prompt_text = "\n".join(
            _content_to_text(m.get("content", "")) for m in (payload.get("messages") or [])
        )
        blocks = re.split(r"\n### Candidate `([^`]+)`\n", prompt_text)
        target_section = blocks[0].lower() if blocks else prompt_text.lower()
        task_only = target_section.split("## nearest validation tasks")[0]

        candidates: list[tuple[str, str]] = []
        for idx in range(1, len(blocks) - 1, 2):
            candidates.append((blocks[idx].strip(), blocks[idx + 1].lower()))

        needs_discovery = any(
            kw in task_only
            for kw in (
                "sam.lee@example.com",
                "focus jazz",
                "venmo",
                "spotify",
                "enterprise_orders",
                "apac",
                "settled",
                "weighted_window_mean",
                "deep_override",
            )
        )
        needs_gate = any(
            kw in task_only
            for kw in (
                "todoist",
                "priority",
                "customer_tiers",
                "tenuremonths",
                "update ",
                "compute_backoff_delays",
                "_unverified",
            )
        )

        scored: list[tuple[float, str]] = []
        for cid, body in candidates:
            score = 0.0
            m_rate = re.search(r"overall_pass_rate=([0-9.]+)", body)
            if m_rate:
                score += float(m_rate.group(1))
            m_sim = re.search(r"similar_task_pass_rate=([0-9.]+)", body)
            if m_sim:
                score += 2.5 * float(m_sim.group(1))
            if needs_discovery and ("discovery_pagination_logic" in body or "exhaustive pagination" in body or "dbbench sql verification" in body or "swe-gym repository bugfix" in body):
                score += 4.0
            if needs_gate and ("submission_commit_verification_gate" in body or "mandatory submission" in body or "mandatory commit" in body or "mandatory test verification" in body):
                score += 4.0
            scored.append((score, cid))

        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        ranking = [cid for _, cid in scored]
        with self._lock:
            self.router_calls.append({"model": payload.get("model") or self.model_id, "ranking": ranking})
        return {
            "ranking": ranking,
            "rationale": f"Ranked {len(ranking)} orthogonal DualEvo specialists by similar-task coverage + archetype match.",
        }

