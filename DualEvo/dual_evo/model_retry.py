"""Bounded retries for model inference only. No tools, task execution, or grading decisions."""
from __future__ import annotations

import email.utils
import errno
import http.client
import json
import logging
import math
import os
import random
import socket
import ssl
import time
import urllib.error
import uuid

RETRYABLE = frozenset({408, 429, 500, 502, 503, 504})
LOG = logging.getLogger("dual_evo.model_retry")


class ModelCallError(RuntimeError):
    """Terminal transport failure, not an invalid proposal or a wrong answer."""


def retries():
    value = int(os.environ.get("DUALEVO_MODEL_RETRIES", "3"))
    if not 0 <= value <= 3:
        raise ValueError("DUALEVO_MODEL_RETRIES must be 0..3")
    return value


def retry_after(value):
    if not value:
        return 0.0
    try:
        seconds = float(value)
        if math.isfinite(seconds):
            return max(0.0, seconds)
    except (ValueError, TypeError):
        try:
            return max(0.0, email.utils.parsedate_to_datetime(value).timestamp() - time.time())
        except (TypeError, ValueError, OverflowError, OSError, AttributeError):
            pass
    return 0.0


def backoff(index, minimum=0.0):
    base = 2 ** (index + 1)
    return max(minimum, base + random.uniform(0, base))


def transport_error(exc):
    """Classify transport errors only, including requests when installed."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code, exc.headers or {}
    if isinstance(exc, urllib.error.URLError):
        exc = exc.reason
    if isinstance(exc, (ssl.SSLError, ssl.CertificateError)):
        return None
    if isinstance(exc, (TimeoutError, ConnectionError, http.client.IncompleteRead)):
        return 0, {}
    if isinstance(exc, OSError) and exc.errno in {
        errno.ENETUNREACH, errno.EHOSTUNREACH, socket.EAI_AGAIN, errno.ETIMEDOUT,
    }:
        return 0, {}
    if type(exc).__module__.startswith("requests."):
        from requests import exceptions as rex
        if isinstance(exc, rex.HTTPError) and exc.response is not None:
            return exc.response.status_code, exc.response.headers
        if isinstance(exc, (rex.ConnectionError, rex.Timeout, rex.ChunkedEncodingError)) and not isinstance(exc, rex.SSLError):
            return 0, {}
    return None


def model_call(send, *, role, timeout_s, adapt=None, deadline=None):
    """send(index, trace_headers, timeout_s) returns one complete non-stream response.

    Compatibility changes consume the same attempt budget. Never replay a partially
    delivered stream. deadline is optional Unix time, inherited from the task.
    """
    if deadline is None and os.environ.get("SAB_DEADLINE"):
        deadline = float(os.environ["SAB_DEADLINE"])
    request_id = uuid.uuid4().hex
    limit = retries()
    for index in range(limit + 1):
        remaining = deadline - time.time() if deadline is not None else math.inf
        if remaining <= 0:
            raise ModelCallError(f"{role}: task deadline reached") from None
        trace = {"X-Request-ID": request_id, "X-Attempt-ID": f"{request_id}-{index}"}
        try:
            return send(index, trace, min(timeout_s, remaining))
        except Exception as exc:
            info = transport_error(exc)
            if info is None:
                raise
            status, headers = info
            try:
                hint = headers.get("Retry-After") or headers.get("retry-after")
                if status and status not in RETRYABLE:
                    if status in (400, 422) and index < limit and adapt and adapt(exc):
                        continue
                    raise ModelCallError(f"{role}: HTTP {status} (non-retryable)") from None
                minimum = retry_after(hint)
                delay = backoff(index, minimum) if index < limit else None
                if delay is not None and (delay > 60 or (deadline is not None and time.time() + delay >= deadline)):
                    delay = None
                LOG.warning("%s", json.dumps(dict(event="model_retry" if delay is not None else "model_exhausted",
                    request_id=request_id, role=role, attempt=index, status=status or "transport",
                    wait_ms=round(1000 * delay) if delay is not None else None)))
                if delay is None:
                    raise ModelCallError(f"{role}: {status or 'transport'} after {index+1} attempt(s)") from None
            finally:
                if isinstance(exc, urllib.error.HTTPError):
                    exc.close()
                elif getattr(exc, "response", None) is not None:
                    exc.response.close()
        time.sleep(delay)


def post_vote(routes, payload, *, connect_timeout=8):
    """One independent vote. Preserve the existing sampling compatibility fallback."""
    import requests

    def send(index, trace, timeout):
        url, keyfile = routes[index % len(routes)]
        headers = {"Authorization": "Bearer " + keyfile.read_text().strip(), **trace}
        response = requests.post(url, headers=headers, json=payload, timeout=(min(connect_timeout, timeout), timeout))
        response.raise_for_status()
        return url, response.json()

    def adapt(exc):
        text = exc.response.text.lower()
        if any(k in payload and k in text for k in ("temperature", "top_p")):
            payload.pop("temperature", None)
            payload.pop("top_p", None)
            return True
        return False

    return model_call(send, role="visual_judge", timeout_s=180, adapt=adapt)
