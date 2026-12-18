// Only pre-delivery model requests are replayable. Never wrap tool execution.
import { randomUUID } from "node:crypto";
import { setTimeout as sleep } from "node:timers/promises";

export class ModelCallError extends Error {}
export const transient = new Set([408, 429, 500, 502, 503, 504]);
const network = new Set(["ECONNRESET", "ECONNREFUSED", "ECONNABORTED", "EPIPE",
  "ETIMEDOUT", "EHOSTUNREACH", "ENETUNREACH", "EAI_AGAIN", "UND_ERR_SOCKET",
  "UND_ERR_HEADERS_TIMEOUT", "UND_ERR_CONNECT_TIMEOUT", "UND_ERR_BODY_TIMEOUT"]);

export function retryAfterMs(value) {
  if (!value) return 0;
  const n = Number(value);
  if (Number.isFinite(n)) return Math.max(0, n * 1000);
  const stamp = Date.parse(value);
  return Number.isFinite(stamp) ? Math.max(0, stamp - Date.now()) : 0;
}

export function retryCount() {
  const raw = process.env.DUALEVO_MODEL_RETRIES ?? "3";
  if (!/^[0-3]$/.test(raw)) throw new Error("DUALEVO_MODEL_RETRIES must be 0..3");
  return Number(raw);
}

// send resolves on response headers. Once returned to the caller, no replay is possible.
export async function modelRequest(send, {
  role, signal, deadline = Infinity, log = row => console.error(JSON.stringify(row)),
  wait = sleep, random = Math.random, adapt,
}) {
  const requestId = randomUUID();
  const limit = retryCount();
  for (let attempt = 0; ; attempt++) {
    signal?.throwIfAborted();
    const remaining = deadline - Date.now();
    if (!(remaining > 0)) throw new ModelCallError(role + ": deadline reached");
    const trace = { "X-Request-ID": requestId, "X-Attempt-ID": requestId + "-" + attempt };
    let response, status, minimum = 0;
    try {
      response = await send({ attempt, trace, remaining, signal });
      status = response.statusCode ?? response.status;
    } catch (error) {
      signal?.throwIfAborted();
      if (error.name !== "TimeoutError" && !network.has(error.cause?.code ?? error.code))
        throw new ModelCallError(role + ": request failed", { cause: error });
      status = 0;
    }
    if (response) {
      if (status === 400 && adapt && attempt < limit && await adapt(response)) continue;
      if (!transient.has(status)) return response;
      minimum = retryAfterMs(response.headers?.get?.("retry-after") ?? response.headers?.["retry-after"]);
    }
    const base = 2000 * 2 ** attempt;
    const delay = Math.max(minimum, Math.floor(base * (1 + random())));
    const retry = attempt < limit && delay <= 60000 && Date.now() + delay < deadline;
    log({ event: retry ? "model_retry" : "model_exhausted", request_id: requestId,
      role, attempt, status: status || "transport", wait_ms: retry ? delay : null });
    if (!retry) {
      if (response) return response;
      throw new ModelCallError(role + ": transport failure");
    }
    if (response?.body?.cancel) await response.body.cancel().catch(() => {});
    else response?.destroy?.();
    await wait(delay, undefined, { signal });
  }
}

export async function fetchModel(url, options, { role, signal, timeoutMs, adapt }) {
  const deadline = process.env.SAB_DEADLINE ? Number(process.env.SAB_DEADLINE) * 1000 : Infinity;
  const res = await modelRequest(({trace, remaining}) => {
    const timeout = AbortSignal.timeout(Math.max(1, Math.floor(Math.min(remaining, timeoutMs))));
    return fetch(url, { ...options, headers: { ...options.headers, ...trace },
      signal: signal ? AbortSignal.any([timeout, signal]) : timeout });
  }, { role, deadline, signal, adapt });
  if (!res.ok) {
    await res.body?.cancel().catch(() => {});
    throw new ModelCallError(role + " HTTP " + res.status);
  }
  try {
    return await res.json();
  } catch (err) {
    signal?.throwIfAborted();
    if (err instanceof SyntaxError) throw err;
    throw new ModelCallError(role + ": incomplete response", { cause: err });
  }
}
