import http from "node:http";
import { appendFileSync } from "node:fs";
import { modelRequest } from "./model_retry.mjs";

// Each request owns exactly one backoff loop. Stop on disconnect. After headers
// are forwarded, a broken stream must propagate; never splice in a second one.
export async function forward(req, res, options, payload, meta, observe) {
  const controller = new AbortController();
  const { signal } = controller;
  const deadline = Number(req.headers["x-dualevo-deadline-ms"] ?? Infinity);
  const log = row => {
    if (process.env.SAB_WIRE_LOG)
      appendFileSync(process.env.SAB_WIRE_LOG, JSON.stringify({at:new Date(), ...row})+"\n");
  };
  res.once("close", () => controller.abort());
  if (res.destroyed) return;
  let current;
  try {
    const reply = await modelRequest(({ attempt, trace, remaining }) => new Promise((resolve, reject) => {
      const upstream = http.request({ ...options, method:"POST", signal, headers: {
        ...options.headers, ...trace, "content-type":"application/json",
        "content-length": Buffer.byteLength(payload),
      }});
      current = upstream;
      const timer = setTimeout(() => {
        upstream.destroy(Object.assign(new Error("headers timeout"), {code:"ETIMEDOUT"}));
      }, Math.min(1800000, remaining));
      upstream.once("response", response => {
        clearTimeout(timer);
        response.once("error", () => {
          if (res.headersSent) res.destroy();
        });
        log({ ...meta, attempt, status:response.statusCode, request_id:trace["X-Request-ID"] });
        resolve(response);
      });
      upstream.once("error", error => {
        clearTimeout(timer);
        reject(error);
      });
      upstream.end(payload);
    }), {role:"executor", signal, deadline,
      log: ({status, ...row}) => log({...row, retry_status:status})});
    if (signal.aborted) { reply.destroy(); return; }
    if (reply.destroyed && !reply.complete) throw new Error("response closed");
    if (observe) observe(reply, log);
    res.writeHead(reply.statusCode, {
      "content-type":reply.headers["content-type"] || "application/json",
      ...(reply.headers["retry-after"] ? {"retry-after":reply.headers["retry-after"]} : {}),
    });
    reply.once("aborted", () => res.destroy());
    reply.pipe(res);
  } catch {
    current?.destroy();
    if (signal.aborted || res.destroyed) return;
    if (res.headersSent) res.destroy();
    else res.writeHead(502).end();
  }
}
