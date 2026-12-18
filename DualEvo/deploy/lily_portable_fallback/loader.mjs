const MODULES = {
  "tar": `
    import { execFileSync } from "node:child_process";
    import * as fs from "node:fs";
    import * as os from "node:os";
    import * as path from "node:path";
    import { Readable, Writable } from "node:stream";

    export function c(opts, entries) {
      const tmp = path.join(os.tmpdir(), "tar-c-" + Math.random().toString(36).slice(2) + ".tgz");
      const args = ["-czf", tmp, "-C", opts.cwd || "."];
      if (!entries || entries.length === 0) {
        args.push("--files-from", "/dev/null");
      } else {
        args.push(...entries);
      }
      execFileSync("tar", args);
      const buf = fs.readFileSync(tmp);
      fs.rmSync(tmp, { force: true });
      return Readable.from([buf]);
    }

    export async function x(opts) {
      execFileSync("tar", ["-xzf", opts.file, "-C", opts.cwd || "."]);
    }

    export class Parser extends Writable {
      constructor(opts = {}) {
        super();
        this._chunks = [];
        this._onReadEntry = opts.onReadEntry;
      }
      _write(chunk, _enc, cb) { this._chunks.push(chunk); cb(); }
      _final(cb) {
        const tmp = path.join(os.tmpdir(), "tar-t-" + Math.random().toString(36).slice(2) + ".tgz");
        fs.writeFileSync(tmp, Buffer.concat(this._chunks));
        const out = execFileSync("tar", ["-tzf", tmp], { encoding: "utf8" });
        fs.rmSync(tmp, { force: true });
        for (const line of out.split(/\\r?\\n/).filter(Boolean)) {
          this._onReadEntry?.({ path: line.replace(/^\\.\\//, ""), resume() {} });
        }
        cb();
      }
    }
  `,
  "diff": `
    export function diffLines(a, b) {
      if (a === b) return [{ value: a, count: String(a).split("\\n").length }];
      return [
        { value: a, removed: true, count: String(a).split("\\n").length },
        { value: b, added: true, count: String(b).split("\\n").length },
      ];
    }
    export function createTwoFilesPatch(f1, f2, oldStr, newStr) {
      return "--- " + f1 + "\\n+++ " + f2 + "\\n@@ -1 +1 @@\\n-" + oldStr + "\\n+" + newStr + "\\n";
    }
  `,
  "yaml": `
    export function parse(text) {
      const out = {};
      for (const line of String(text).split(/\\r?\\n/)) {
        const m = line.match(/^([A-Za-z0-9_-]+):\\s*(.*)$/);
        if (m) out[m[1]] = m[2].replace(/^["']|["']$/g, "");
      }
      return out;
    }
  `,
  "@earendil-works/pi-tui": `
    export class CombinedAutocompleteProvider {}
    export class Input {}
    export function fuzzyMatch() { return null; }
    export function fuzzyFilter(items) { return items; }
    export function stripTerminalSequences(s) { return String(s ?? ""); }
    export class Container {}
    export class ProcessTerminal {}
    export class Spacer {}
    export class Text {}
    export class TuiMainScreen {}
    export class Editor {}
    export class Markdown {}
    export function matchesKey() { return false; }
    export function truncateToWidth(s) { return String(s ?? ""); }
    export function visibleWidth(s) { return String(s ?? "").length; }
    export function wrapTextWithAnsi(s) { return [String(s ?? "")]; }
  `,
  "@earendil-works/pi-agent-core/node": `
    export class NodeExecutionEnv {
      constructor(opts = {}) { this.cwd = opts.cwd; }
    }
  `,
  "@earendil-works/pi-ai/providers/all": `
    export function builtinProviders() { return []; }
  `,
  "@earendil-works/pi-ai/api/anthropic-messages.lazy": `
    export function anthropicMessagesApi() { return {}; }
  `,
  "@earendil-works/pi-ai/api/openai-responses.lazy": `
    export function openAIResponsesApi() { return {}; }
  `,
  "@earendil-works/pi-ai/api/openai-completions.lazy": `
    import { createAssistantMessageEventStream } from "@earendil-works/pi-ai";

    function toOpenAIMessages(context) {
      const msgs = [];
      if (context.systemPrompt) msgs.push({ role: "system", content: context.systemPrompt });
      for (const m of context.messages || []) {
        if (m.role === "user") {
          const text = typeof m.content === "string"
            ? m.content
            : (m.content || []).map((c) => c.text || "").join("");
          msgs.push({ role: "user", content: text });
        } else if (m.role === "assistant") {
          const text = (m.content || []).filter((c) => c.type === "text").map((c) => c.text).join("");
          const tcs = (m.content || []).filter((c) => c.type === "toolCall").map((tc) => ({
            id: tc.id,
            type: "function",
            function: { name: tc.name, arguments: JSON.stringify(tc.arguments || {}) },
          }));
          const am = { role: "assistant", content: text || "" };
          if (tcs.length) am.tool_calls = tcs;
          msgs.push(am);
        } else if (m.role === "toolResult") {
          const text = (m.content || []).filter((c) => c.type === "text").map((c) => c.text).join("");
          msgs.push({ role: "tool", tool_call_id: m.toolCallId, content: text });
        }
      }
      return msgs;
    }

    function toOpenAITools(tools) {
      if (!tools || !tools.length) return undefined;
      return tools.map((t) => ({
        type: "function",
        function: { name: t.name, description: t.description || "", parameters: t.parameters || { type: "object", properties: {} } },
      }));
    }

    export function openAICompletionsApi() {
      return {
        stream(model, context, options = {}) {
          const stream = createAssistantMessageEventStream();
          (async () => {
            try {
              const reqPayload = {
                model: model.id,
                stream: true,
                messages: toOpenAIMessages(context),
                ...(context.tools?.length ? { tools: toOpenAITools(context.tools) } : {}),
              };
              if (options.onPayload) {
                const replaced = await options.onPayload(reqPayload, model);
                if (replaced !== undefined) Object.assign(reqPayload, replaced);
              }
              const fetchFn = options.fetch || globalThis.fetch;
              const url = model.baseUrl.replace(/\\/+$/, "") + "/chat/completions";
              const res = await fetchFn(url, {
                method: "POST",
                headers: { "Content-Type": "application/json", ...(model.headers || {}) },
                body: JSON.stringify(reqPayload),
                signal: options.signal,
              });
              if (!res.ok) throw new Error("HTTP " + res.status + ": " + (await res.text()));
              const rawSse = await res.text();
              let textBuf = "";
              const toolCallsByIdx = new Map();
              let usage = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } };
              let finishReason = "stop";
              for (const line of rawSse.split(/\\r?\\n/)) {
                if (!line.startsWith("data:")) continue;
                const data = line.slice(5).trim();
                if (!data || data === "[DONE]") continue;
                const chunk = JSON.parse(data);
                if (chunk.usage) {
                  usage.input = chunk.usage.prompt_tokens ?? 0;
                  usage.output = chunk.usage.completion_tokens ?? 0;
                  usage.totalTokens = chunk.usage.total_tokens ?? (usage.input + usage.output);
                }
                const choice = chunk.choices?.[0];
                if (!choice) continue;
                if (choice.finish_reason) finishReason = choice.finish_reason;
                const delta = choice.delta || {};
                if (delta.content) {
                  textBuf += delta.content;
                  stream.push({ type: "text_delta", contentIndex: 0, delta: delta.content });
                }
                if (delta.tool_calls) {
                  for (const tc of delta.tool_calls) {
                    const idx = tc.index ?? 0;
                    const cur = toolCallsByIdx.get(idx) || { id: tc.id || ("tc_" + idx), name: "", argsStr: "" };
                    if (tc.id) cur.id = tc.id;
                    if (tc.function?.name) cur.name += tc.function.name;
                    if (tc.function?.arguments) {
                      cur.argsStr += tc.function.arguments;
                      stream.push({ type: "toolcall_delta", contentIndex: idx, delta: tc.function.arguments });
                    }
                    toolCallsByIdx.set(idx, cur);
                  }
                }
              }
              const content = [];
              if (textBuf) content.push({ type: "text", text: textBuf });
              for (const tc of toolCallsByIdx.values()) {
                content.push({
                  type: "toolCall",
                  id: tc.id,
                  name: tc.name,
                  arguments: tc.argsStr ? JSON.parse(tc.argsStr) : {},
                });
              }
              const stopReason = content.some((c) => c.type === "toolCall") || finishReason === "tool_calls" ? "toolUse" : "stop";
              const msg = {
                role: "assistant",
                content,
                api: model.api,
                provider: model.provider,
                model: model.id,
                usage,
                stopReason,
                timestamp: Date.now(),
              };
              stream.push({ type: "done", reason: stopReason, message: msg });
              stream.end(msg);
            } catch (err) {
              const failed = {
                role: "assistant",
                content: [],
                api: model.api,
                provider: model.provider,
                model: model.id,
                usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
                stopReason: options.signal?.aborted ? "aborted" : "error",
                errorMessage: err?.message ?? String(err),
                timestamp: Date.now(),
              };
              stream.push({ type: "error", reason: failed.stopReason, error: failed });
              stream.end(failed);
            }
          })();
          return stream;
        }
      };
    }
  `,
  "@earendil-works/pi-ai": `
    import crypto from "node:crypto";
    export function uuidv7() { return crypto.randomUUID(); }
    export function getSupportedThinkingLevels() { return ["off"]; }
    export function defaultProviderAuthContext() {
      return { env: async (k) => process.env[k], fileExists: async () => false };
    }
    export function createAssistantMessageEventStream() {
      const queue = [];
      let waiter = null;
      let finalResult;
      let resolveResult;
      const resultPromise = new Promise((res) => { resolveResult = res; });
      return {
        push(ev) {
          if (ev.type === "done") { finalResult = ev.message; resolveResult(ev.message); }
          else if (ev.type === "error") { finalResult = ev.error; resolveResult(ev.error); }
          if (waiter) { const w = waiter; waiter = null; w({ value: ev, done: false }); }
          else queue.push(ev);
        },
        end(msg) {
          if (msg && !finalResult) { finalResult = msg; resolveResult(msg); }
          if (waiter) { const w = waiter; waiter = null; w({ value: undefined, done: true }); }
          else queue.push(null);
        },
        result() { return resultPromise; },
        [Symbol.asyncIterator]() {
          return {
            next() {
              if (queue.length > 0) {
                const item = queue.shift();
                if (item === null) return Promise.resolve({ value: undefined, done: true });
                return Promise.resolve({ value: item, done: false });
              }
              return new Promise((res) => { waiter = res; });
            }
          };
        }
      };
    }
    export function createProvider(cfg) { return cfg; }
    export function createModels() {
      const providers = new Map();
      return {
        setProvider(p) { providers.set(p.id, p); },
        getProviders() { return [...providers.values()]; },
        getProvider(id) { return providers.get(id); },
        getModels(pid) {
          if (pid) return providers.get(pid)?.models ?? [];
          return [...providers.values()].flatMap((p) => p.models ?? []);
        },
        getModel(pid, mid) { return (providers.get(pid)?.models ?? []).find((m) => m.id === mid); },
        async refresh() {},
        async checkAuth() { return true; },
        async getAvailable() { return this.getModels(); },
        async getAuth() { return { apiKey: "none" }; },
        async login() {},
        async logout() {},
        stream(model, context, options) {
          const p = providers.get(model.provider);
          return p.api.stream(model, context, options);
        },
        streamSimple(model, context, options) {
          return this.stream(model, context, options);
        },
        async complete(model, context, options) { return this.stream(model, context, options).result(); },
        async completeSimple(model, context, options) { return this.streamSimple(model, context, options).result(); },
        streamDeferred() { throw new Error("unsupported"); },
        fetchDeferred() { throw new Error("unsupported"); },
        cancelDeferred() { throw new Error("unsupported"); },
      };
    }
    export function fauxText(text) { return { type: "text", text }; }
    export function fauxToolCall(name, args) { return { type: "toolCall", id: crypto.randomUUID(), name, arguments: args }; }
    export function fauxAssistantMessage(content, opts = {}) {
      const arr = typeof content === "string" ? [{ type: "text", text: content }] : content;
      return { role: "assistant", content: arr, api: "faux", provider: "faux", model: "faux-1", stopReason: opts.stopReason ?? "stop", usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } }, timestamp: Date.now() };
    }
    export function fauxProvider(cfg) { return { provider: { id: "faux", models: cfg.models || [], api: {} } }; }
  `,
  "@earendil-works/pi-agent-core": `
    import crypto from "node:crypto";
    import * as fsp from "node:fs/promises";
    import * as path from "node:path";

    export const BRANCH_SUMMARY_PREFIX = "<branch_summary>";
    export const COMPACTION_SUMMARY_PREFIX = "<compaction_summary>";
    export const DEFAULT_MAX_BYTES = 50 * 1024;
    export const BACKGROUND_CONTEXT = {};
    export class ExecutionError extends Error {}
    export class FileError extends Error {}
    export const ok = (v) => ({ ok: true, value: v });
    export const err = (e) => ({ ok: false, error: e });
    export function getOrThrow(r) { if (r && r.error) throw r.error; return r?.value ?? r; }
    export function sanitizeBinaryOutput(s) { return String(s ?? ""); }
    export function formatSize(n) { return n + "B"; }
    export function truncateHead(text, opts = {}) {
      const lines = String(text).split("\\n");
      const maxLines = opts.maxLines ?? 2000;
      const shown = lines.slice(0, maxLines).join("\\n");
      return { content: shown, truncated: lines.length > maxLines, totalLines: lines.length, outputLines: Math.min(lines.length, maxLines), totalBytes: Buffer.byteLength(text), outputBytes: Buffer.byteLength(shown), truncatedBy: lines.length > maxLines ? "lines" : null, firstLineExceedsLimit: false };
    }
    export function truncateTail(text, opts = {}) {
      const lines = String(text).split("\\n");
      const maxLines = opts.maxLines ?? 2000;
      const shown = lines.slice(-maxLines).join("\\n");
      return { content: shown, truncated: lines.length > maxLines, totalLines: lines.length, outputLines: Math.min(lines.length, maxLines), totalBytes: Buffer.byteLength(text), outputBytes: Buffer.byteLength(shown), truncatedBy: lines.length > maxLines ? "lines" : null, lastLinePartial: false };
    }
    export function formatSkillsForSystemPrompt(skills) {
      if (!skills?.length) return "";
      return "<available_skills>\\n" + skills.map((s) => s.name + ": " + (s.description || "") + " (" + s.location + ")").join("\\n") + "\\n</available_skills>";
    }

    const mkTool = (name, properties, required) => () => ({
      name,
      label: name,
      description: "Pi " + name + " tool",
      parameters: { type: "object", properties, required },
      execute: async () => ({ content: [] }),
    });
    export const createReadTool = mkTool("read", { path: { type: "string" }, offset: { type: "number" }, limit: { type: "number" } }, ["path"]);
    export const createBashTool = mkTool("bash", { command: { type: "string" }, timeout: { type: "number" } }, ["command"]);
    export const createEditTool = mkTool("edit", { path: { type: "string" }, edits: { type: "array" } }, ["path", "edits"]);
    export const createWriteTool = mkTool("write", { path: { type: "string" }, content: { type: "string" } }, ["path", "content"]);

    class InMemorySession {
      constructor(metadata, filePath) {
        this.metadata = metadata;
        this.filePath = filePath;
        this.entries = [];
        let seq = 0;
        this.idGenerator = { next: () => "op_" + (++seq) + "_" + crypto.randomUUID().slice(0, 8) };
      }
      async append(entry) {
        const rec = entry.parentId === undefined
          ? { ...entry, parentId: this.entries.at(-1)?.id ?? null }
          : entry;
        this.entries.push(rec);
        await fsp.mkdir(path.dirname(this.filePath), { recursive: true });
        await fsp.appendFile(this.filePath, JSON.stringify(rec) + "\\n");
        return rec;
      }
      async getEntry(id) { return this.entries.find((e) => e.id === id); }
      async findEntries() { return [...this.entries]; }
    }

    export class JsonlSessionRepo {
      constructor(opts) {
        this.sessionsRoot = opts.sessionsRoot;
        this._sessions = new Map();
      }
      async create(init) {
        const id = "sess_" + crypto.randomUUID().replace(/-/g, "").slice(0, 12);
        const meta = { id, cwd: init.cwd || "/workspace", createdAt: Date.now(), updatedAt: Date.now() };
        const fp = path.join(this.sessionsRoot, id + ".jsonl");
        await fsp.mkdir(this.sessionsRoot, { recursive: true });
        await fsp.writeFile(fp, JSON.stringify({ type: "meta", ...meta }) + "\\n");
        const s = new InMemorySession(meta, fp);
        this._sessions.set(id, s);
        return s;
      }
      async list() { return [...this._sessions.values()].map((s) => s.metadata); }
      async open(meta) {
        if (this._sessions.has(meta.id)) return this._sessions.get(meta.id);
        const s = new InMemorySession(meta, path.join(this.sessionsRoot, meta.id + ".jsonl"));
        this._sessions.set(meta.id, s);
        return s;
      }
      async delete(meta) {
        this._sessions.delete(meta.id);
        await fsp.rm(path.join(this.sessionsRoot, meta.id + ".jsonl"), { force: true });
      }
      async fork(meta) { return this.create({ cwd: meta.cwd }); }
      async close() {}
    }

    export class AgentHarness {
      constructor(cfg) {
        this.cfg = cfg;
        this._hookHandlers = new Map();
        this._eventHandlers = new Map();
        this.hooks = {
          on: (name, fn) => {
            const arr = this._hookHandlers.get(name) || [];
            arr.push(fn);
            this._hookHandlers.set(name, arr);
          }
        };
        this.events = {
          on: (name, fn) => {
            const arr = this._eventHandlers.get(name) || [];
            arr.push(fn);
            this._eventHandlers.set(name, arr);
          }
        };
        this._model = cfg.model;
        this._thinking = cfg.thinkingLevel || "off";
        this._ops = new Map();
      }
      static async create(cfg) {
        const harness = new AgentHarness(cfg);
        return { harness, open: [] };
      }
      _emit(name, ev) {
        for (const fn of this._eventHandlers.get(name) || []) fn(ev);
      }
      async _runHook(name, ev) {
        let out;
        for (const fn of this._hookHandlers.get(name) || []) {
          const r = await fn(ev);
          if (r !== undefined) out = r;
        }
        return out;
      }
      async setName() {}
      async getCompactionSettings() { return this.cfg.compaction || { enabled: true, reserveTokens: 16384, keepRecentTokens: 20000 }; }
      async close() {}
      async lane() {
        const h = this;
        return {
          async getModel() { return h._model; },
          async setModel(ref) { h._model = h.cfg.models.getModel(ref.provider, ref.modelId) || h._model; return ok(undefined); },
          async getThinkingLevel() { return h._thinking; },
          async setThinkingLevel(lvl) { h._thinking = lvl; return ok(undefined); },
          async accept(op) {
            const ac = new AbortController();
            h._ops.set(op.operationId, { prompt: op.prompt, aborted: false, ac, started: false });
            return ok({ operationId: op.operationId });
          },
          async requestAbort(opId) {
            const op = h._ops.get(opId);
            if (op) { op.aborted = true; op.ac.abort(); }
            return ok(undefined);
          },
          async drive({ operationId }) {
            const op = h._ops.get(operationId);
            if (!op) return ok({ kind: "settled", outcome: { status: "failed", error: { message: "unknown op" } } });
            const fromTipId = h.cfg.session.entries.at(-1)?.id ?? null;
            const mkOutcome = (extra) => ({
              fromTipId,
              tipId: h.cfg.session.entries.at(-1)?.id ?? null,
              ...extra,
            });
            const messages = h.cfg.session.entries.filter((e) => e.type === "message").map((e) => e.message);
            const userMsg = { role: "user", content: [{ type: "text", text: op.prompt }], timestamp: Date.now() };
            messages.push(userMsg);
            const uEntryId = "ent_" + crypto.randomUUID().slice(0, 8);
            h._emit("message_start", { message: userMsg });
            await h.cfg.session.append({ id: uEntryId, type: "message", message: userMsg });
            h._emit("message_end", { entryId: uEntryId, message: userMsg });

            const toolsList = h.cfg.tools || [];
            const toolDefs = toolsList.map((t) => ({ name: t.name, description: t.description, parameters: t.parameters }));
            const usageTotals = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { total: 0 } };

            try {
              while (!op.aborted) {
                h._emit("turn_start", {});
                let sysPrompt = typeof h.cfg.systemPrompt === "function" ? h.cfg.systemPrompt() : h.cfg.systemPrompt;
                let reqMessages = [...messages];
                const transformed = await h._runHook("transform_context", {
                  messages: reqMessages,
                  systemPrompt: sysPrompt,
                });
                if (transformed?.messages) reqMessages = transformed.messages;
                if (transformed?.systemPrompt !== undefined) sysPrompt = transformed.systemPrompt;

                await h._runHook("before_request", { step: "assistant", attempt: 1 });
                const context = { systemPrompt: sysPrompt, messages: reqMessages, tools: toolDefs };
                const stream = h.cfg.models.streamSimple(h._model, context, { signal: op.ac.signal });
                h._emit("message_start", { message: { role: "assistant" } });
                for await (const ev of stream) {
                  if (ev.type === "text_delta" || ev.type === "thinking_delta" || ev.type === "toolcall_delta") {
                    h._emit("message_update", { event: ev });
                  }
                }
                const aMsg = await stream.result();
                if (aMsg.usage) {
                  usageTotals.input += aMsg.usage.input || 0;
                  usageTotals.output += aMsg.usage.output || 0;
                  usageTotals.totalTokens += aMsg.usage.totalTokens || 0;
                  h._emit("usage", { totals: usageTotals });
                }
                const aEntryId = "ent_" + crypto.randomUUID().slice(0, 8);
                messages.push(aMsg);
                await h.cfg.session.append({ id: aEntryId, type: "message", message: aMsg });
                h._emit("message_end", { entryId: aEntryId, message: aMsg });
                await h._runHook("after_response", { message: aMsg });

                if (aMsg.stopReason === "error" || aMsg.stopReason === "aborted") {
                  h._emit("turn_end", { message: aMsg, toolResults: [] });
                  const status = aMsg.stopReason === "aborted" || op.aborted ? "aborted" : "failed";
                  return ok({ kind: "settled", outcome: mkOutcome({ status, ...(aMsg.errorMessage ? { error: { message: aMsg.errorMessage } } : {}) }) });
                }

                const toolCalls = (aMsg.content || []).filter((c) => c.type === "toolCall");
                if (!toolCalls.length) {
                  h._emit("turn_end", { message: aMsg, toolResults: [] });
                  return ok({ kind: "settled", outcome: mkOutcome({ status: op.aborted ? "aborted" : "completed" }) });
                }

                const toolResults = [];
                const toolCtx = h.cfg.toolContext();
                let terminatedByHook = false;
                for (const tc of toolCalls) {
                  if (op.aborted) break;
                  let callArgs = tc.arguments;
                  const beforeOut = await h._runHook("before_tool", {
                    toolCallId: tc.id,
                    toolName: tc.name,
                    args: callArgs,
                  });
                  if (beforeOut?.args !== undefined) callArgs = beforeOut.args;
                  if (beforeOut?.block) {
                    const reason = beforeOut.block.reason || "Blocked by before_tool hook";
                    const blockedRes = {
                      content: [{ type: "text", text: reason }],
                      details: {
                        blocked: true,
                        terminate: Boolean(beforeOut.block.terminate),
                        lilyWorkflowGateBlocked: reason.startsWith("[Workflow Gate Blocked"),
                      },
                    };
                    h._emit("tool_start", { toolCallId: tc.id, toolName: tc.name, args: callArgs });
                    h._emit("tool_end", { toolCallId: tc.id, toolName: tc.name, result: blockedRes, isError: true });
                    const trMsg = {
                      role: "toolResult",
                      toolCallId: tc.id,
                      toolName: tc.name,
                      content: blockedRes.content,
                      details: blockedRes.details,
                      isError: true,
                      timestamp: Date.now(),
                    };
                    const trEntryId = "ent_" + crypto.randomUUID().slice(0, 8);
                    messages.push(trMsg);
                    await h.cfg.session.append({ id: trEntryId, type: "message", message: trMsg });
                    toolResults.push(trMsg);
                    if (beforeOut.block.terminate) {
                      terminatedByHook = true;
                      break;
                    }
                    continue;
                  }

                  h._emit("tool_start", { toolCallId: tc.id, toolName: tc.name, args: callArgs });
                  const spec = toolsList.find((t) => t.name === tc.name);
                  let res;
                  let isError = false;
                  if (!spec) {
                    res = { content: [{ type: "text", text: "Unknown tool: " + tc.name }], details: {} };
                    isError = true;
                  } else {
                    try {
                      const preparedArgs = spec.prepareArguments ? spec.prepareArguments(callArgs) : callArgs;
                      const inv = { invocationId: "inv_" + operationId + "_" + tc.id, operationId };
                      const execCtx = { abortSignal: op.ac.signal };
                      res = await spec.execute(tc.id, preparedArgs, (partial) => {
                        h._emit("tool_update", { toolCallId: tc.id, partialResult: partial });
                      }, toolCtx, inv, execCtx);
                    } catch (e) {
                      res = { content: [{ type: "text", text: e?.message ?? String(e) }], details: {} };
                      isError = true;
                    }
                  }
                  const hookOverride = await h._runHook("after_tool", {
                    toolCallId: tc.id,
                    toolName: tc.name,
                    args: callArgs,
                    content: res.content,
                    details: res.details,
                    isError,
                  });
                  if (hookOverride) {
                    if (hookOverride.content !== undefined) res = { ...res, content: hookOverride.content };
                    if (hookOverride.details !== undefined) res = { ...res, details: hookOverride.details };
                    if (hookOverride.isError !== undefined) isError = Boolean(hookOverride.isError);
                  }
                  h._emit("tool_end", { toolCallId: tc.id, toolName: tc.name, result: res, isError });
                  const trMsg = {
                    role: "toolResult",
                    toolCallId: tc.id,
                    toolName: tc.name,
                    content: res.content,
                    details: res.details,
                    isError,
                    timestamp: Date.now(),
                  };
                  const trEntryId = "ent_" + crypto.randomUUID().slice(0, 8);
                  messages.push(trMsg);
                  await h.cfg.session.append({ id: trEntryId, type: "message", message: trMsg });
                  toolResults.push(trMsg);
                  if (hookOverride?.terminate) {
                    terminatedByHook = true;
                    break;
                  }
                }
                h._emit("turn_end", { message: aMsg, toolResults });
                if (terminatedByHook) {
                  return ok({ kind: "settled", outcome: mkOutcome({ status: "completed" }) });
                }
              }
              return ok({ kind: "settled", outcome: mkOutcome({ status: "aborted" }) });
            } catch (e) {
              return ok({ kind: "settled", outcome: mkOutcome({ status: "failed", error: { message: e?.message ?? String(e) } }) });
            }
          },
          async steer() { return ok(undefined); },
          async compact() { return ok(undefined); },
          async navigateTree() { return ok(undefined); },
          async getTipId() { return h.cfg.session.entries.at(-1)?.id ?? null; },
          async findEntries() { return [...h.cfg.session.entries]; },
        };
      }
    }
  `,
};

export async function resolve(specifier, context, nextResolve) {
  if (specifier in MODULES) {
    return {
      url: "data:text/javascript;charset=utf-8," + encodeURIComponent(MODULES[specifier]),
      shortCircuit: true,
    };
  }
  return nextResolve(specifier, context);
}
