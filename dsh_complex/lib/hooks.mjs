import { realpathSync, statSync } from "node:fs";
import { resolve, sep } from "node:path";
import { delegationDepthOf } from "@deepseek-ai/dsh-subagent";
import { textOf } from "./workflow.mjs";

const TRACE_CITATION_PATTERN =
  /(?:trace\/[A-Za-z0-9._/-]+|_probes\/[A-Za-z0-9._/-]+|\b(?:probe|val|valid|validation|cv|fold|metric|score|auc|f1|rmse|mae|loss)[a-z0-9_.-]*\s*[:=]\s*[-+]?\d+(?:\.\d+)?)/i;

export function isRootAgent(agent) {
  if (!agent) return true;
  try {
    return delegationDepthOf(agent) === 0;
  } catch {
    return true;
  }
}

function criticFailed(outputText) {
  try {
    const parsed = JSON.parse(outputText);
    return (
      parsed !== null &&
      typeof parsed === "object" &&
      (parsed.verdict === "fail" || parsed.passed === false)
    );
  } catch {
    return false;
  }
}

export function collectSucceededTools(events = [], { currentTurnOnly = false } = {}) {
  let startIdx = 0;
  if (currentTurnOnly) {
    for (let i = events.length - 1; i >= 0; i--) {
      if (events[i].type === "turn/start") {
        startIdx = i + 1;
        break;
      }
    }
  }
  const calls = new Map();
  const seenResults = new Set();
  const succeeded = new Set();
  for (const event of events.slice(startIdx)) {
    if (event.type === "tool/call") {
      calls.set(event.data.callId, event.data.name);
      continue;
    }
    if (event.type !== "tool/result") continue;
    const result = event.data.message.content[0];
    if (!result || seenResults.has(result.toolCallId)) continue;
    seenResults.add(result.toolCallId);
    const toolName = calls.get(result.toolCallId);
    if (!toolName) continue;
    const out = textOf(result);
    if (result.isError || criticFailed(out)) {
      succeeded.delete(toolName);
    } else {
      succeeded.add(toolName);
    }
  }
  return succeeded;
}

export function evaluatePreToolGuard(
  guard,
  exec,
  { workspaceDir = process.cwd() } = {},
) {
  if (!guard) return undefined;
  const args = exec.arguments ?? {};

  for (const field of guard.requireArgFields ?? []) {
    const val = args[field];
    const present =
      typeof val === "string"
        ? val.trim().length > 0
        : val !== undefined && val !== null;
    if (!present) {
      return `${guard.message} (missing required argument: ${field})`;
    }
  }

  for (const [argKey, pattern] of Object.entries(guard.forbidArgRegex ?? {})) {
    const val = args[argKey];
    if (val === undefined || val === null) continue;
    const str = typeof val === "string" ? val : JSON.stringify(val);
    if (new RegExp(pattern).test(str)) {
      return `${guard.message} (forbidden pattern in ${argKey})`;
    }
  }

  const events = exec.agent?.session?.events ?? [];
  if ((guard.requirePriorSuccess ?? []).length > 0) {
    const succeeded = collectSucceededTools(events);
    const missing = guard.requirePriorSuccess.filter((t) => !succeeded.has(t));
    if (missing.length > 0) {
      return `${guard.message} (missing prior succeeded tools: ${missing.join(", ")})`;
    }
  }

  for (const rel of guard.requireFilesNonEmpty ?? []) {
    const abs = resolve(workspaceDir, rel);
    try {
      const root = realpathSync(workspaceDir);
      const actual = realpathSync(abs);
      if (!actual.startsWith(root + sep)) return guard.message + " (file outside workspace)";
      const st = statSync(actual);
      if (!st.isFile() || st.size <= 0) {
        return `${guard.message} (required non-empty file missing or empty: ${rel})`;
      }
    } catch {
      return `${guard.message} (required non-empty file missing: ${rel})`;
    }
  }

  return undefined;
}

// Inspects unpruned tool/result events produced since the latest assistant step and returns matching triggers once.
export function collectPendingTriggers(triggers = [], events = []) {
  if (!triggers.length || !events.length) return [];
  let turnStart = 0;
  for (let i = events.length - 1; i >= 0; i--) {
    if (events[i].type === "turn/start") {
      turnStart = i + 1;
      break;
    }
  }
  const calls = new Map();
  let lastAssistantIdx = turnStart - 1;
  for (let i = turnStart; i < events.length; i++) {
    const ev = events[i];
    if (ev.type === "tool/call") calls.set(ev.data.callId, ev.data.name);
    if (ev.type === "assistant/message" && ev.surfaceOp === "append") {
      lastAssistantIdx = i;
    }
  }
  if (lastAssistantIdx < turnStart) return [];

  const alreadyEmitted = new Set();
  const stepResults = [];
  const seenCallIds = new Set();
  for (let i = lastAssistantIdx + 1; i < events.length; i++) {
    const ev = events[i];
    if (ev.type === "user/message" && typeof ev.data.source?.plugin === "string") {
      if (ev.data.source.plugin.startsWith("hook-trigger:")) {
        alreadyEmitted.add(ev.data.source.plugin.slice("hook-trigger:".length));
      }
      continue;
    }
    if (ev.type !== "tool/result") continue;
    // Always read the original unpruned tool/result rather than a surface replace node.
    if (ev.surfaceOp && ev.surfaceOp !== "append") continue;
    const result = ev.data.message.content[0];
    if (!result || seenCallIds.has(result.toolCallId)) continue;
    seenCallIds.add(result.toolCallId);
    const toolName = calls.get(result.toolCallId);
    if (!toolName) continue;
    stepResults.push({
      toolName,
      isError: Boolean(result.isError),
      text: textOf(result),
    });
  }

  const fired = [];
  for (const trig of triggers) {
    if (alreadyEmitted.has(trig.id)) continue;
    const regex = new RegExp(trig.matchOutputRegex);
    const matched = stepResults.find(
      (r) =>
        trig.onTools.includes(r.toolName) &&
        (!trig.onErrorOnly || r.isError) &&
        regex.test(r.text),
    );
    if (matched) {
      fired.push({
        id: trig.id,
        plugin: "hook-trigger:" + trig.id,
        steerMessage: trig.steerMessage,
        autoRecallQuery: trig.autoRecallQuery,
        matchedTool: matched.toolName,
      });
    }
  }
  return fired;
}

export function evaluateStopGate(stopGates, events = []) {
  if (!stopGates) return { allow: true, missing: [] };
  let turnStart = 0;
  for (let i = events.length - 1; i >= 0; i--) {
    if (events[i].type === "turn/start") {
      turnStart = i + 1;
      break;
    }
  }
  let gateRetries = 0;
  let latestAssistantText = "";
  for (let i = turnStart; i < events.length; i++) {
    const ev = events[i];
    if (
      ev.type === "user/message" &&
      ev.data.source?.plugin === "hook-stop-gate"
    ) {
      gateRetries++;
    }
    if (ev.type === "assistant/message") {
      const txt = textOf(ev.data?.message ?? ev.data);
      if (txt.trim().length > 0) latestAssistantText = txt;
    }
  }

  if (gateRetries >= (stopGates.maxGateRetries ?? 1)) {
    return { allow: true, exhausted: true, gateRetries, missing: [] };
  }

  const missing = [];
  if ((stopGates.requireToolsSucceeded ?? []).length > 0) {
    const succeeded = collectSucceededTools(events, { currentTurnOnly: true });
    for (const reqTool of stopGates.requireToolsSucceeded) {
      if (!succeeded.has(reqTool)) missing.push(`tool:${reqTool}`);
    }
  }

  for (const sub of stopGates.requireOutputSubstrings ?? []) {
    if (!latestAssistantText.includes(sub)) {
      missing.push(`substring:${sub}`);
    }
  }

  if (
    stopGates.requireTraceCitation &&
    !TRACE_CITATION_PATTERN.test(latestAssistantText)
  ) {
    missing.push("trace_citation");
  }

  if (missing.length === 0) {
    return { allow: true, exhausted: false, gateRetries, missing: [] };
  }
  return {
    allow: false,
    exhausted: false,
    gateRetries,
    missing,
    message: `${stopGates.rejectMessage} [missing: ${missing.join(", ")}]`,
  };
}
