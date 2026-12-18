import { freezeMessage } from "@deepseek-ai/dsh-llm";
import {
  PRUNE_MARKER,
  codePointLength,
} from "@deepseek-ai/dsh-compaction-tool-result-pruner";

const PROGRESS_LINE_RE =
  /^(?:\s*\d{1,3}%\|.*\|\s*\d+\/\d+.*|\s*Epoch\s+\d+\/\d+\s*[:\-[].*(?:it\/s|s\/it|ETA).*|\s*\[[=#>-]{4,}\s*\].*)$/i;

export function stripProgressNoiseText(text) {
  if (typeof text !== "string" || text.length === 0) return text;
  // Normalize carriage-return in-place overwrites (keep the final frame on each line).
  const normalizedLines = text.split("\n").map((line) => {
    if (!line.includes("\r")) return line;
    const segments = line.split("\r").filter((seg) => seg.length > 0);
    return segments.length > 0 ? segments[segments.length - 1] : "";
  });
  const out = [];
  let collapsedCount = 0;
  for (const line of normalizedLines) {
    if (PROGRESS_LINE_RE.test(line)) {
      collapsedCount++;
      continue;
    }
    if (collapsedCount > 0) {
      out.push(`[... ${collapsedCount} progress lines stripped ...]`);
      collapsedCount = 0;
    }
    out.push(line);
  }
  if (collapsedCount > 0) {
    out.push(`[... ${collapsedCount} progress lines stripped ...]`);
  }
  return out.join("\n");
}

function measureBlocks(blocks) {
  let chars = 0;
  for (const block of blocks ?? []) {
    if (block.type === "text") chars += codePointLength(block.text);
  }
  return chars;
}

function pruneBlocks(blocks, config) {
  const cleanedBlocks = config.stripProgressNoise
    ? blocks.map((b) =>
        b.type === "text" ? { ...b, text: stripProgressNoiseText(b.text) } : b,
      )
    : blocks;
  const totalChars = measureBlocks(cleanedBlocks);
  const rawChars = measureBlocks(blocks);

  if (totalChars <= config.thresholdChars) {
    return totalChars < rawChars ? cleanedBlocks : null;
  }

  const removedStart = config.headChars;
  const removedEnd = totalChars - config.tailChars;
  const pruned = [];
  let consumed = 0;
  let markerInserted = false;

  for (const block of cleanedBlocks) {
    if (block.type !== "text") {
      pruned.push(block);
      continue;
    }
    const points = Array.from(block.text);
    const blockStart = consumed;
    const blockEnd = blockStart + points.length;
    const headEnd = Math.min(
      points.length,
      Math.max(0, removedStart - blockStart),
    );
    const tailStart = Math.min(
      points.length,
      Math.max(0, removedEnd - blockStart),
    );
    const marker =
      blockStart < removedEnd && blockEnd > removedStart && !markerInserted
        ? PRUNE_MARKER
        : "";
    if (marker.length > 0) markerInserted = true;
    const text =
      points.slice(0, headEnd).join("") +
      marker +
      points.slice(tailStart).join("");
    if (text.length > 0) pruned.push({ ...block, text });
    consumed = blockEnd;
  }
  return pruned;
}

// Replay-safe surface pruning matching @deepseek-ai/dsh-compaction-tool-result-pruner's exact session contract,
// extended with exemptTools and optional tqdm/\r progress-noise stripping before each step.
export function pruneSessionSurface(session, pruningConfig, { tokenMeter } = {}) {
  if (!pruningConfig?.enabled || !session?.surface?.nodes) {
    return { pruned: [], charsRemoved: 0 };
  }
  const exempt = new Set(pruningConfig.exemptTools ?? []);
  const callTools = new Map();
  for (const ev of session.events) {
    if (ev?.type === "tool/call") callTools.set(ev.data.callId, ev.data.name);
  }

  const candidates = [];
  for (const seq of [...session.surface.nodes]) {
    const event = session.events[seq];
    if (event?.type === "tool/result") candidates.push({ seq, event });
  }

  const pruned = [];
  let charsRemoved = 0;
  for (const { seq, event } of candidates) {
    const result = event.data.message.content[0];
    if (!result) continue;
    const toolName = callTools.get(result.toolCallId);
    if (toolName && exempt.has(toolName)) continue;

    const charsBefore = measureBlocks(result.content);
    const content = pruneBlocks(result.content, pruningConfig);
    if (content === null) continue;
    const charsAfter = measureBlocks(content);
    if (charsAfter >= charsBefore) continue;

    const message = freezeMessage({
      ...event.data.message,
      content: [{ ...result, content }],
    });
    const shadowedTokenCount = tokenMeter
      ? tokenMeter.estimateMessage(event.data.message)
      : Math.max(1, Math.ceil(charsBefore / 4));

    session.append("compaction/prune", {
      shadowedRange: { start: seq, end: seq },
      shadowedSeqs: [seq],
      shadowedTokenCount,
    });
    const replacement = session.append(
      "tool/result",
      { ...event.data, message },
      {
        surfaceOp: { op: "replace", start: seq, end: seq },
        sourceEventSeqs: [seq],
      },
    );
    pruned.push({
      originalSeq: seq,
      replacementSeq: replacement.seq,
      toolCallId: result.toolCallId,
      toolName: toolName ?? null,
      charsBefore,
      charsAfter,
    });
    charsRemoved += charsBefore - charsAfter;
  }
  return { pruned, charsRemoved };
}

export function resolveRetrievalPlan(
  policyResource,
  {
    explicitCall = false,
    stagnantProbes = 0,
    hasSearchURL = false,
  } = {},
) {
  if (!policyResource?.retrieval) {
    return {
      enabled: true,
      maxSnippetChars: 1200,
      internalSuccessTopK: 3,
      internalFailureTopK: 2,
      allowExternal: Boolean(explicitCall && hasSearchURL),
      externalTopK: 4,
      externalTriggerMode: "explicit_only",
      externalTimeoutMs: 5000,
      reason: "default_unconfigured",
    };
  }
  const ret = policyResource.retrieval;
  if (!explicitCall && !ret.autoStepRecall) {
    return {
      enabled: false,
      maxSnippetChars: ret.maxSnippetChars,
      internalSuccessTopK: 0,
      internalFailureTopK: 0,
      allowExternal: false,
      externalTopK: 0,
      externalTriggerMode: ret.externalTriggerMode,
      externalTimeoutMs: ret.externalTimeoutMs,
      reason: "auto_step_recall_disabled",
    };
  }

  let allowExternal = false;
  let reason = "internal_only";
  if (hasSearchURL && ret.externalTopK > 0) {
    if (ret.externalTriggerMode === "always") {
      allowExternal = true;
      reason = "external_always";
    } else if (ret.externalTriggerMode === "explicit_only") {
      allowExternal = Boolean(explicitCall);
      reason = allowExternal ? "external_explicit" : "internal_only_until_explicit";
    } else if (ret.externalTriggerMode === "on_stagnation_or_explicit") {
      const stagnated = stagnantProbes >= ret.stagnationProbeCount;
      allowExternal = Boolean(explicitCall || stagnated);
      reason = explicitCall
        ? "external_explicit"
        : stagnated
          ? `external_stagnation_unlocked(${stagnantProbes}>=${ret.stagnationProbeCount})`
          : `internal_only_healthy(${stagnantProbes}<${ret.stagnationProbeCount})`;
    } else {
      allowExternal = false;
      reason = "external_never";
    }
  }

  return {
    enabled: true,
    maxSnippetChars: ret.maxSnippetChars,
    internalSuccessTopK: ret.internalSuccessTopK,
    internalFailureTopK: ret.internalFailureTopK,
    allowExternal,
    externalTopK: allowExternal ? ret.externalTopK : 0,
    externalTriggerMode: ret.externalTriggerMode,
    externalTimeoutMs: ret.externalTimeoutMs,
    reason,
  };
}
