// Reduce committed, model-ordered native DSH events. A new user turn starts a new workflow.
// Deduplicates tool/result events by toolCallId so surface pruning replacements never double-transition.
export function turnState(events, workflow) {
  const state = {
    phase: workflow?.start,
    retries: 0,
    gateRetries: 0,
    lastError: "",
    query: "",
    turn: 0,
    succeededTools: new Set(),
    stagnantProbes: 0,
  };
  const calls = new Map();
  const seenResults = new Set();
  for (let i = events.length - 1; i >= 0; i--) {
    if (events[i].type !== "turn/start") continue;
    state.turn = events[i].data.turn;
    for (const event of events.slice(i + 1)) {
      const { type, data } = event;
      if (type === "user/message") {
        if (data.source.kind === "user") state.query = textOf(data);
        if (data.source.plugin === "resource-continuation") state.retries++;
        if (data.source.plugin === "hook-stop-gate") state.gateRetries++;
        if (data.source.plugin === "resource-recall") state.lastError = "";
      }
      if (type === "tool/call") calls.set(data.callId, data.name);
      if (type !== "tool/result") continue;
      const result = data.message.content[0];
      if (!result || seenResults.has(result.toolCallId)) continue;
      seenResults.add(result.toolCallId);
      const tool = calls.get(result.toolCallId);
      if (!tool) continue;
      const outputText = textOf(result);
      const outcome = parseToolOutcome(outputText);
      if (result.isError || outcome?.verdict === "fail" || outcome?.passed === false) {
        state.lastError = tool + " " + outputText.slice(0, 640);
      } else {
        state.succeededTools.add(tool);
        if (typeof outcome?.improved_over_incumbent === "boolean") {
          state.stagnantProbes = outcome.improved_over_incumbent ? 0 : state.stagnantProbes + 1;
        }
        if (workflow) {
          const rules = workflow.phases[state.phase]?.onSuccess ?? {};
          if (Object.hasOwn(rules, tool)) state.phase = rules[tool];
        }
      }
    }
    break;
  }
  return state;
}

export function textOf(message) {
  return (message.content ?? [])
    .filter((b) => b.type === "text")
    .map((b) => b.text)
    .join("\n");
}

function parseToolOutcome(text) {
  if (!text.startsWith("{")) return;
  try {
    return JSON.parse(text);
  } catch {
    // Plain tool output can begin with a brace.
    return;
  }
}
