import {
  revisionPattern,
  loadRevisionSync,
  extractModules,
  diffModules,
} from "../lib/bundle.mjs";
import { outcomes } from "../lib/recall.mjs";
import { listRuns, trajectory } from "./trajectories.mjs";
import { textOf } from "../lib/workflow.mjs";

const dimensions = {
  task_id: "task_id",
  round_id: "round",
  harness_version: "revision",
  harness_module: "module",
};

const clip = (s, n = 220) => {
  const t = String(s ?? "")
    .replace(/\s+/g, " ")
    .trim();
  return t.length > n ? t.slice(0, n - 1) + "…" : t;
};

const ref = (run, row) =>
  `trace/${run}/${encodeURIComponent(row.session_id)}/${row.event.seq}`;

const failure = (text) => {
  const s = clip(text, 140);
  if (!s) return "empty error";
  const m = s.match(/^([A-Za-z0-9_. -]{1,48}:)/);
  return m ? m[1] + " " + clip(s.slice(m[1].length), 72) : clip(s, 96);
};

function parseJsonObject(raw) {
  if (raw && typeof raw === "object") return raw;
  if (typeof raw !== "string") return null;
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : null;
  } catch {
    return null;
  }
}

const keyOrder = (v) =>
  Array.isArray(v)
    ? v.map(keyOrder)
    : v && typeof v === "object"
      ? Object.fromEntries(
          Object.keys(v)
            .sort()
            .map((k) => [k, keyOrder(v[k])]),
        )
      : v;

function callTarget(tool, raw) {
  if (raw == null || raw === "") return tool;
  const v = parseJsonObject(raw);
  if (!v) return `${tool}(${clip(raw, 96)})`;
  return `${tool}(${clip(JSON.stringify(keyOrder(v)), 120)})`;
}

function computeModuleTrace(
  rows,
  rootRows,
  attempts,
  recallRefs,
  triggerMap,
  stopGateBlocks,
  prunedCount,
  revRecord,
) {
  if (!revRecord) return null;
  const res = revRecord.resources;
  const w = res.workflow;
  const startPhase = w ? (w.start ?? w.initial ?? null) : null;
  const visitedPhases = new Set();
  let currentPhase = startPhase;
  if (currentPhase) visitedPhases.add(currentPhase);
  let continuations = 0;
  let exhausted = false;
  let workflowGuardBlocks = 0;
  let stopGateEvaluated = false;

  const rootCalls = new Map();
  const rootSeenResults = new Set();
  for (const row of rootRows) {
    const { type, data, surfaceOp } = row.event;
    if (type === "turn/start") {
      currentPhase = startPhase;
      if (currentPhase) visitedPhases.add(currentPhase);
      continue;
    }
    if (type === "turn/end") {
      stopGateEvaluated = true;
      continue;
    }
    if (type === "user/message") {
      const p = data.source?.plugin;
      if (p === "resource-continuation") continuations++;
      else if (p === "resource-exhausted") exhausted = true;
      else if (p === "hook-stop-gate") stopGateEvaluated = true;
      continue;
    }
    if (type === "tool/call") {
      rootCalls.set(data.callId, data.name);
      continue;
    }
    if (type === "tool/result") {
      if (surfaceOp && surfaceOp !== "append") continue;
      const result = data.message?.content?.[0];
      if (!result || rootSeenResults.has(result.toolCallId)) continue;
      rootSeenResults.add(result.toolCallId);
      const outText = textOf(result);
      if (
        result.isError &&
        outText.includes("Tool unavailable during this phase")
      ) {
        workflowGuardBlocks++;
      }
      if (w && !result.isError && currentPhase && w.phases[currentPhase]) {
        const toolName = rootCalls.get(result.toolCallId);
        const next = w.phases[currentPhase].onSuccess?.[toolName];
        if (next) {
          currentPhase = next;
          visitedPhases.add(next);
        }
      }
    }
  }

  const invokedTools = new Set();
  const guardBlockedTools = new Set();
  const invokedSkills = new Set();
  const invokedMemoryIds = new Set();
  const invokedSubagentRoles = new Set();

  for (const a of attempts) {
    invokedTools.add(a.tool);
    if (a.tool.startsWith("subagent_")) {
      invokedSubagentRoles.add(a.tool.slice("subagent_".length));
    }
    if (
      a.error &&
      res.hooks?.preToolGuards?.[a.tool] &&
      a.output.includes(res.hooks.preToolGuards[a.tool].message)
    ) {
      guardBlockedTools.add(a.tool);
    }
    if (a.tool === "skill" && !a.error && typeof a.parsedArgs?.name === "string") {
      invokedSkills.add(a.parsedArgs.name);
    }
    if (
      a.tool === "res_memory" &&
      !a.error &&
      typeof a.parsedArgs?.id === "string"
    ) {
      const mid = a.parsedArgs.id;
      // Listing IDs exposes the catalog, not the contents of every note.
      if (mid !== "*" && Object.hasOwn(res.memory ?? {}, mid)) {
        invokedMemoryIds.add(mid);
      }
    }
  }

  for (const r of recallRefs) {
    for (const k of Object.keys(res.memory ?? {})) {
      if (r.rawText.includes(`"id":"${k}"`)) invokedMemoryIds.add(k);
    }
  }

  const exposedGuidanceTools = new Set();
  if (!w) {
    for (const t of Object.keys(res.tool?.guidance ?? {}))
      exposedGuidanceTools.add(t);
  } else {
    for (const ph of visitedPhases) {
      const allow = w.phases[ph]?.allow;
      if (!allow) {
        for (const t of Object.keys(res.tool?.guidance ?? {}))
          exposedGuidanceTools.add(t);
      } else {
        for (const t of allow) {
          if (Object.hasOwn(res.tool?.guidance ?? {}, t))
            exposedGuidanceTools.add(t);
        }
      }
    }
  }

  const installedPaths = revRecord.modules.map((m) => m.path);
  const triggeredPaths = [];
  for (const m of revRecord.modules) {
    let active = false;
    if (m.path === "prompt") {
      active = Boolean(res.prompt);
    } else if (m.path.startsWith("skill/")) {
      active = invokedSkills.has(m.path.slice("skill/".length));
    } else if (m.path.startsWith("memory/")) {
      active = invokedMemoryIds.has(m.path.slice("memory/".length));
    } else if (m.path.startsWith("tool/lookup/")) {
      active = invokedTools.has(m.path.slice("tool/lookup/".length));
    } else if (m.path.startsWith("tool/diagnostic/")) {
      active = invokedTools.has(m.path.slice("tool/diagnostic/".length));
    } else if (m.path.startsWith("tool/guidance/")) {
      const t = m.path.slice("tool/guidance/".length);
      active = exposedGuidanceTools.has(t) || invokedTools.has(t);
    } else if (m.path === "workflow/config") {
      active = Boolean(w);
    } else if (m.path.startsWith("workflow/phase/")) {
      active = visitedPhases.has(m.path.slice("workflow/phase/".length));
    } else if (m.path.startsWith("hooks/guard/")) {
      const t = m.path.slice("hooks/guard/".length);
      active = invokedTools.has(t) || guardBlockedTools.has(t);
    } else if (m.path.startsWith("hooks/trigger/")) {
      active = triggerMap.has(m.path.slice("hooks/trigger/".length));
    } else if (m.path === "hooks/stopGate") {
      active = Boolean(
        res.hooks?.stopGates && (stopGateEvaluated || stopGateBlocks > 0),
      );
    } else if (m.path.startsWith("subagents/")) {
      active = invokedSubagentRoles.has(m.path.slice("subagents/".length));
    } else if (m.path === "policy/pruning") {
      active = prunedCount > 0;
    } else if (m.path === "policy/retrieval") {
      active = Boolean(
        res.policy?.retrieval &&
          (recallRefs.length > 0 || invokedTools.has("res_search")),
      );
    }
    if (active) triggeredPaths.push(m.path);
  }

  return {
    installed_paths: installedPaths,
    triggered_paths: triggeredPaths,
    invoked_skills: [...invokedSkills].sort(),
    invoked_memory_ids: [...invokedMemoryIds].sort(),
    invoked_tools: [...invokedTools].sort(),
    hooks: {
      guard_blocked_tools: [...guardBlockedTools].sort(),
      fired_triggers: [...triggerMap.keys()].sort(),
      stop_gate_blocks: stopGateBlocks,
    },
    subagents: {
      invoked_roles: [...invokedSubagentRoles].sort(),
    },
    policy: {
      pruned_tool_results: prunedCount,
      recall_injections: recallRefs.length,
    },
    workflow: w
      ? {
          initial_phase: startPhase,
          final_phase: currentPhase,
          visited_phases: [...visitedPhases],
          continuations,
          exhausted,
          guard_blocks: workflowGuardBlocks,
        }
      : null,
  };
}

function project(policy, run, revRecord = null) {
  const observedErrors = new Set();
  const recordError = (source, message) => {
    if (run.outcome === "failure")
      observedErrors.add(source + ": " + String(message ?? "").trim().replace(/\s+/g, " "));
  };
  const rows = trajectory({ home: policy.home }, run.id, {
    closed: true,
  }).slice(1);

  // Identify root session (contains resource-pin or earliest session/open)
  let rootSessionId = rows[0]?.session_id ?? null;
  for (const row of rows) {
    if (
      row.event.type === "user/message" &&
      row.event.data?.source?.plugin === "resource-pin"
    ) {
      rootSessionId = row.session_id;
      break;
    }
  }
  const rootRows = rows.filter((r) => r.session_id === rootSessionId);

  const calls = new Map();
  const seenResults = new Set();
  const attempts = [];
  const messages = [];
  const recall = [];
  const triggerMap = new Map();
  let stopGateBlocks = 0;
  let prunedCount = 0;

  for (const row of rows) {
    const { type, data, surfaceOp } = row.event;
    const keyPrefix = `${row.session_id}:`;
    if (type === "compaction/prune") {
      prunedCount += Array.isArray(data?.shadowedSeqs)
        ? data.shadowedSeqs.length
        : 1;
      continue;
    }
    if (type === "user/message" && data.source?.kind === "user") {
      messages.push({
        role: "user",
        text: clip(textOf(data)),
        ref: ref(run.id, row),
      });
    } else if (type === "user/message") {
      const plug = data.source?.plugin;
      const rawText = textOf(data);
      if (plug === "resource-recall") {
        recall.push({
          text: clip(rawText),
          rawText,
          ref: ref(run.id, row),
        });
      } else if (typeof plug === "string" && plug.startsWith("hook-trigger:")) {
        const trigId = plug.slice("hook-trigger:".length);
        triggerMap.set(trigId, (triggerMap.get(trigId) ?? 0) + 1);
      } else if (plug === "hook-stop-gate") {
        stopGateBlocks++;
      }
    } else if (type === "assistant/message" && rootSessionId === row.session_id) {
      const text = clip(textOf(data?.message ?? data));
      if (text) messages.push({ role: "assistant", text, ref: ref(run.id, row) });
    } else if (type === "turn/end" && data.reason?.kind === "error") {
      recordError("turn/" + (data.reason.error?.code ?? "error"), data.reason.error?.message);
    } else if (type === "tool/call") {
      calls.set(keyPrefix + data.callId, {
        tool: data.name,
        args: data.arguments,
        parsedArgs: parseJsonObject(data.arguments),
        callRef: ref(run.id, row),
      });
    } else if (type === "tool/result") {
      if (surfaceOp && surfaceOp !== "append") continue;
      const r = data.message?.content?.[0];
      if (!r) continue;
      const callKey = keyPrefix + r.toolCallId;
      if (seenResults.has(callKey)) continue;
      seenResults.add(callKey);
      const call = calls.get(callKey) ?? {
        tool: "unknown",
        args: "",
        parsedArgs: null,
      };
      const output = textOf(r);
      if (r.isError) recordError("tool/" + call.tool, output);
      attempts.push({
        tool: call.tool,
        identity: callTarget(call.tool, call.args),
        args: clip(
          typeof call.args === "string" ? call.args : JSON.stringify(call.args),
          160,
        ),
        parsedArgs: call.parsedArgs,
        error: Boolean(r.isError),
        output: clip(output),
        call_ref: call.callRef,
        result_ref: ref(run.id, row),
      });
    }
  }

  const stages = [],
    byTarget = new Map(),
    recoveries = [];
  for (let i = 0; i < attempts.length; i++) {
    const a = attempts[i];
    stages[stages.length - 1] === a.tool || stages.push(a.tool);
    if (!byTarget.has(a.identity)) byTarget.set(a.identity, []);
    byTarget.get(a.identity).push(a);
    if (!a.error) continue;
    const next = attempts
      .slice(i + 1)
      .find((b) => !b.error && b.tool === a.tool);
    if (next)
      recoveries.push({
        tool: a.tool,
        failed_ref: a.result_ref,
        recovered_ref: next.result_ref,
        failure: failure(a.output),
      });
  }
  const retries = [...byTarget.entries()]
    .filter(([, xs]) => xs.length > 1)
    .map(([target, xs]) => ({
      target,
      count: xs.length,
      errors: xs.filter((x) => x.error).length,
      refs: xs.map((x) => x.result_ref),
    }));

  const moduleTrace = computeModuleTrace(
    rows,
    rootRows,
    attempts,
    recall,
    triggerMap,
    stopGateBlocks,
    prunedCount,
    revRecord,
  );

  if (run.exit_code) recordError("process/exit", run.exit_code);
  if (run.signal) recordError("process/signal", run.signal);
  return {
    observedErrors,
    run_id: run.id,
    task_id: run.task_id,
    round: run.round,
    revision: run.revision,
    parent_revision: run.parent_revision,
    outcome: run.outcome,
    exit_code: run.exit_code,
    event_count: rows.length,
    stages,
    stage_sequence: stages.join(" -> ") || "no_tools",
    tool_calls: attempts.length,
    tool_errors: attempts.filter((a) => a.error).length,
    retries,
    recoveries,
    recall: recall.map(({ text, ref: r }) => ({ text, ref: r })),
    messages: [...messages.slice(0, 2), ...messages.slice(-2)].filter(
      (m, i, a) => a.findIndex((x) => x.ref === m.ref) === i,
    ),
    attempts,
    ...(moduleTrace ? { module_trace: moduleTrace } : {}),
  };
}

function count(items, key, examples) {
  const map = new Map();
  for (const item of items) {
    const k = key(item);
    if (!map.has(k)) map.set(k, { key: k, count: 0, refs: [] });
    const entry = map.get(k);
    entry.count++;
    for (const r of examples(item))
      if (r && entry.refs.length < 3 && !entry.refs.includes(r))
        entry.refs.push(r);
  }
  return [...map.values()].sort(
    (a, b) => b.count - a.count || String(a.key).localeCompare(String(b.key)),
  );
}

function summarizeGroup(dimension, value, runs) {
  const grade = Object.fromEntries(outcomes.map((o) => [o, 0]));
  for (const r of runs) grade[r.outcome]++;
  const tools = new Map();
  for (const r of runs)
    for (const a of r.attempts) {
      if (!tools.has(a.tool))
        tools.set(a.tool, {
          tool: a.tool,
          calls: 0,
          errors: 0,
          runs: new Set(),
          refs: [],
        });
      const t = tools.get(a.tool);
      t.calls++;
      if (a.error) t.errors++;
      t.runs.add(r.run_id);
      if (t.refs.length < 3) t.refs.push(a.result_ref);
    }
  const failures = count(
    runs.flatMap((r) => r.attempts.filter((a) => a.error)),
    (a) => `${a.tool}: ${failure(a.output)}`,
    (a) => [a.result_ref],
  );
  const retries = count(
    runs.flatMap((r) => r.retries),
    (x) => x.target,
    (x) => x.refs,
  );
  const recoveries = count(
    runs.flatMap((r) => r.recoveries),
    (x) => `${x.tool} after ${x.failure}`,
    (x) => [x.failed_ref, x.recovered_ref],
  );
  const sequences = count(
    runs,
    (r) => `${r.outcome}: ${r.stage_sequence}`,
    (r) => ["trace/" + r.run_id],
  );
  return {
    dimension,
    value,
    run_ids: runs.map((r) => r.run_id),
    coverage: {
      runs: runs.length,
      tasks: [...new Set(runs.map((r) => r.task_id).filter(Boolean))],
      rounds: [...new Set(runs.map((r) => r.round))].sort((a, b) => a - b),
      revisions: [...new Set(runs.map((r) => r.revision))],
    },
    outcomes: grade,
    summary:
      `${runs.length} 次轨迹归入 ${dimension}=${value}，评分 ${grade.success} 成功 / ${grade.failure} 失败 / ${grade.ungraded} 未评分。` +
      (failures[0]
        ? ` 最常见错误为 ${failures[0].key}（${failures[0].count} 次）。`
        : " 未观察到工具报错。"),
    observations: {
      stage_sequences: sequences.slice(0, 8),
      tool_usage: [...tools.values()]
        .map((t) => ({ ...t, runs: t.runs.size }))
        .sort((a, b) => b.calls - a.calls || a.tool.localeCompare(b.tool)),
      failure_modes: failures.slice(0, 8),
      retries: retries.slice(0, 8),
      recoveries: recoveries.slice(0, 8),
    },
  };
}

function selectedGroups(request) {
  const out = new Map();
  for (const name of Object.keys(dimensions)) {
    const raw = request[name];
    if (raw === undefined) continue;
    const values = (Array.isArray(raw) ? raw : [raw]).map((v) => {
      if (name === "round_id") {
        const n = Number(v);
        if (!/^\d+$/.test(String(v)) || !Number.isSafeInteger(n))
          throw Error("Invalid round_id");
        return n;
      }
      if (
        name === "harness_version" &&
        (typeof v !== "string" || !revisionPattern.test(v))
      )
        throw Error("Invalid harness_version");
      if (
        name === "harness_module" &&
        (typeof v !== "string" ||
          !v.trim() ||
          !/^[A-Za-z0-9._/-]+(?:@[0-9a-f]{16,64})?$/.test(v.trim()))
      )
        throw Error("Invalid harness_module");
      if (typeof v !== "string" || !v.trim()) throw Error("Invalid " + name);
      return name === "harness_module" ? v.trim() : v;
    });
    out.set(name, new Set(values));
  }
  return out;
}

function matchesModuleSelector(selector, mod) {
  if (selector === "*") return true;
  if (selector.includes("@")) {
    const [selPath, selDigest] = selector.split("@");
    return (
      mod.path === selPath &&
      (mod.digest === selDigest || mod.digest.startsWith(selDigest))
    );
  }
  return (
    mod.path === selector ||
    mod.component === selector ||
    mod.path.startsWith(selector + "/")
  );
}

const OUTCOME_PRIORITY = { success: 3, failure: 2, ungraded: 1 };
function pickRepresentativeRun(runs) {
  return [...runs].sort(
    (a, b) =>
      (OUTCOME_PRIORITY[b.outcome] ?? 0) - (OUTCOME_PRIORITY[a.outcome] ?? 0) ||
      a.run_id.localeCompare(b.run_id),
  )[0];
}

// Keep the comparison independent of retry count, event order and output clipping.
function changedErrors(before, after) {
  if (!before || !after) return null;
  const onlyIn = (left, right) => [...left].filter(error => !right.has(error)).sort();
  const removed = onlyIn(before.observedErrors, after.observedErrors);
  const added = onlyIn(after.observedErrors, before.observedErrors);
  if (!removed.length && !added.length) return null;
  // Bound the paired excerpt even when either trace spans several model requests.
  const sample = errors => errors.slice(0, 4).map(text =>
    text.length > 320 ? text.slice(0, 155) + " … " + text.slice(-155) : text);
  return {
    baseline_only: sample(removed), baseline_only_count: removed.length,
    installed_only: sample(added), installed_only_count: added.length,
  };
}

function summarizeModuleGroup(
  moduleId,
  descriptor,
  installedRuns,
  closedRunsByRevision,
  getProjected,
  getRev,
) {
  const base = summarizeGroup("harness_module", moduleId, installedRuns);
  const mod = descriptor ?? {
    id: moduleId,
    path: moduleId.split("@")[0],
    component: moduleId.split("/")[0].split("@")[0],
    digest: moduleId.split("@")[1] ?? null,
    excerpt: "",
  };

  const triggeredOutcomes = Object.fromEntries(outcomes.map((o) => [o, 0]));
  const untriggeredOutcomes = Object.fromEntries(outcomes.map((o) => [o, 0]));
  let triggeredRuns = 0;

  const revisionsContext = [];
  const baselineRunIds = new Set();
  const pairedSummary = {
    baseline_revisions: [],
    shared_tasks: 0,
    gains: 0,
    regressions: 0,
    unchanged_success: 0,
    unchanged_failure: 0,
  };
  const flippedTasks = [];
  const changedErrorPairs = [];

  const installedRevisions = [
    ...new Set(installedRuns.map((r) => r.revision)),
  ].sort();

  for (const rev of installedRevisions) {
    const revRec = getRev(rev);
    let cursor = revRec?.parent ?? null;
    const visited = new Set([rev]);
    let baselineRevision = null;
    while (cursor && !visited.has(cursor)) {
      visited.add(cursor);
      const pRec = getRev(cursor);
      if (!pRec) break;
      if (!pRec.moduleById.has(mod.id)) {
        baselineRevision = cursor;
        break;
      }
      cursor = pRec.parent ?? null;
    }

    const baseRec = baselineRevision ? getRev(baselineRevision) : null;
    const changes = revRec
      ? diffModules(baseRec?.resources ?? null, revRec.resources)
      : [];
    const changedPaths = changes.map((c) => c.path);
    const coChanged = changedPaths.filter((p) => p !== mod.path);

    revisionsContext.push({
      revision: rev,
      parent_revision: revRec?.parent ?? null,
      baseline_revision: baselineRevision,
      changed_modules: changedPaths,
      co_changed_modules: coChanged,
      confounded: coChanged.length > 0,
    });

    if (!baselineRevision) continue;
    if (!pairedSummary.baseline_revisions.includes(baselineRevision)) {
      pairedSummary.baseline_revisions.push(baselineRevision);
    }

    const baseRawRuns = closedRunsByRevision.get(baselineRevision) ?? [];
    const baseReports = baseRawRuns.map((raw) => getProjected(raw));
    const instReportsForRev = installedRuns.filter((r) => r.revision === rev);

    const baseByTask = new Map();
    for (const br of baseReports) {
      if (!br.task_id) continue;
      if (!baseByTask.has(br.task_id)) baseByTask.set(br.task_id, []);
      baseByTask.get(br.task_id).push(br);
    }
    const instByTask = new Map();
    for (const ir of instReportsForRev) {
      if (!ir.task_id) continue;
      if (!instByTask.has(ir.task_id)) instByTask.set(ir.task_id, []);
      instByTask.get(ir.task_id).push(ir);
    }

    const sharedTasks = [...instByTask.keys()]
      .filter((t) => baseByTask.has(t))
      .sort();
    for (const taskId of sharedTasks) {
      const baseRep = pickRepresentativeRun(baseByTask.get(taskId));
      const instRep = pickRepresentativeRun(instByTask.get(taskId));
      baselineRunIds.add(baseRep.run_id);
      const failedBefore = pickRepresentativeRun(baseByTask.get(taskId).filter(r => r.outcome === "failure"));
      const failedAfter = pickRepresentativeRun(instByTask.get(taskId).filter(r => r.outcome === "failure"));
      const errors = changedErrors(failedBefore, failedAfter);
      if (errors) {
        baselineRunIds.add(failedBefore.run_id);
        const carryingRun = mod.operation === "removed" ? failedBefore : failedAfter;
        changedErrorPairs.push({
          task_id: taskId, revision: rev, baseline_revision: baselineRevision,
          baseline_run: "trace/" + failedBefore.run_id,
          installed_run: "trace/" + failedAfter.run_id,
          module_triggered: Boolean(carryingRun.module_trace?.triggered_paths.includes(mod.path)),
          ...errors,
        });
      }
      pairedSummary.shared_tasks++;

      let transition = null;
      if (baseRep.outcome === "failure" && instRep.outcome === "success") {
        transition = "gain";
        pairedSummary.gains++;
      } else if (
        baseRep.outcome === "success" &&
        instRep.outcome === "failure"
      ) {
        transition = "regression";
        pairedSummary.regressions++;
      } else if (
        baseRep.outcome === "success" &&
        instRep.outcome === "success"
      ) {
        pairedSummary.unchanged_success++;
      } else if (
        baseRep.outcome === "failure" &&
        instRep.outcome === "failure"
      ) {
        pairedSummary.unchanged_failure++;
      }
      if (!transition) continue;

      const triggeredModules = [];
      const untriggeredModules = [];
      for (const change of changes) {
        const active =
          change.op === "removed"
            ? Boolean(
                baseRep.module_trace?.triggered_paths.includes(change.path),
              )
            : Boolean(
                instRep.module_trace?.triggered_paths.includes(change.path),
              );
        if (active) triggeredModules.push(change.path);
        else untriggeredModules.push(change.path);
      }
      const wf = instRep.module_trace?.workflow;
      const hk = instRep.module_trace?.hooks;
      const anomaly = wf?.exhausted
        ? "workflow_exhausted"
        : (hk?.stop_gate_blocks ?? 0) > 0
          ? "stop_gate_blocked"
          : (hk?.guard_blocked_tools?.length ?? 0) > 0
            ? "hook_guard_blocked"
            : (wf?.guard_blocks ?? 0) > 0
              ? "workflow_guard_blocked"
              : null;

      flippedTasks.push({
        task_id: taskId,
        transition,
        revision: rev,
        baseline_revision: baselineRevision,
        baseline_run: "trace/" + baseRep.run_id,
        installed_run: "trace/" + instRep.run_id,
        module_triggered: Boolean(
          (mod.operation === "removed" ? baseRep : instRep).module_trace?.triggered_paths.includes(mod.path),
        ),
        changed_modules: changedPaths,
        triggered_modules: triggeredModules,
        untriggered_modules: untriggeredModules,
        workflow_anomaly: anomaly,
      });
    }
  }

  const removed = mod.operation === "removed";
  // On deletion, only the matched parent runs could have activated this module.
  const activationRuns = removed
    ? (closedRunsByRevision.get(revisionsContext[0].baseline_revision) ?? [])
        .filter(r => baselineRunIds.has(r.id)).map(getProjected)
    : installedRuns;
  for (const run of activationRuns) {
    if (run.module_trace?.triggered_paths.includes(mod.path)) {
      triggeredRuns++;
      triggeredOutcomes[run.outcome]++;
    } else {
      untriggeredOutcomes[run.outcome]++;
    }
  }
  return {
    ...base,
    summary: removed ? `删除 ${mod.path} 后有 ${installedRuns.length} 次运行，同题对照 ${pairedSummary.shared_tasks} 题（+${pairedSummary.gains} 修复 / -${pairedSummary.regressions} 退化）。` : `模块 ${mod.id} 安装于 ${installedRuns.length} 次运行（其中 ${triggeredRuns} 次实际触发），评分 ${base.outcomes.success} 成功 / ${base.outcomes.failure} 失败 / ${base.outcomes.ungraded} 未评分；同题父版本对照 ${pairedSummary.shared_tasks} 题（+${pairedSummary.gains} 修复 / -${pairedSummary.regressions} 退化）。`,
    module: {
      id: mod.id,
      path: mod.path,
      ...(removed ? { operation: "removed", before: mod.before } : {}),
      component: mod.component,
      digest: mod.digest,
      excerpt: mod.excerpt,
      revisions: installedRevisions,
    },
    baseline_run_ids: [...baselineRunIds],
    activation: {
      installed_runs: activationRuns.length,
      ...(removed ? { after_removal_runs: installedRuns.length } : {}),
      triggered_runs: triggeredRuns,
      triggered_outcomes: triggeredOutcomes,
      untriggered_outcomes: untriggeredOutcomes,
    },
    revisions_context: revisionsContext,
    paired_summary: pairedSummary,
    flipped_tasks: flippedTasks,
    changed_error_pairs: changedErrorPairs,
  };
}

export function summarizeHistory(policy, { removedIn = [], ...request } = {}) {
  const wanted = selectedGroups(request);
  const dims = wanted.size ? [...wanted.keys()] : Object.keys(dimensions);
  const simpleDims = dims.filter((d) => d !== "harness_module");
  const includeModules = dims.includes("harness_module");
  const moduleSelectors = wanted.get("harness_module")
    ? [...wanted.get("harness_module")]
    : null;

  const buckets = new Map(
    simpleDims.map((d) => [
      d,
      new Map([...(wanted.get(d) ?? [])].map((v) => [v, []])),
    ]),
  );

  const revCache = new Map();
  const getRev = (rev) => {
    if (!rev || !revisionPattern.test(rev) || !policy?.home) return null;
    if (revCache.has(rev)) return revCache.get(rev);
    try {
      const rec = loadRevisionSync(policy.home, rev);
      const modules = extractModules(rec.resources);
      const enriched = {
        ...rec,
        modules,
        moduleById: new Map(modules.map((m) => [m.id, m])),
      };
      revCache.set(rev, enriched);
      return enriched;
    } catch (err) {
      if (err.code === "ENOENT") {
        revCache.set(rev, null);
        return null;
      }
      throw err;
    }
  };

  const closedRuns = listRuns(policy, { closed: true });
  const closedRunsByRevision = new Map();
  for (const run of closedRuns) {
    if (!closedRunsByRevision.has(run.revision))
      closedRunsByRevision.set(run.revision, []);
    closedRunsByRevision.get(run.revision).push(run);
  }

  const projectedById = new Map();
  const getProjected = (run) => {
    if (!projectedById.has(run.id))
      projectedById.set(run.id, project(policy, run, getRev(run.revision)));
    return projectedById.get(run.id);
  };

  const removalDescriptors = new Map();
  for (const revision of new Set(removedIn)) {
    const current = getRev(revision);
    const parent = current?.parent && getRev(current.parent);
    if (!parent) throw Error("Missing parent for module removal comparison");
    const remaining = new Set(current.modules.map(m => m.path));
    const removed = parent.modules.filter(m => !remaining.has(m.path)).map(m => ({
      ...m, id: m.id + ":removed:" + revision, operation: "removed", before: m.id,
    }));
    removalDescriptors.set(revision, removed);
  }
  const moduleBuckets = new Map();
  const moduleDescriptors = new Map();
  const matchedSelectors = new Set();

  for (const run of closedRuns) {
    const matchedSimple = simpleDims.filter(
      (d) => !wanted.has(d) || wanted.get(d).has(run[dimensions[d]]),
    );
    let matchedMods = [];
    if (includeModules) {
      const revRec = getRev(run.revision);
      if (revRec) {
        if (!moduleSelectors) {
          matchedMods = revRec.modules;
        } else {
          for (const mod of revRec.modules) {
            let hit = false;
            for (const sel of moduleSelectors) {
              if (matchesModuleSelector(sel, mod)) {
                matchedSelectors.add(sel);
                hit = true;
              }
            }
            if (hit) matchedMods.push(mod);
          }
        }
      }
    }
    for (const mod of removalDescriptors.get(run.revision) ?? []) matchedMods.push(mod);
    if (!matchedSimple.length && !matchedMods.length) continue;
    const r = getProjected(run);
    for (const d of matchedSimple) {
      const value = run[dimensions[d]],
        groups = buckets.get(d);
      if (!groups.has(value)) groups.set(value, []);
      groups.get(value).push(r);
    }
    for (const mod of matchedMods) {
      if (!moduleBuckets.has(mod.id)) {
        moduleBuckets.set(mod.id, []);
        moduleDescriptors.set(mod.id, mod);
      }
      moduleBuckets.get(mod.id).push(r);
    }
  }

  const groups = [];
  for (const [d, byValue] of buckets)
    for (const [v, rs] of byValue) groups.push(summarizeGroup(d, v, rs));

  if (includeModules) {
    for (const [modId, rs] of moduleBuckets) {
      groups.push(
        summarizeModuleGroup(
          modId,
          moduleDescriptors.get(modId),
          rs,
          closedRunsByRevision,
          getProjected,
          getRev,
        ),
      );
    }
    if (moduleSelectors) {
      for (const sel of moduleSelectors) {
        if (!matchedSelectors.has(sel)) {
          groups.push(
            summarizeModuleGroup(
              sel,
              null,
              [],
              closedRunsByRevision,
              getProjected,
              getRev,
            ),
          );
        }
      }
    }
  }

  const orderedReports = [];
  for (const run of closedRuns) {
    if (projectedById.has(run.id)) orderedReports.push(projectedById.get(run.id));
  }

  return {
    groups,
    runs: orderedReports.map(({ stages, observedErrors, attempts, ...rest }) => ({
      ...rest,
      attempts: attempts.map(({ identity, parsedArgs, ...a }) => a),
    })),
  };
}
