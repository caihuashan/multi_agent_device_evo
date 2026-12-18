import { fileURLToPath } from "node:url";
import { followStream } from "./follow_stream.mjs";
import { join } from "node:path";
import { execFileSync } from "node:child_process";
import { writeFileSync, existsSync, closeSync, createReadStream, openSync, readFileSync, readSync } from "node:fs";
// Build the current cutoff from the stream files supplied by this engine instance.
import { createInterface } from "node:readline";
import { pathToFileURL } from "node:url";

const inductionURL = process.argv[2] ? pathToFileURL(process.argv[2]) : new URL("./induction.mjs", import.meta.url);
const { induce } = await import(inductionURL);
const { compileWiki, proposalPages } = await import(new URL("./wiki.mjs", import.meta.url));
process.stdin.setEncoding("utf8");
let input = "";
for await (const chunk of process.stdin) input += chunk;
const request = JSON.parse(input);
const policy = { home: request.home, prefetch: request.prefetch === true };
const number = request.files.length;
if (policy.prefetch && (number < 1 || request.prepared)) throw Error("Invalid stream prefetch request");
const stop = join(request.home, ".task-prefetch-" + number + ".stop");
const eof = join(request.home, ".task-prefetch-" + number + ".eof");
const summaryConcurrency = Math.max(1, Number(process.env.DSH_SUMMARY_CONCURRENCY) || 4);
const configuredCrossDomainPaths = JSON.parse(process.env.DSH_CROSS_DOMAIN_INDEXES || "[]");
if (!Array.isArray(configuredCrossDomainPaths) || !configuredCrossDomainPaths.every(p => typeof p === "string" && p.length))
  throw Error("DSH_CROSS_DOMAIN_INDEXES must be a JSON array of source index paths");
const rawInternalMode = (process.env.DSH_INTERNAL_MEMORY_MODE ?? "").trim().toLowerCase();
if (rawInternalMode && !["none", "task_contrast", "in_domain_full", "cross_domain"].includes(rawInternalMode))
  throw Error("Invalid DSH_INTERNAL_MEMORY_MODE: " + rawInternalMode);
const internalMemoryMode = rawInternalMode || (configuredCrossDomainPaths.length ? "cross_domain" : "in_domain_full");

async function runBounded(items, concurrency, worker) {
  if (!items.length) return [];
  const results = new Array(items.length);
  let cursor = 0;
  let failed = false;
  const errors = new Map();
  const poolSize = Math.min(Math.max(1, concurrency), items.length);
  await Promise.all(
    Array.from({ length: poolSize }, async () => {
      while (!failed && cursor < items.length) {
        const idx = cursor++;
        try {
          results[idx] = await worker(items[idx], idx);
        } catch (err) {
          failed = true;
          errors.set(idx, err);
        }
      }
    }),
  );
  if (errors.size) throw errors.get(Math.min(...errors.keys()));
  return results;
}
const all = [];
const groups = { task_id: new Map(), harness_version: new Map() };
const current = new Map();
const groupKeys = new Map();
let domain;
const overview = [];
const latest = new Map();
const prepared = request.prepared ? JSON.parse(readFileSync(request.prepared, "utf8")) : null;

function excerpt(value, limit) {
  const text = protect("", String(value ?? "")).replace(/((?:access_token|password|api_key)["']?\s*[:=]\s*["']?)[^\s"',}]+/gi, "$1[redacted]");
  return text.length <= limit ? text : text.slice(0, limit / 2) + " […] " + text.slice(-limit / 2);
}

function stepView(run, step) {
  return { ref: `trace/${run.run_id}/steps/${step.step_index}`, tool: step.tool,
    action: excerpt(step.target_hint, 180), observation: excerpt(step.output_excerpt, 260),
    error: step.is_error, blocked: step.workflow_blocked };
}

function protect(key, value) {
  if (/^(authorization|api[_-]?key|access[_-]?token|password)$/i.test(key)) return "[redacted]";
  if (typeof value === "string") return value.replace(/(Bearer\s+)[^\s,"']+/gi, "$1[redacted]");
  return value;
}

// Index byte positions so that a large multi-round benchmark never needs every
// archived call context in the Node heap at once. The writer uses UTF-8 JSONL + LF.
for (const [idx, path] of request.files.entries()) {
  const following = policy.prefetch && idx + 1 === number;
  const rows = following ? followStream(path, stop, eof) : createInterface({ input: createReadStream(path, "utf8"), crlfDelay: Infinity });
  const prefetchPool = new Set();
  let line = 0, offset = 0;
  for await (const text of rows) {
    line++;
    const row = JSON.parse(text);
    if (row.phase !== "stream" || row.task.split !== "train" || row.round_idx !== idx + 1)
      throw Error("Expected a chronological training stream archive");
    if (!row.task.domain || (domain && domain !== row.task.domain)) throw Error("Expected one stream domain");
    domain = row.task.domain;
    if (row.task.group_key) groupKeys.set(row.task.task_id, row.task.group_key);
    const result = row.eval_result;
    const run = {
      run_id: result.run_id || `round-${row.round_idx}-task-${row.task.task_id}-${result.trial_index ?? 0}`,
      task_id: row.task.task_id, round_id: row.round_idx, harness_version: row.bundle_digest,
      outcome: result.passed ? "success" : "failure", path, offset, length: Buffer.byteLength(text),
    };
    run.has_steps = Boolean(row.parsed.steps?.length);
    if (!policy.prefetch && !prepared && row.round_idx === request.files.length) {
      const steps = row.parsed.steps ?? [];
      const keyStep = steps.find(s => s.is_error || s.workflow_blocked) ?? steps.at(-1);
      overview.push({ task_id: run.task_id, run_id: run.run_id, group: row.task.group_key,
        outcome: run.outcome, previous_outcome: internalMemoryMode === "none" ? null : (latest.get(run.task_id) ?? null), score: result.score,
        goal: excerpt(row.task.prompt, 320), verifier: excerpt(row.parsed.verifier_summary, 240),
        failed_checks: (row.official_checks ?? []).filter(c => c.status === "Failed").slice(0, 3),
        key_step: keyStep ? stepView(run, keyStep) : null,
        ...(request.native?.complex_bundle && process.env.DSH_EVOLUTION_WIKI !== "off" &&
          ["in_domain_full", "cross_domain"].includes(internalMemoryMode) ? {
            final_answer: excerpt(row.parsed.final_assistant_text, 140),
            prior_step: steps.length > 1 && keyStep === steps.at(-1) ? stepView(run, steps.at(-2)) : null,
          } : {}) });
    }
    latest.set(run.task_id, run.outcome);
    offset += run.length + 1;
    all.push(run);
    for (const [dimension, byValue] of Object.entries(groups)) {
      const value = run[dimension];
      if (!byValue.has(value)) byValue.set(value, []);
      byValue.get(value).push(run);
    }
    if (row.round_idx === request.files.length) current.set(run.task_id, run);
    if (following) {
      if (typeof result.passed !== "boolean" || !Number.isFinite(result.score)) throw Error("Expected graded training row");
      if (internalMemoryMode === "none") {
        if (existsSync(stop)) break;
        continue;
      }
      const members = groups.task_id.get(run.task_id);
      // Multiple trials in one round need the complete formal group.
      if (members.filter(m => m.round_id === number).length !== 1) continue;
      if (existsSync(stop)) break;
      while (prefetchPool.size >= summaryConcurrency) {
        await Promise.race(prefetchPool);
      }
      if (existsSync(stop)) break;
      const memberSnapshot = [...members];
      const taskId = run.task_id;
      const job = induce({ dimension: "task_id", value: taskId }, sources(memberSnapshot), policy, AbortSignal.timeout(180000))
        .then(
          (lesson) => console.error("Prefetched task summary", number, taskId, lesson.id),
          (err) => console.error("Prefetch task summary deferred", number, taskId, err.message),
        )
        .finally(() => prefetchPool.delete(job));
      prefetchPool.add(job);
    }
  }
  if (following && prefetchPool.size) await Promise.all(prefetchPool);
}

function readRow(run) {
  const fd = openSync(run.path, "r");
  const buf = Buffer.allocUnsafe(run.length);
  try {
    let pos = 0;
    while (pos < buf.length) {
      const n = readSync(fd, buf, pos, buf.length - pos, run.offset + pos);
      if (!n) throw Error("Incomplete archived stream row");
      pos += n;
    }
  } finally {
    closeSync(fd);
  }
  return JSON.parse(buf.toString("utf8"));
}

function comparison(run, match) {
  const row = readRow(run);
  const steps = row.parsed.steps ?? [];
  // Retain chronological context around errors and the final decision in long traces.
  const errors = steps.flatMap((s, i) => s.is_error || s.workflow_blocked ? [i] : []);
  const around = errors.slice(-2).flatMap(i => [i - 1, i, i + 1]);
  const indices = steps.length <= 12 ? steps.map((_, i) => i) :
    [...new Set([0, 1, errors[0], ...around, Math.floor(steps.length / 2),
      steps.findLastIndex(s => s.tool === "run_python" && !s.is_error),
      steps.findLastIndex(s => s.tool === "preview_file"),
      steps.length - 3, steps.length - 2, steps.length - 1])]
    .filter(i => i >= 0 && i < steps.length).sort((a,b) => a-b);
  return { run_id: run.run_id, task_id: run.task_id, harness_version: run.harness_version,
    round_id: run.round_id, group_key: row.task.group_key, match, outcome: run.outcome, goal: excerpt(row.task.prompt, 500),
    grade: excerpt(row.parsed.verifier_summary, 400), final_answer: excerpt(row.parsed.final_assistant_text, 320),
    official_checks: row.official_checks ?? [], total_steps: steps.length, steps: indices.map(i => stepView(run, steps[i])) };
}

function hydrate(run) {
  const row = readRow(run);
  const result = row.eval_result;
  const ref = "trace/" + run.run_id;
  // Native wire events may contain provider metadata. Induction needs the calls and their observations.
  const raw = JSON.stringify(row.backend === "dsh" ? row.parsed.steps : row.raw_trajectory ?? null, protect);
  const attempts = [];
  for (let pos = 0; pos < raw.length; pos += 6000)
    attempts.push({ evidence: ref + "/raw/" + pos, offset: pos, text: raw.slice(pos, pos + 6000) });
  return {
    run_id: run.run_id, task_id: run.task_id, round_id: run.round_id,
    harness_version: run.harness_version, outcome: run.outcome,
    grader: row.task.domain, exit_code: result.verify_exit_code,
    capture_error: row.raw_trajectory == null ? "No archived raw trajectory" : null,
    round: run.round_id, revision: run.harness_version,
    messages: [{ role: "user", text: row.task.prompt, ref },
      { role: "assistant", text: row.parsed.final_assistant_text, ref },
      { role: "grader", text: row.parsed.verifier_summary, ref }],
    goals: [{ text: row.task.prompt, evidence: ref }], attempts,
    answers: [{ text: row.parsed.final_assistant_text, evidence: ref }],
    endings: [{ grade: result.passed, score: result.score, error: result.error,
                verifier: row.parsed.verifier_summary, evidence: ref }],
  };
}

function sources(members, memories = []) {
  return { *[Symbol.iterator]() {
    yield* memories;
    for (const member of members) yield hydrate(member);
  } };
}

async function episode(dimension, value, members) {
  const lesson = await induce({ dimension, value }, sources(members), policy);
  const outcomes = { success: 0, failure: 0, ungraded: 0 };
  for (const run of members) outcomes[run.outcome]++;
  return { dimension: dimension === "harness_version" ? "harness_id" : dimension, value,
    run_ids: members.map(r => r.run_id), outcomes, llm_summary: lesson };
}

if (policy.prefetch) {
  // No Wiki, planning or assessment writes during a training sweep.
} else if (!prepared) {
  if (number >= 1) {
    execFileSync("python3", ["-I", fileURLToPath(new URL("../dsh_memory/stream_prefetch.py", import.meta.url)),
      "drain", request.home, String(number)]);
    writeFileSync(stop, "", { flag: "a" });
  }
  const enableCrossTaskMemory = internalMemoryMode === "in_domain_full" || internalMemoryMode === "cross_domain";
  // Phase 1: resolve per-task summaries when longitudinal task memory is enabled.
  const taskEntries = internalMemoryMode === "none" ? [] : await runBounded(
    [...groups.task_id.entries()],
    summaryConcurrency,
    ([value, members]) => episode("task_id", value, members),
  );
  const latestRuns = all.filter(run => run.round_id === number);
  const roundEntries = enableCrossTaskMemory && request.native ? [await episode("round_id", number, latestRuns)] : [];
  const harnessEntries = enableCrossTaskMemory ? await runBounded(
    [...groups.harness_version.entries()],
    summaryConcurrency,
    ([value, members]) => episode("harness_version", value, members),
  ) : [];
  const delta = request.stream_delta;
  const moduleChanges = delta?.changes ?? [];
  const bank = [...taskEntries, ...roundEntries, ...harnessEntries];
  // DSH induction and web retrieval have their own group keys. Translate at the C3 boundary.
  const dimensionName = key => request.c3 ?
    ({task_id: "task", round_id: "round", harness_id: "harness"})[key] ?? key : key;

  // Build the Wiki only when cross-task synthesis is enabled.
  let wiki;
  if (enableCrossTaskMemory && process.env.DSH_EVOLUTION_WIKI !== "off") {
    const previous = request.previous ? JSON.parse(readFileSync(request.previous, "utf8")).wiki : undefined;
    const concurrency = Math.max(2, summaryConcurrency);
    let roundContext;
    if (request.native) {
      // Cross-task conclusions accompany the task-grounded pages without being counted as extra task evidence.
      const activeRuns = new Set(latestRuns.map(r => r.run_id));
      roundContext = {
        round_id: number,
        module_changes: moduleChanges,
        summaries: [...roundEntries, ...harnessEntries]
          .filter(g => g.run_ids.some(id => activeRuns.has(id)))
          .map(g => ({ dimension: dimensionName(g.dimension), value: g.value,
            summary_id: g.llm_summary.id, summary: g.llm_summary.summary })),
      };
      if (delta) roundContext.summaries.push({
        dimension: "stream_delta", value: delta.value, summary_id: delta.summary.id,
        summary: delta.summary.summary, modules: delta.modules, evidence: delta.summary.evidence,
        counterevidence: delta.summary.counterevidence,
      });
    }
    wiki = await compileWiki(bank, previous, undefined,
      request.native?.complex_bundle ? { concurrency } : concurrency, roundContext);
    if (roundContext) wiki.round_context = roundContext;
  } else {
    wiki = { schema: "episode-wiki/v1", pages: {}, clues: {} };
  }
  wiki.domain = domain;
  wiki.usage = "training_stream";
  wiki.group_keys = Object.fromEntries(groupKeys);
  const memory_audit = {
    mode: internalMemoryMode,
    task_summaries: taskEntries.length,
    round_summaries: roundEntries.length,
    harness_summaries: harnessEntries.length,
    module_changes: moduleChanges.length,
    wiki_pages: Object.keys(wiki.pages ?? {}).length,
  };
  process.stdout.write(JSON.stringify({
    round_id: request.files.length,
    internal_memory_mode: internalMemoryMode,
    groups: bank.map(g => ({ ...g, dimension: dimensionName(g.dimension) })),
    wiki,
    overview,
    memory_audit,
  }));

} else {
  const {wiki} = prepared;
  const bank = request.c3 ? prepared.groups
    .filter(g => ["task", "round", "harness"].includes(g.dimension))
    .map(g => ({ ...g, dimension: ({task: "task_id", round: "round_id", harness: "harness_id"})[g.dimension] }))
    : prepared.groups;
  const paths = internalMemoryMode === "cross_domain" ? configuredCrossDomainPaths : [];
  const indexes = paths.map(path => JSON.parse(readFileSync(path, "utf8")));
  if (indexes.some(index => index.usage === "posthoc_val_test_only"))
    throw Error("A held-out evaluation index cannot supply training proposals");
  const { profile, rankStructural, bestHits } = await import(new URL("./structure.mjs", import.meta.url));
  let webEvidence;
  let webConfig = { mode: "none" };
  if ((process.env.DSH_WEB_SEARCH_MODE ?? "none").trim().toLowerCase() !== "none") {
    webEvidence = await import(new URL("./web_evidence.mjs", import.meta.url));
    webConfig = webEvidence.webSearchConfig({ cacheDir: join(request.home, "web-evidence") });
  }
  const needSignatures = indexes.length > 0 || ["structure", "dual"].includes(webConfig.mode);
  const packets = {};
  for (const [direction, selection] of Object.entries(request.directions)) {
    const tasks = selection.task_ids;
    const taskSet = new Set(tasks);
    const harnesses = new Set(all.filter((r) => taskSet.has(r.task_id)).map((r) => r.harness_version));
    const memory = bank.filter(g => {
      if (g.dimension === "task_id") return taskSet.has(g.value);
      if (g.dimension === "round_id") return g.value === number;
      return harnesses.has(g.value);
    });
    const failures = tasks.map((id) => {
      const run = current.get(id);
      if (run?.outcome !== "failure") throw Error("Unexpected failure assignment: " + id);
      return run;
    });
    const lessons = memory.map(({ dimension, value, llm_summary }) => ({ dimension, value, ...llm_summary }));
    const packet = { failure_run_ids: failures.map((r) => r.run_id), summary_ids: lessons.map((g) => g.id) };
    const successes = new Map();
    function keep(run, match) {
      if (run?.outcome === "success" && !successes.has(run.run_id)) successes.set(run.run_id, { run, match });
    }
    if (internalMemoryMode !== "none") {
      for (const fail of failures) {
        const past = (groups.task_id.get(fail.task_id) ?? []).filter(r => r.outcome === "success");
        const best = past.sort((a,b) => Number(b.has_steps) - Number(a.has_steps)
          || Number(b.harness_version === fail.harness_version) - Number(a.harness_version === fail.harness_version)
          || b.round_id - a.round_id)[0];
        keep(best, "same_task_history");
      }
    }
    for (const id of selection.protect_task_ids) keep(current.get(id), "planner_selected_current");
    if (!successes.size) {
      const families = new Set(tasks.map(t => groupKeys.get(t)).filter(Boolean));
      keep([...current.values()].find(r => r.outcome === "success" && r.has_steps && families.has(groupKeys.get(r.task_id))),
        "same_group_current");
    }
    packet.two_stage = true;
    packet.success_run_ids = [...successes.keys()];
    packet.comparison = [...failures.map(r => comparison(r, "current_failure")),
      ...[...successes.values()].map(({run, match}) => comparison(run, match))];
    const small = failures.reduce((sum, r) => sum + r.length, JSON.stringify(lessons).length) <= 24000;
    // Joint native proposals already have selected steps and indexed summaries.
    if (!request.joint && small) {
      packet.evidence = { lessons, failures: failures.map(hydrate) };
    } else if (!request.joint) {
      // The same bounded map/reduce reader covers all source bytes on long directions.
      const memories = lessons.map((lesson) => ({
        run_id: "summary-" + lesson.id, task_id: lesson.value, round_id: request.files.length,
        goals: [], attempts: [{ text: JSON.stringify(lesson), evidence: "trace/summary-" + lesson.id }],
        endings: [], answers: [],
      }));
      packet.review = await induce({dimension: "failure_review", value: direction}, sources(failures, memories), policy);
    }
    const wikiQuery = request.c3 ? [
      selection.rationale,
      ...packet.comparison.filter(c => c.match === "current_failure").map(c => c.goal),
      ...memory.filter(g => g.dimension === "task_id").map(g => g.llm_summary.summary),
    ].filter(Boolean).join(" ") : "";
    const topics = process.env.DSH_EVOLUTION_WIKI === "off" ? [] : proposalPages(wiki, tasks, wikiQuery);
    if (topics.length) packet.wiki_pages = topics;
    const failComps = packet.comparison.filter(c => c.match === "current_failure");
    const rawFallbackDecision = (!topics.length && !memory.length && failComps.length) ? {
      claim: failComps.map(c => `${c.grade || "Task failed"} (final: ${c.final_answer || "empty"})`).join(" | ").slice(0, 280),
      when_to_apply: failComps[0].goal.slice(0, 240),
      action: failComps.flatMap(c => c.steps.slice(-2).map(s => `${s.tool}: ${s.observation || s.action}`)).slice(0, 3).join("; ").slice(0, 240)
        || "Inspect local execution trace before final answer",
      stop_condition: "Verifier check passes without error",
    } : undefined;
    const signatures = [];
    if (needSignatures) {
      const hits = [];
      for (const group of memory.filter(g => g.dimension === "task_id")) {
        for (const finding of group.llm_summary.findings) {
          const decision = "claim" in finding
            ? { claim: finding.claim, when_to_apply: finding.when_to_apply,
                action: finding.action, stop_condition: finding.stop_condition }
            : { goal_constraints: finding.goal, trigger: finding.trigger, observed_approaches: finding.attempt_result,
                acceptance_conditions: finding.test, limits: finding.stop_or_skip };
          const signature = await profile(decision, { cacheDir: join(request.home, "structure-signatures") });
          signatures.push(signature);
          if (indexes.length) {
            const matches = rankStructural(signature, indexes, {
              domain, task_ids: tasks, group_keys: tasks.map(t => groupKeys.get(t)).filter(Boolean),
            });
            for (const match of matches) hits.push({ ...match, target_task_id: group.value, target_refs: finding.evidence });
          }
        }
      }
      if (!signatures.length && ["structure", "dual"].includes(webConfig.mode) && topics.length) {
        for (const page of topics) {
          signatures.push(await profile(page, { cacheDir: join(request.home, "structure-signatures") }));
        }
      }
      if (!signatures.length && ["structure", "dual"].includes(webConfig.mode) && rawFallbackDecision) {
        signatures.push(await profile(rawFallbackDecision, { cacheDir: join(request.home, "structure-signatures") }));
      }
      if (indexes.length) packet.cross_domain_pages = bestHits(hits);
    }
    let webAudit = { mode: webConfig.mode, provider: webConfig.provider ?? null };
    if (webConfig.mode !== "none") {
      const telemetry = typeof webEvidence.createWebTelemetry === "function" ? webEvidence.createWebTelemetry() : null;
      const [webContent, webStructural] = await Promise.all([
        webEvidence.recallContentWeb(
          { wikiPages: topics, taskGroups: memory, taskIds: tasks, domain, decision: rawFallbackDecision },
          { webConfig, ...(telemetry ? { telemetry } : {}) },
        ),
        webEvidence.recallStructuralWeb(signatures, { webConfig, ...(telemetry ? { telemetry } : {}) }),
      ]);
      if (webContent.length) packet.web_content_clues = webContent;
      if (webStructural.length) packet.web_structural_patterns = webStructural;
      webAudit = {
        mode: webConfig.mode,
        provider: webConfig.provider ?? null,
        ...(telemetry ?? {
          content_clues_accepted: webContent.length,
          structural_patterns_accepted: webStructural.length,
        }),
      };
    }
    packet._audit = {
      memory_audit: {
        mode: internalMemoryMode,
        lesson_count: lessons.length,
        wiki_page_count: topics.length,
        cross_domain_page_count: packet.cross_domain_pages?.length ?? 0,
        same_task_history_count: [...successes.values()].filter(x => x.match === "same_task_history").length,
      },
      web_audit: webAudit,
    };
    packets[direction] = packet;
  }
  process.stdout.write(JSON.stringify(packets));
}
