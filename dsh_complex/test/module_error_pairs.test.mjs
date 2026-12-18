import test from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { readBundle, publish, extractModules } from "../lib/bundle.mjs";
import { beginRun, recordSessions, endRun, gradeRun } from "../modules/trajectories.mjs";
import { induce, summarizeWithModel } from "../modules/induction.mjs";

test("module induction sends both failed traces and their changed errors across tasks and batches", async t => {
  const home = await mkdtemp(join(tmpdir(), "module-error-pairs-"));
  t.after(() => rm(home, { recursive: true, force: true }));
  const resources = await readBundle(fileURLToPath(new URL("../examples/ai4med_seed", import.meta.url)));
  const parent = await publish(home, resources);
  const edited = { ...resources, prompt: "Check the requested format." };
  const child = await publish(home, edited, parent.revision);
  const moduleId = extractModules(edited).find(m => m.path === "prompt").id;
  const policy = { home };
  function run(revision, task, errors, outcome = "failure", turnError) {
    const id = beginRun({ home, task }, revision, revision === parent ? 1 : 2);
    const handlers = new Map();
    let dispose;
    recordSessions({ on: (k, fn) => handlers.set(k, fn), effect: fn => { dispose = fn(); } }, home, id);
    const session = { id: "session", header: { id: "session" }, events: [] };
    handlers.get("session/created")(session);
    function emit(type, data) {
      const event = { type, data, seq: session.events.length, time: 1 };
      session.events.push(event);
      handlers.get("session/event")(session, event);
    }
    emit("user/message", { source: { kind: "user" }, content: [{ type: "text", text: "Check " + task }] });
    for (const [i, text] of errors.entries()) {
      const callId = "call-" + i;
      emit("tool/call", { callId, name: "lookup", arguments: "{}", turn: 1, step: i });
      emit("tool/result", { message: { content: [{ type: "tool-result", toolCallId: callId,
        isError: true, content: [{ type: "text", text }] }] } });
    }
    emit("turn/end", { reason: turnError ? { kind: "error", error: { code: "MODEL", message: turnError } } : { kind: "completed" } });
    dispose();
    endRun(home, id, 0, null);
    gradeRun(policy, id, outcome, "fixture");
    return "trace/" + id;
  }

  // Exceed both sampling limits. Only the suffix distinguishes these long tool errors.
  const prefix = "diagnostic ".repeat(80);
  const expected = new Map();
  for (let i = 0; i < 25; i++) {
    const task = "lookup-" + i;
    expected.set(task, [run(parent, task, [prefix + "timeout"]), run(child, task, [prefix + "permission denied"])]);
  }
  expected.set("turn", [run(parent, "turn", [], "failure", "timeout"), run(child, "turn", [], "failure", "quota")]);
  expected.set("cleared", [run(parent, "cleared", ["missing"]), run(child, "cleared", [])]);
  run(parent, "stable", ["missing key", "busy"]);
  run(child, "stable", ["busy", "missing  key", "busy"]);
  run(parent, "silent", []);
  run(child, "silent", []);
  run(parent, "fixed", ["timeout"]);
  run(child, "fixed", [], "success");
  const prior = {};
  for (const [key, value] of Object.entries({
    AI4MED_DSH_SUMMARY_BASE_URL: "http://model.invalid", AI4MED_DSH_SUMMARY_API: "chat/completions", AI4MED_DSH_SUMMARY_MODEL: "fixture",
  })) {
    prior[key] = process.env[key];
    process.env[key] = value;
  }
  t.after(() => {
    for (const [key, val] of Object.entries(prior))
      if (val === undefined) delete process.env[key]; else process.env[key] = val;
  });

  const pairs = new Map(), roles = new Map();
  let calls = 0;
  let rejectedInvalidReference = false;
  t.mock.method(globalThis, "fetch", async (_url, init) => {
    calls++;
    const { messages } = JSON.parse(init.body);
    assert.match(messages[0].content, /Across tasks.*failed despite triggering/);
    const { items, citation_index } = JSON.parse(messages[1].content);
    if (messages[0].content.includes("Module attribution cites unavailable evidence"))
      rejectedInvalidReference = true;
    for (const item of items) {
      if (item.kind === "changed_error_pair") pairs.set(item.task_id, item);
      const role = item.role;
      if (role) roles.set(item.run, role);
    }
    const first = items[0];
    const evidence = first.baseline_run ? [first.baseline_run, first.installed_run] :
      first.evidence instanceof Array ? first.evidence : [first.run];
    const keys = evidence.map(ref => {
      const key = Object.keys(citation_index).find(k => citation_index[k] === ref);
      assert.ok(key);
      return key;
    });
    return Response.json({ choices: [{ message: { content: JSON.stringify({
      summary: "Observed conditions vary across tasks.", evidence: keys,
      counterevidence: calls === 1 ? ["E-outside-this-batch"] : [],
    }) } }] });
  });
  const { groups } = await summarizeWithModel(policy, { harness_module: moduleId });
  const group = groups.find(g => g.module.revisions.includes(child.revision));
  assert.equal(group.llm_summary.summary, "Observed conditions vary across tasks.");
  assert.ok(rejectedInvalidReference);
  assert.ok(group.llm_summary.evidence.length > 0);
  assert.ok(group.llm_summary.evidence.every(ref => ref.startsWith("trace/")));
  assert.ok(calls > 1);
  assert.equal(group.paired_summary.gains, 1);
  assert.equal(group.paired_summary.regressions, 0);
  assert.equal(group.flipped_tasks.length, 1);
  assert.deepEqual([...pairs.keys()].sort(), [...expected.keys()].sort());
  for (const [task, [before, after]] of expected) {
    const pair = pairs.get(task);
    assert.deepEqual([pair.baseline_run, pair.installed_run], [before, after]);
    assert.equal(roles.get(before), "baseline");
    assert.equal(roles.get(after), "installed");
  }
  assert.match(pairs.get("lookup-0").baseline_only[0], /timeout$/);
  assert.match(pairs.get("lookup-0").installed_only[0], /permission denied$/);
  assert.deepEqual(pairs.get("turn").installed_only, ["turn/MODEL: quota"]);
  assert.deepEqual(pairs.get("cleared").installed_only, []);
});

test("a failed direction review can retry using only the current slice's evidence", async t => {
  const home = await mkdtemp(join(tmpdir(), "failure-review-"));
  t.after(() => rm(home, { recursive: true, force: true }));
  const keys = { AI4MED_DSH_SUMMARY_BASE_URL: "http://model.invalid",
    AI4MED_DSH_SUMMARY_MODEL: "fixture", AI4MED_DSH_SUMMARY_API: "chat/completions" };
  for (const [k, v] of Object.entries(keys)) {
    const previous = process.env[k];
    process.env[k] = v;
    t.after(() => previous === undefined ? delete process.env[k] : process.env[k] = previous);
  }
  let calls = 0;
  t.mock.method(globalThis, "fetch", async (_url, init) => {
    calls++;
    const { messages } = JSON.parse(init.body);
    const input = JSON.parse(messages[1].content);
    if (calls === 2) assert.equal(input.citation_index.E1, "trace/real-run");
    const finding = { claim: "claim", when_to_apply: "condition", action: "action",
      stop_condition: "stop", target_component: "skill", confidence: "low",
      evidence: [calls === 1 ? "trace/outside-the-slice" : "E1"], counterevidence: [] };
    const content = JSON.stringify({ summary: "summary", findings: [finding] });
    return Response.json({ choices: [{ message: { content } }] });
  });
  const summary = await induce({ dimension: "failure_review", value: "fixture" },
    [{ run_id: "real-run", task_id: "1", attempts: [] }], { home });
  assert.equal(calls, 2);
  assert.deepEqual(summary.findings[0].evidence, ["trace/real-run"]);
});
