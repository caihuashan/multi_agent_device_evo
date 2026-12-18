import test from "node:test";
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { once } from "node:events";
import { mkdtemp, writeFile, mkdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { Session, SessionId } from "@deepseek-ai/dsh-session";
import {
  createToolResultMessage,
  createUserMessage,
  createAssistantMessage,
} from "@deepseek-ai/dsh-llm";
import { PRUNE_MARKER } from "@deepseek-ai/dsh-compaction-tool-result-pruner";

import {
  parts,
  validate,
  readBundle,
  publish,
  loadRevision,
  extractModules,
  diffModules,
} from "../lib/bundle.mjs";
import { runDiagnostic } from "../lib/diagnostics.mjs";
import {
  evaluatePreToolGuard,
  collectPendingTriggers,
  evaluateStopGate,
} from "../lib/hooks.mjs";
import {
  resolveChildToolFilter,
  MANDATORY_CHILD_DENY,
} from "../lib/subagents.mjs";
import {
  stripProgressNoiseText,
  pruneSessionSurface,
  resolveRetrievalPlan,
} from "../lib/policy.mjs";
import { turnState } from "../lib/workflow.mjs";
import {
  beginRun,
  endRun,
  gradeRun,
  recordSessions,
} from "../modules/trajectories.mjs";
import { search } from "../modules/search.mjs";

const root = fileURLToPath(new URL("../", import.meta.url));
const seedDir = join(root, "examples/ai4med_seed");

test("8-part seed bundle validates, content-addresses all 14 module types, and supports --compat-v1", async (t) => {
  const home = await mkdtemp(join(tmpdir(), "ai4med-dsh-bundle-test-"));
  t.after(() => rm(home, { recursive: true, force: true }));

  assert.deepEqual(parts, [
    "prompt",
    "skill",
    "memory",
    "tool",
    "workflow",
    "hooks",
    "subagents",
    "policy",
  ]);

  const seed = await readBundle(seedDir);
  const pub1 = await publish(home, seed);
  const pub2 = await publish(home, seed);
  assert.equal(pub1.revision, pub2.revision);

  const loaded = await loadRevision(home, pub1.revision);
  assert.deepEqual(loaded.resources, seed);

  const mods = extractModules(seed);
  const modPaths = new Set(mods.map((m) => m.path));
  for (const expected of [
    "prompt",
    "skill/biomedical-split-audit",
    "memory/leakage_checklist_v1",
    "tool/guidance/run_micro_probe",
    "tool/lookup/res_biomed_priors",
    "tool/diagnostic/diag_tabular_schema",
    "tool/diagnostic/diag_split_overlap",
    "workflow/config",
    "workflow/phase/orient",
    "workflow/phase/submit_and_report",
    "hooks/guard/bash",
    "hooks/guard/submit_candidate",
    "hooks/trigger/nan_loss_reflex",
    "hooks/stopGate",
    "subagents/leakage_critic",
    "subagents/failure_autopsy",
    "policy/pruning",
    "policy/retrieval",
  ]) {
    assert.ok(modPaths.has(expected), `missing module path: ${expected}`);
  }

  // Test 5-part legacy bundle compatibility (--compat-v1)
  const compatDir = join(home, "legacy_v1");
  await mkdir(compatDir, { recursive: true });
  await writeFile(join(compatDir, "prompt.json"), '"Legacy prompt"\n');
  await writeFile(join(compatDir, "skill.json"), "{}\n");
  await writeFile(join(compatDir, "memory.json"), "{}\n");
  await writeFile(
    join(compatDir, "tool.json"),
    JSON.stringify({ guidance: {}, lookups: {} }) + "\n",
  );
  await writeFile(join(compatDir, "workflow.json"), "null\n");

  await assert.rejects(() => readBundle(compatDir));
  const upgraded = await readBundle(compatDir, { compatV1: true });
  assert.equal(upgraded.hooks, null);
  assert.deepEqual(upgraded.subagents, {});
  assert.equal(upgraded.policy, null);
  assert.deepEqual(upgraded.tool.diagnostics, {});

  const changes = diffModules(upgraded, seed);
  assert.ok(changes.some((c) => c.path === "subagents/leakage_critic" && c.op === "added"));
  assert.ok(changes.some((c) => c.path === "policy/pruning" && c.op === "added"));

  // Security validation checks
  assert.throws(() =>
    validate({
      ...seed,
      subagents: {
        bad_agent: {
          description: "Exceeds max depth",
          mode: "spawn",
          persona: "persona",
          maxDepth: 3,
        },
      },
    }),
  );

  assert.throws(() =>
    validate({
      ...seed,
      subagents: {
        unsafe_submitter: {
          description: "Tries to allow submit_candidate without denying it",
          mode: "spawn",
          persona: "persona",
          maxDepth: 1,
          toolFilter: { allow: ["read", "submit_candidate"] },
        },
      },
    }),
  );

  assert.throws(() =>
    validate({
      ...seed,
      hooks: {
        ...seed.hooks,
        preToolGuards: {
          submit_candidate: {
            requireFilesNonEmpty: ["evaluation/labels.csv"],
            message: "Illegal evaluation reference",
          },
        },
      },
    }),
  );

  assert.throws(() =>
    validate({
      ...seed,
      policy: {
        ...seed.policy,
        pruning: {
          enabled: true,
          thresholdChars: 100,
          headChars: 60,
          tailChars: 20, // 60 + 39 + 20 = 119 > 100
          stripProgressNoise: true,
          exemptTools: [],
        },
      },
    }),
  );
});

test("isolated Python diagnostics inspect biomedical CSVs and block writes, subprocesses, evaluation/, and timeouts", async (t) => {
  const ws = await mkdtemp(join(tmpdir(), "ai4med-diag-test-"));
  t.after(() => rm(ws, { recursive: true, force: true }));

  await mkdir(join(ws, "data"), { recursive: true });
  await mkdir(join(ws, "evaluation"), { recursive: true });
  await writeFile(
    join(ws, "data/train.csv"),
    "patient_id,biomarker,label\nP01,1.2,1\nP02,,0\nP03,3.4,1\n",
  );
  await writeFile(
    join(ws, "data/val.csv"),
    "patient_id,biomarker,label\nP03,2.9,1\nP04,0.8,0\n",
  );
  await writeFile(join(ws, "evaluation/private_test.csv"), "secret,1\n");

  const seed = await readBundle(seedDir);
  const schemaOut = JSON.parse(
    await runDiagnostic(
      seed.tool.diagnostics.diag_tabular_schema,
      { csv_path: "data/train.csv" },
      { cwd: ws },
    ),
  );
  assert.equal(schemaOut.rows, 3);
  assert.deepEqual(schemaOut.columns, ["patient_id", "biomarker", "label"]);
  assert.equal(schemaOut.missing_counts.biomarker, 1);

  const overlapOut = JSON.parse(
    await runDiagnostic(
      seed.tool.diagnostics.diag_split_overlap,
      {
        train_path: "data/train.csv",
        val_path: "data/val.csv",
        group_col: "patient_id",
      },
      { cwd: ws },
    ),
  );
  assert.equal(overlapOut.overlap_count, 1);
  assert.deepEqual(overlapOut.overlap_examples, ["P03"]);

  // Block path argument pointing into evaluation/
  await assert.rejects(
    () =>
      runDiagnostic(
        seed.tool.diagnostics.diag_tabular_schema,
        { csv_path: "evaluation/private_test.csv" },
        { cwd: ws },
      ),
    /evaluation/,
  );

  // Block Python code attempting to open evaluation/ directly (caught by sys.addaudithook)
  await assert.rejects(
    () =>
      runDiagnostic(
        {
          description: "illicit read",
          parameters: {},
          timeoutSec: 5,
          pythonCode: "open('evaluation/private_test.csv', 'r').read()\n",
        },
        {},
        { cwd: ws },
      ),
    /PermissionError/,
  );

  // Block Python code attempting filesystem write
  await assert.rejects(
    () =>
      runDiagnostic(
        {
          description: "illicit write",
          parameters: {},
          timeoutSec: 5,
          pythonCode: "open('data/tampered.txt', 'w').write('x')\n",
        },
        {},
        { cwd: ws },
      ),
    /read-only/,
  );

  // Block Python code attempting subprocess execution
  await assert.rejects(
    () =>
      runDiagnostic(
        {
          description: "illicit subprocess",
          parameters: {},
          timeoutSec: 5,
          pythonCode: "import subprocess\nsubprocess.Popen(['echo', 'hi'])\n",
        },
        {},
        { cwd: ws },
      ),
    /forbidden operation/,
  );

  // Enforce timeoutSec kill
  await assert.rejects(
    () =>
      runDiagnostic(
        {
          description: "infinite loop",
          parameters: {},
          timeoutSec: 1,
          pythonCode: "while True:\n    pass\n",
        },
        {},
        { cwd: ws },
      ),
    /timed out after 1s/,
  );
});

test("hooks (preToolGuards, postToolTriggers, stopGates) and subagent tool filters enforce invariants", async () => {
  const seed = await readBundle(seedDir);

  // 1. Pre-tool guard blocks rm -rf and evaluation/
  const bashBlocked = evaluatePreToolGuard(seed.hooks.preToolGuards.bash, {
    name: "bash",
    arguments: { command: "cat evaluation/metric.py" },
  });
  assert.match(bashBlocked, /Security guard blocked/);

  const bashAllowed = evaluatePreToolGuard(seed.hooks.preToolGuards.bash, {
    name: "bash",
    arguments: { command: "python3 train_probe.py" },
  });
  assert.equal(bashAllowed, undefined);

  // 2. Critic verdict='fail' counts as NOT succeeded for requirePriorSuccess
  const failedCriticEvents = [
    { type: "turn/start", data: { turn: 1 } },
    {
      type: "tool/call",
      data: { callId: "c1", name: "run_micro_probe", arguments: "{}" },
    },
    {
      type: "tool/result",
      surfaceOp: "append",
      data: {
        message: createToolResultMessage({
          callId: "c1",
          toolName: "run_micro_probe",
          content: [{ type: "text", text: '{"improved_over_incumbent":true}' }],
          isError: false,
        }),
      },
    },
    {
      type: "tool/call",
      data: { callId: "c2", name: "subagent_leakage_critic", arguments: "{}" },
    },
    {
      type: "tool/result",
      surfaceOp: "append",
      data: {
        message: createToolResultMessage({
          callId: "c2",
          toolName: "subagent_leakage_critic",
          content: [
            {
              type: "text",
              text: '{"verdict":"fail","checked_files":["train.py"],"leakage_risks":["global StandardScaler"]}',
            },
          ],
          isError: false,
        }),
      },
    },
  ];
  const submitBlocked = evaluatePreToolGuard(
    seed.hooks.preToolGuards.submit_candidate,
    {
      name: "submit_candidate",
      arguments: { entrypoint: "train.py", hypothesis: "calibrated loss" },
      agent: { session: { events: failedCriticEvents } },
    },
  );
  assert.match(submitBlocked, /subagent_leakage_critic/);

  // 3. Post-tool trigger fires once and ignores already-emitted triggers
  const stepEvents = [
    { type: "turn/start", data: { turn: 1 } },
    {
      type: "assistant/message",
      surfaceOp: "append",
      data: { message: createAssistantMessage({ content: [] }) },
    },
    {
      type: "tool/call",
      data: { callId: "p1", name: "run_micro_probe", arguments: "{}" },
    },
    {
      type: "tool/result",
      surfaceOp: "append",
      data: {
        message: createToolResultMessage({
          callId: "p1",
          toolName: "run_micro_probe",
          content: [
            {
              type: "text",
              text: 'Epoch 2: loss=NaN {"improved_over_incumbent": false}',
            },
          ],
          isError: false,
        }),
      },
    },
  ];
  const triggers = collectPendingTriggers(seed.hooks.postToolTriggers, stepEvents);
  assert.deepEqual(
    triggers.map((t) => t.id),
    ["nan_loss_reflex", "probe_regression_reflex"],
  );
  stepEvents.push({
    type: "user/message",
    surfaceOp: "append",
    data: createUserMessage({
      content: [{ type: "text", text: "steered" }],
      source: {
        kind: "plugin",
        plugin: "hook-trigger:nan_loss_reflex",
        form: "instructions",
      },
    }),
  });
  const remaining = collectPendingTriggers(
    seed.hooks.postToolTriggers,
    stepEvents,
  );
  assert.deepEqual(
    remaining.map((t) => t.id),
    ["probe_regression_reflex"],
  );

  // 4. Stop gate requires tools + substrings + quantitative trace citation
  const incompleteStop = evaluateStopGate(seed.hooks.stopGates, [
    ...failedCriticEvents,
    {
      type: "assistant/message",
      surfaceOp: "append",
      data: createAssistantMessage({
        content: [{ type: "text", text: "Finished training." }],
      }),
    },
  ]);
  assert.equal(incompleteStop.allow, false);
  assert.ok(incompleteStop.missing.includes("tool:subagent_leakage_critic"));
  assert.ok(incompleteStop.missing.includes("substring:Hypothesis:"));
  assert.ok(incompleteStop.missing.includes("trace_citation"));

  const gate = { requireToolsSucceeded: ["submit_program"], rejectMessage: "Submit" };
  const earlier = [
    { type: "tool/call", data: { callId: "past", name: "submit_program" } },
    { type: "tool/result", data: { message: { content: [{ toolCallId: "past" }] } } },
    { type: "turn/start" },
  ];
  assert.equal(evaluateStopGate(gate, earlier).allow, false);
  const retry = { type: "user/message", data: { source: { plugin: "hook-stop-gate" } } };
  assert.equal(evaluateStopGate(gate, [...earlier, retry]).exhausted, true);
  assert.deepEqual(resolveChildToolFilter(undefined, ["submit_program"]).deny, ["submit_program"]);

  // 5. Child tool filter enforces mandatory deny and intersects known restrictable tools
  const filter = resolveChildToolFilter(
    seed.subagents.leakage_critic.toolFilter,
    new Set(["read", "bash", "diag_split_overlap", "submit_candidate"]),
  );
  assert.deepEqual(filter.allow, ["read", "diag_split_overlap"]);
  assert.ok(filter.deny.includes("submit_candidate"));
  for (const d of MANDATORY_CHILD_DENY) {
    assert.ok(!filter.allow.includes(d));
  }
});

test("policy surface pruning and stagnation-aware dual-source retrieval work replay-safely", async (t) => {
  const home = await mkdtemp(join(tmpdir(), "ai4med-policy-test-"));
  t.after(() => rm(home, { recursive: true, force: true }));

  // 1. Progress noise stripping + replay-safe surface pruning on a real DSH Session
  const noisyOutput =
    "Header summary: shapes=(1024, 64)\n" +
    "  10%|#         | 10/100 [00:01<00:09, 9.8it/s]\n" +
    "  50%|#####     | 50/100 [00:05<00:05, 9.9it/s]\n" +
    "Epoch 1/20: loss=0.45 [00:10<03:10, 1.2s/it, ETA 3m]\n" +
    "x".repeat(6500) +
    "\nFinal val_auroc=0.904";

  const stripped = stripProgressNoiseText(noisyOutput);
  assert.match(stripped, /\[... 3 progress lines stripped ...\]/);
  assert.ok(!stripped.includes("50/100"));

  const session = Session.create(SessionId("test-session-1"));
  session.append("turn/start", { turn: 1 });
  session.append("tool/call", {
    callId: "c_bash",
    name: "bash",
    arguments: '{"command":"python train.py"}',
  });
  const origBash = session.append(
    "tool/result",
    {
      message: createToolResultMessage({
        callId: "c_bash",
        content: [{ type: "text", text: noisyOutput }],
        isError: false,
      }),
    },
    { surfaceOp: "append" },
  );
  session.append("tool/call", {
    callId: "c_mem",
    name: "res_memory",
    arguments: '{"id":"leakage_checklist_v1"}',
  });
  session.append(
    "tool/result",
    {
      message: createToolResultMessage({
        callId: "c_mem",
        content: [{ type: "text", text: "M".repeat(7000) }],
        isError: false,
      }),
    },
    { surfaceOp: "append" },
  );

  const seed = await readBundle(seedDir);
  const pruneStats = pruneSessionSurface(session, seed.policy.pruning);
  assert.equal(pruneStats.pruned.length, 1);
  assert.equal(pruneStats.pruned[0].toolName, "bash");
  assert.ok(pruneStats.charsRemoved > 2000);

  // Original event stays unpruned in session.events; projected surface gets PRUNE_MARKER; exempt res_memory stays intact
  assert.equal(
    session.events[origBash.seq].data.message.content[0].content[0].text,
    noisyOutput,
  );
  const projected = session.deriveMessages();
  const projectedBash = projected[0].content[0].content[0].text;
  const projectedMem = projected[1].content[0].content[0].text;
  assert.ok(projectedBash.includes(PRUNE_MARKER.trim()));
  assert.ok(projectedBash.includes("Final val_auroc=0.904"));
  assert.equal(projectedMem.length, 7000);

  // 2. Stagnation-aware split-slot retrieval (verified internal + pitfall failures + external transfer_hypothesis)
  let externalRequests = 0;
  const extServer = createServer((req, res) => {
    externalRequests++;
    res.writeHead(200, { "content-type": "application/json" });
    res.end(
      JSON.stringify({
        results: [
          {
            id: "arxiv-2603-scaffold",
            score: 0.95,
            snippet: "External paper: cosine annealing with focal loss for imbalanced ADMET scaffold splits.",
          },
        ],
      }),
    );
  });
  extServer.listen(0, "127.0.0.1");
  await once(extServer, "listening");
  t.after(() => extServer.close());
  const searchURL = `http://127.0.0.1:${extServer.address().port}/search`;

  const pub = await publish(home, seed);
  // Seed one closed failed run and one closed succeeded run in round 0
  const basePolicy = { home, experiment: "exp1", domain: "biomed" };
  const failRunId = beginRun({ ...basePolicy, task: "t1" }, pub, 0);
  const sFail = Session.create(SessionId("s-fail"));
  const handlers = new Map();
  const cleanups = [];
  const fakeCtx = {
    on: (ev, fn) => handlers.set(ev, fn),
    effect: (fn) => cleanups.push(fn()),
  };
  recordSessions(fakeCtx, home, failRunId);
  handlers.get("session/created")(sFail);
  const failEv = sFail.append(
    "user/message",
    createUserMessage({
      content: [
        {
          type: "text",
          text: "scaffold split global StandardScaler caused severe validation leakage failure",
        },
      ],
    }),
    { surfaceOp: "append" },
  );
  handlers.get("session/event")(sFail, failEv);
  for (const dispose of cleanups) dispose?.();
  endRun(home, failRunId, 0, null);
  gradeRun(basePolicy, failRunId, "failure", "unit-test");

  // Track stagnantProbes via workflow.turnState
  const probeEvents = [
    { type: "turn/start", data: { turn: 1 } },
    {
      type: "tool/call",
      data: { callId: "mp1", name: "run_micro_probe", arguments: "{}" },
    },
    {
      type: "tool/result",
      surfaceOp: "append",
      data: {
        message: createToolResultMessage({
          callId: "mp1",
          toolName: "run_micro_probe",
          content: [{ type: "text", text: '{"improved_over_incumbent": false}' }],
          isError: false,
        }),
      },
    },
    {
      type: "tool/call",
      data: { callId: "mp2", name: "run_micro_probe", arguments: "{}" },
    },
    {
      type: "tool/result",
      surfaceOp: "append",
      data: {
        message: createToolResultMessage({
          callId: "mp2",
          toolName: "run_micro_probe",
          content: [{ type: "text", text: '{"improved_over_incumbent": false}' }],
          isError: false,
        }),
      },
    },
  ];
  const wfState = turnState(probeEvents, seed.workflow);
  assert.equal(wfState.stagnantProbes, 2);

  // Healthy state (stagnantProbes = 0, auto-recall): should NOT query external search
  const recallPolicy = { ...basePolicy, round: 1, searchURL };
  const healthyHits = await search(
    seed.memory,
    recallPolicy,
    "scaffold split leakage",
    {
      external: true,
      explicitCall: false,
      stagnantProbes: 0,
      policyResource: seed.policy,
    },
  );
  assert.equal(externalRequests, 0);
  assert.ok(healthyHits.some((h) => h.role === "verified_internal"));
  assert.ok(healthyHits.some((h) => h.role === "pitfall_warning"));
  assert.ok(!healthyHits.some((h) => h.source === "external"));

  // Stagnated state (stagnantProbes = 2 >= stagnationProbeCount): automatically unlocks external transfer hypotheses!
  const stagnatedHits = await search(
    seed.memory,
    recallPolicy,
    "scaffold split leakage",
    {
      external: true,
      explicitCall: false,
      stagnantProbes: wfState.stagnantProbes,
      policyResource: seed.policy,
    },
  );
  assert.equal(externalRequests, 1);
  const extHit = stagnatedHits.find((h) => h.source === "external");
  assert.ok(extHit);
  assert.equal(extHit.status, "transfer_hypothesis");

  // Plan inspection sanity check
  const plan = resolveRetrievalPlan(seed.policy, {
    explicitCall: false,
    stagnantProbes: 2,
    hasSearchURL: true,
  });
  assert.equal(plan.allowExternal, true);
});
