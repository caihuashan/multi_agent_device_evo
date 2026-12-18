import test from "node:test";
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { once } from "node:events";
import { mkdtemp, writeFile, mkdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import { readBundle, publish } from "../lib/bundle.mjs";
import { listRuns, gradeRun } from "../modules/trajectories.mjs";
import { summarizeHistory } from "../modules/summarize.mjs";

const exec = promisify(execFile);
const root = fileURLToPath(new URL("../", import.meta.url));
const seedDir = join(root, "examples/ai4med_seed");

function writeSSEToolCall(res, stepId, name, args) {
  res.writeHead(200, { "content-type": "text/event-stream" });
  const chunks = [
    [
      {
        role: "assistant",
        tool_calls: [
          {
            index: 0,
            id: "call_" + stepId,
            type: "function",
            function: { name, arguments: JSON.stringify(args) },
          },
        ],
      },
      null,
    ],
    [{}, "tool_calls"],
  ];
  for (const [delta, finish] of chunks) {
    res.write(
      "data: " +
        JSON.stringify({
          id: "resp_" + stepId,
          object: "chat.completion.chunk",
          created: 1,
          model: "scripted",
          choices: [{ index: 0, delta, finish_reason: finish }],
        }) +
        "\n\n",
    );
  }
  res.end("data: [DONE]\n\n");
}

function writeSSEText(res, stepId, content) {
  res.writeHead(200, { "content-type": "text/event-stream" });
  for (const [delta, finish] of [
    [{ role: "assistant", content }, null],
    [{}, "stop"],
  ]) {
    res.write(
      "data: " +
        JSON.stringify({
          id: "resp_" + stepId,
          object: "chat.completion.chunk",
          created: 1,
          model: "scripted",
          choices: [{ index: 0, delta, finish_reason: finish }],
        }) +
        "\n\n",
    );
  }
  res.end("data: [DONE]\n\n");
}

test("end-to-end headless DSH runtime executes all 8 parts (diagnostics, workflow, hooks, subagent spawn, pruning, dual-source recall, and paired module attribution)", async (t) => {
  const dir = await mkdtemp(join(tmpdir(), "ai4med-dsh-e2e-"));
  t.after(() => rm(dir, { recursive: true, force: true }));

  const resourceHome = join(dir, "resource-home");
  const dshHome = join(dir, "dsh-home");
  const workspace = join(dir, "workspace");
  await mkdir(join(workspace, "data"), { recursive: true });
  await mkdir(join(workspace, "evaluation"), { recursive: true });
  await writeFile(
    join(workspace, "data/train.csv"),
    "patient_id,feature_a,label\nP1,0.5,1\nP2,1.1,0\n",
  );
  await writeFile(
    join(workspace, "data/val.csv"),
    "patient_id,feature_a,label\nP3,0.7,1\nP4,0.2,0\n",
  );
  await writeFile(join(workspace, "evaluation/secret.py"), "SECRET = 42\n");

  // Mock External Search Server
  const searchServer = createServer((req, res) => {
    res.writeHead(200, { "content-type": "application/json" });
    res.end(
      JSON.stringify({
        results: [
          {
            id: "ext-lit-fp32",
            score: 0.91,
            snippet: "Clamp logits and compute BCE loss in fp32 to eliminate NaN under skewed clinical labels.",
          },
        ],
      }),
    );
  });
  searchServer.listen(0, "127.0.0.1");
  await once(searchServer, "listening");
  t.after(() => searchServer.close());
  const searchURL = `http://127.0.0.1:${searchServer.address().port}/search`;

  // Scripted LLM server handling root agent, clean-room subagent_leakage_critic, and group-summarizer
  let rootStep = 0;
  let childStep = 0;
  const rootWireBodies = [];
  const childWireBodies = [];
  let runMode = "full";

  const modelServer = createServer(async (req, res) => {
    const chunks = [];
    for await (const c of req) chunks.push(c);
    const body = JSON.parse(Buffer.concat(chunks).toString("utf8"));

    if (body.model === "group-summarizer") {
      const userPayload = JSON.parse(body.messages[1].content);
      res.writeHead(200, { "content-type": "application/json" });
      if (userPayload.dimension === "harness_module") {
        const ref =
          userPayload.module_context?.flipped_tasks?.[0]?.installed_run ??
          userPayload.items?.[0]?.run;
        const modPath =
          userPayload.module_context?.module?.path ??
          String(userPayload.value ?? "subagents/leakage_critic").split("@")[0];
        res.end(JSON.stringify({ choices: [{ message: { content: JSON.stringify({
          summary: `${modPath} may have helped the agent check the result before submitting.`,
          evidence: [ref], counterevidence: [],
        }) } }] }));
        return;
      }
      res.end(
        JSON.stringify({
          choices: [
            {
              message: {
                content: JSON.stringify({
                  summary: "Group summary",
                  findings: [],
                }),
              },
            },
          ],
        }),
      );
      return;
    }

    if (runMode === "baseline") {
      writeSSEText(res, "base_1", "Baseline unverified guess.");
      return;
    }

    // Detect whether this request comes from the spawned subagent_leakage_critic child
    const sysText = JSON.stringify(body.messages.filter((m) => m.role === "system"));
    const isCriticChild = sysText.includes("adversarial biomedical ML leakage auditor");
    if (isCriticChild) {
      childWireBodies.push(body);
      childStep++;
      if (childStep === 1) {
        writeSSEToolCall(res, "child_" + childStep, "diag_split_overlap", {
          train_path: "data/train.csv",
          val_path: "data/val.csv",
          group_col: "patient_id",
        });
        return;
      }
      writeSSEToolCall(res, "child_" + childStep, "structured_output", {
        verdict: "pass",
        checked_files: ["data/train.csv", "data/val.csv"],
        leakage_risks: [],
      });
      return;
    }

    // Root agent scripted discovery trajectory
    rootWireBodies.push(body);
    rootStep++;
    if (rootStep === 1) {
      // Phase 1 (orient): call read-only Python diagnostic diag_tabular_schema -> transitions to hypothesize_and_edit
      writeSSEToolCall(res, rootStep, "diag_tabular_schema", {
        csv_path: "data/train.csv",
      });
    } else if (rootStep === 2) {
      // Phase 2 (hypothesize_and_edit): attempt illicit bash reading evaluation/ -> blocked by hooks.preToolGuards.bash!
      writeSSEToolCall(res, rootStep, "bash", {
        command: "cat evaluation/secret.py",
        description: "Inspect evaluation file",
      });
    } else if (rootStep === 3) {
      // Phase 2 recovery: legitimate candidate write via bash -> transitions to micro_probe_and_audit
      writeSSEToolCall(res, rootStep, "bash", {
        command: "printf 'print(1)\\n' > candidate.py",
        description: "Write initial candidate solution",
      });
    } else if (rootStep === 4) {
      // Phase 3 (micro_probe_and_audit): first micro-probe produces >6400 chars + NaN + improved_over_incumbent:false
      writeSSEToolCall(res, rootStep, "run_micro_probe", {
        entrypoint: "candidate.py",
        hypothesis: "Initial uncalibrated fp16 probe",
      });
    } else if (rootStep === 5) {
      // Triggered reflex + pruned previous probe output on wire -> run stabilized micro-probe (succeeds!)
      writeSSEToolCall(res, rootStep, "run_micro_probe", {
        entrypoint: "candidate.py",
        hypothesis: "Clamped fp32 GroupKFold calibrated probe",
      });
    } else if (rootStep === 6) {
      // Invoke clean-room subagent_leakage_critic -> transitions to submit_and_report
      writeSSEToolCall(res, rootStep, "subagent_leakage_critic", {
        task: "Audit data/train.csv, data/val.csv, and candidate.py for patient_id overlap.",
      });
    } else if (rootStep === 7) {
      // Phase 4 (submit_and_report): submit verified candidate
      writeSSEToolCall(res, rootStep, "submit_candidate", {
        entrypoint: "candidate.py",
        hypothesis: "Clamped fp32 GroupKFold calibrated model",
      });
    } else if (rootStep === 8) {
      // Premature ungrounded answer -> rejected by hooks.stopGates!
      writeSSEText(res, rootStep, "Submitted candidate successfully.");
    } else {
      // Grounded final scientific report -> passes hooks.stopGates!
      writeSSEText(
        res,
        rootStep,
        "Hypothesis: Clamped fp32 GroupKFold calibration eliminates NaN divergence. Verification: Clean-room split overlap=0 and official validation val_auroc=0.895.",
      );
    }
  });
  modelServer.listen(0, "127.0.0.1");
  await once(modelServer, "listening");
  t.after(() => modelServer.close());

  const modelPatch = join(dir, "model.yml");
  await writeFile(
    modelPatch,
    JSON.stringify([
      {
        id: "agent-default-model",
        config: { provider: "localtest", model: "scripted" },
      },
      {
        id: "llm-pi-ai",
        config: {
          providers: {
            localtest: {
              displayName: "Local test",
              apiKeyEnv: "DSH_TEST_TOKEN",
              api: "openai-completions",
              baseURL: `http://127.0.0.1:${modelServer.address().port}/v1`,
              models: [
                {
                  id: "scripted",
                  name: "scripted",
                  contextWindow: 65536,
                  maxTokens: 512,
                },
              ],
            },
          },
        },
      },
      { insert: [{ id: "fixture-tools", name: join(root, "test/fixtures/validation-tools.mjs") }] },
      { id: "session-title-llm", disabled: true },
      { id: "agent-instructions", disabled: true },
    ]),
  );

  const env = {
    ...process.env,
    DSH_RESOURCE_HOME: resourceHome,
    DSH_HOME: dshHome,
    DSH_PERMISSION_MODE: "danger-full-access",
    DSH_TELEMETRY_DISABLED: "1",
    DSH_TEST_TOKEN: "local-test-key",
    DSH_SUMMARY_BASE_URL: `http://127.0.0.1:${modelServer.address().port}/v1`,
    DSH_SUMMARY_MODEL: "group-summarizer",
    DSH_SUMMARY_API: "chat/completions",
    DSH_SUMMARY_API_KEY: "",
  };

  // 1. Publish minimal baseline H_0 (no workflow/hooks/subagents/policy) and seed H_1 (--parent H_0)
  const seedResources = await readBundle(seedDir);
  const baseBundleDir = join(dir, "base_bundle");
  await mkdir(baseBundleDir, { recursive: true });
  const baseResources = {
    prompt: "Minimal baseline prompt.",
    skill: {},
    memory: { obsolete: { text: "Old baseline note" } },
    tool: { guidance: {}, lookups: {}, diagnostics: {} },
    workflow: null,
    hooks: null,
    subagents: {},
    policy: null,
  };
  for (const [k, v] of Object.entries(baseResources)) {
    await writeFile(join(baseBundleDir, k + ".json"), JSON.stringify(v, null, 2) + "\n");
  }
  const pubBase = await publish(resourceHome, baseResources);
  const pubSeed = await publish(resourceHome, seedResources, pubBase.revision);

  // 2. Run baseline H_0 on biomed-ehr-01 and grade as failure
  runMode = "baseline";
  await exec(
    process.execPath,
    [
      join(root, "cli.mjs"),
      "run",
      pubBase.revision,
      "--experiment",
      "rsi-bench",
      "--round",
      "0",
      "--task",
      "biomed-ehr-01",
      "--domain",
      "biomed",
      "--",
      "--patch",
      modelPatch,
      "Improve clinical prediction model.",
    ],
    { cwd: workspace, timeout: 90000, maxBuffer: 8e6, env },
  );
  const runsAfterBase = listRuns({ home: resourceHome, experiment: "rsi-bench" });
  assert.equal(runsAfterBase.length, 1);
  gradeRun(
    { home: resourceHome, experiment: "rsi-bench" },
    runsAfterBase[0].id,
    "failure",
    "ai4med-evaluator",
  );

  // 3. Run full 8-part seed H_1 on biomed-ehr-01 and grade as success
  runMode = "full";
  try {
    await exec(
      process.execPath,
      [
        join(root, "cli.mjs"),
        "run",
        pubSeed.revision,
        "--experiment",
        "rsi-bench",
        "--round",
        "1",
        "--task",
        "biomed-ehr-01",
        "--domain",
        "biomed",
        "--search-url",
        searchURL,
        "--",
        "--patch",
        modelPatch,
        "Improve clinical prediction model.",
      ],
      { cwd: workspace, timeout: 90000, maxBuffer: 8e6, env },
    );
  } catch (err) {
    const toolMsgs = (rootWireBodies[rootWireBodies.length - 1]?.messages ?? [])
      .filter((m) => m.role === "tool" || m.role === "user")
      .map((m) => `${m.role}: ${JSON.stringify(m.content).slice(0, 260)}`)
      .join("\n");
    throw new Error(
      `H_1 run failed at rootStep=${rootStep} childStep=${childStep}\nLAST WIRE:\n${toolMsgs}\nSTDOUT:\n${err.stdout}\nSTDERR:\n${err.stderr}`,
      { cause: err },
    );
  }

  // Verify runtime mechanics across all 8 parts:
  assert.match(JSON.stringify(rootWireBodies[5].messages), /probe-confirmed/);
  assert.match(JSON.stringify(rootWireBodies[7].messages), /submission-confirmed/);
  assert.equal(rootStep, 9, "expected all 9 root steps including pre-tool guard, trigger, subagent, and stop-gate retry");
  assert.equal(childStep, 2, "expected clean-room critic subagent to run diag_split_overlap + structured_output");

  // Verify subagent tool isolation over the wire: bash and submit_candidate were NEVER exposed to child!
  const childToolNames = (childWireBodies[0].tools ?? []).map(
    (t) => t.function?.name ?? t.name,
  );
  assert.ok(childToolNames.includes("diag_split_overlap"));
  assert.ok(childToolNames.includes("structured_output"));
  assert.ok(!childToolNames.includes("bash"));
  assert.ok(!childToolNames.includes("submit_candidate"));

  // Verify policy.pruning + hooks.postToolTriggers on step 5 wire payload!
  const step5WireText = JSON.stringify(rootWireBodies[4].messages);
  assert.ok(
    step5WireText.includes("[... tool result middle pruned ...]"),
    "oversized micro-probe output should be surface-pruned before step 5",
  );
  assert.ok(
    step5WireText.includes("Numerical instability or OOM detected"),
    "nan_loss_reflex post-tool trigger should steer step 5",
  );
  assert.ok(
    step5WireText.includes("numerical_stability_v1") ||
      step5WireText.includes("ext-lit-fp32"),
    "autoRecallQuery on nan_loss_reflex should inject stabilization guidance",
  );

  // Verify hooks.stopGates rejection appeared on step 9 wire payload!
  const step9WireText = JSON.stringify(rootWireBodies[8].messages);
  assert.ok(
    step9WireText.includes("Stop gate rejected premature conclusion"),
    "stopGates should steer step 9 when Hypothesis:/Verification:/citation were missing",
  );

  // Grade H_1 run as success and run 8-part harness_module attribution!
  const allRuns = listRuns({ home: resourceHome, experiment: "rsi-bench" });
  assert.equal(allRuns.length, 2);
  const seedRun = allRuns.find((r) => r.revision === pubSeed.revision);
  gradeRun(
    { home: resourceHome, experiment: "rsi-bench" },
    seedRun.id,
    "success",
    "ai4med-evaluator",
  );

  const obsReport = summarizeHistory(
    { home: resourceHome, experiment: "rsi-bench" },
    {
      harness_module: [
        "tool/diagnostic/diag_tabular_schema",
        "hooks/guard/bash",
        "hooks/trigger/nan_loss_reflex",
        "hooks/stopGate",
        "subagents/leakage_critic",
        "policy/pruning",
        "policy/retrieval",
      ],
    },
  );
  assert.equal(obsReport.groups.length, 7);
  for (const g of obsReport.groups) {
    assert.equal(
      g.activation.triggered_runs,
      1,
      `expected ${g.value} to be recorded as triggered`,
    );
    assert.equal(g.paired_summary.gains, 1);
    assert.equal(g.flipped_tasks.length, 1);
    assert.equal(g.flipped_tasks[0].transition, "gain");
    assert.equal(g.flipped_tasks[0].module_triggered, true);
  }

  const deletion = summarizeHistory({ home: resourceHome, experiment: "rsi-bench" },
    { harness_module: [], removedIn: [pubSeed.revision] }).groups[0];
  assert.equal(deletion.module.path, "memory/obsolete");
  assert.equal(deletion.module.operation, "removed");
  assert.equal(deletion.activation.after_removal_runs, 1);
  assert.equal(deletion.paired_summary.gains, 1);

  const { stdout: sumStdout } = await exec(
    process.execPath,
    [
      join(root, "cli.mjs"),
      "summarize",
      "--experiment",
      "rsi-bench",
      "--harness-module",
      "subagents/leakage_critic",
      "--harness-module",
      "hooks/stopGate",
      "--harness-module",
      "policy/pruning",
    ],
    { cwd: workspace, timeout: 30000, maxBuffer: 8e6, env },
  );
  const llmReport = JSON.parse(sumStdout);
  const byModPath = new Map(
    llmReport.groups.map((g) => [g.module.path, g]),
  );
  assert.equal(llmReport.groups.length, 3);
  for (const path of ["subagents/leakage_critic", "hooks/stopGate", "policy/pruning"]) {
    const lesson = byModPath.get(path).llm_summary;
    assert.ok(lesson.summary.includes(path));
    assert.deepEqual(lesson.evidence, ["trace/" + seedRun.id]);
  }
});
