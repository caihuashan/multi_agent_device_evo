#!/usr/bin/env node
import { spawn } from "node:child_process";
import { once } from "node:events";
import {
  readFile,
  writeFile,
  mkdtemp,
  rm,
  mkdir,
  rmdir,
  readdir,
} from "node:fs/promises";
import { tmpdir, homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { selectHistory, usesHistoryFilters } from "./lib/recall.mjs";
import {
  check,
  loadRevision,
  publish,
  readBundle,
  diffModules,
  revisionPattern,
  parts,
  idPattern,
} from "./lib/bundle.mjs";

const root = dirname(fileURLToPath(import.meta.url));
const usage = `node cli.mjs publish DIR [--parent REV] [--compat-v1]
node cli.mjs checkout REV NEW_DIR
node cli.mjs diff REV_A REV_B [--modules]
node cli.mjs remember BANK ID NOTE.json
node cli.mjs summarize [--observations-only] [--task-id ID] [--round-id N] [--harness-version REV] [--harness-module SELECTOR] [--experiment NAME] [--bank BANK]
node cli.mjs wiki-index WIKI_OR_ROUND.json [PREVIOUS_INDEX.json] --domain SOURCE
node cli.mjs wiki-recall QUERY.json SOURCE_INDEX.json [...] --domain TARGET
node cli.mjs wiki-search WIKI_OR_ROUND_OR_QUERY.json [--mode dual|content|structure] [--task-id ID] [--domain TARGET] [--search-provider responses-web|http-json|mwmbl] [--search-url URL] [--search-model MODEL] [--telemetry]
node cli.mjs wiki EPISODE_REPORT.json [PREVIOUS_WIKI.json]
node cli.mjs freeze-retrieval SNAPSHOT.sqlite --domain DOMAIN [--bank TRAINING_NOTES]
node cli.mjs grade RUN_ID success|failure [--grader NAME] [--experiment NAME] [--bank BANK]
node cli.mjs search DIR_OR_REV [QUERY] [--compat-v1] [--bank NAME] [--domain NAME] [--exclude-task ID] [--search-url URL]
node cli.mjs trajectories [--experiment NAME] [--bank BANK] [--round N] [--revision REV]
node cli.mjs trajectory RUN_ID [--experiment NAME] [--bank BANK]
node cli.mjs run DIR_OR_REV [--compat-v1] [--experiment NAME] [--round N] [--task ID] [--same-round-recall] [--retrieval-mode offline|internal|dual] [--retrieval-snapshot FILE] [--search-url URL] [--no-search] -- [DSH launcher flags] "task"
Recall selectors (repeatable): --recall-round N --recall-task TASK_ID --recall-harness REV --recall-outcome success|failure|ungraded
Storage: DSH_RESOURCE_HOME or AI4MED_DSH_RESOURCE_HOME or ~/.ai4med-dsh-resources`;

async function main(argv) {
  const [cmd, ...rest] = argv;
  if (!cmd || cmd === "--help") {
    console.log(usage);
    return;
  }
  const boundary = rest.indexOf("--");
  const { values, positionals: p } = parseArgs({
    args: boundary < 0 ? rest : rest.slice(0, boundary),
    allowPositionals: true,
    options: {
      parent: { type: "string" },
      "compat-v1": { type: "boolean" },
      modules: { type: "boolean" },
      "observations-only": { type: "boolean" },
      grader: { type: "string" },
      "task-id": { type: "string", multiple: true },
      "round-id": { type: "string", multiple: true },
      "harness-version": { type: "string", multiple: true },
      "harness-module": { type: "string", multiple: true },
      "recall-round": { type: "string", multiple: true },
      "recall-task": { type: "string", multiple: true },
      "recall-harness": { type: "string", multiple: true },
      "recall-outcome": { type: "string", multiple: true },
      experiment: { type: "string" },
      round: { type: "string" },
      "same-round-recall": { type: "boolean" },
      task: { type: "string" },
      revision: { type: "string" },
      bank: { type: "string" },
      domain: { type: "string" },
      "exclude-task": { type: "string", multiple: true },
      "retrieval-mode": { type: "string" },
      "retrieval-snapshot": { type: "string" },
      "no-search": { type: "boolean" },
      "search-url": { type: "string" },
      "search-provider": { type: "string" },
      "search-model": { type: "string" },
      mode: { type: "string" },
      telemetry: { type: "boolean" },
    },
  });

  const home = resolve(
    process.env.DSH_RESOURCE_HOME ||
      process.env.AI4MED_DSH_RESOURCE_HOME ||
      join(homedir(), ".ai4med-dsh-resources"),
  );
  const compatV1 = Boolean(values["compat-v1"]);
  const bundle = async (x) =>
    revisionPattern.test(x)
      ? loadRevision(home, x)
      : publish(home, await readBundle(x, { compatV1 }));

  const retrievalMode = values["retrieval-mode"] ?? (values["no-search"] ? "offline" : undefined);
  const snapshot = values["retrieval-snapshot"];
  if (retrievalMode !== undefined || snapshot !== undefined) {
    check(cmd === "run" && ["offline", "internal", "dual"].includes(retrievalMode), "Invalid runtime retrieval mode");
    check(!values["no-search"] || retrievalMode === "offline", "Conflicting retrieval modes");
    check((retrievalMode !== "offline") === Boolean(snapshot), "internal/dual require a frozen snapshot; offline accepts none");
    check((retrievalMode === "dual") === Boolean(values["search-url"]), "Only dual mode accepts and requires --search-url");
    if (snapshot) {
      const { readSnapshot } = await import("./modules/retrieval_snapshot.mjs");
      const meta = readSnapshot(resolve(snapshot), db => db.prepare("SELECT domain FROM metadata").get());
      check(meta?.domain === values.domain, "Retrieval snapshot domain mismatch");
    }
  }
  if (cmd === "freeze-retrieval") {
    check(p.length === 1, "Expected a new output file");
    if (values.bank) check(idPattern.test(values.bank), "Invalid bank name");
    const { freezeRetrieval } = await import("./modules/retrieval_snapshot.mjs");
    await freezeRetrieval(resolve(p[0]), { home, domain: values.domain, bank: values.bank });
    return;
  }
  const policy = {
    retrievalMode,
    snapshot: snapshot && resolve(snapshot),
    home,
    bank: values.bank,
    experiment: values.experiment ?? "default",
    task: values.task,
    sameRoundRecall: values["same-round-recall"] ?? false,
    domain: values.domain,
    excludeTasks: values["exclude-task"] ?? [],
    searchURL: values["search-url"],
    searchEnabled: retrievalMode !== "offline",
  };
  const readCommand = ["search", "trajectory", "trajectories"].includes(cmd);
  const aliases = readCommand
    ? { round: values.round, task_id: values.task, harness: values.revision }
    : {};
  policy.recall = selectHistory(selectHistory({}, aliases), {
    round: values["recall-round"],
    task_id: values["recall-task"],
    harness: values["recall-harness"],
    outcome: values["recall-outcome"],
  });

  if (values.bank) check(idPattern.test(values.bank), "Invalid bank name");
  if (policy.searchURL)
    check(
      ["https:", "http:"].includes(new URL(policy.searchURL).protocol),
      "Expected HTTP(S) search URL",
    );

  if (cmd === "summarize" && !p.length) {
    const summarize = values["observations-only"]
      ? (await import("./modules/summarize.mjs")).summarizeHistory
      : (await import("./modules/induction.mjs")).summarizeWithModel;
    console.log(
      JSON.stringify(
        await summarize(policy, {
          task_id: values["task-id"],
          round_id: values["round-id"],
          harness_version: values["harness-version"],
          harness_module: values["harness-module"],
        }),
        null,
        2,
      ),
    );
  } else if (cmd === "wiki" && (p.length === 1 || p.length === 2)) {
    const { compileWiki } = await import("./modules/wiki.mjs");
    const report = JSON.parse(await readFile(p[0], "utf8"));
    const previous = p[1] ? JSON.parse(await readFile(p[1], "utf8")) : undefined;
    const domain = values.domain ?? report.domain ?? previous?.domain;
    if ([report.domain, previous?.domain].some((d) => d && d !== domain))
      throw Error("Conflicting Wiki domains");
    const wiki = await compileWiki(report.groups, previous, undefined, { roundId: report.round_id ?? values["round-id"]?.[0] });
    if (domain) wiki.domain = domain;
    console.log(JSON.stringify(wiki, null, 2));
  } else if (cmd === "wiki-index" && (p.length === 1 || p.length === 2)) {
    const { buildIndex } = await import("./modules/structure.mjs");
    const previousIndex = p[1]
      ? JSON.parse(await readFile(p[1], "utf8"))
      : undefined;
    console.log(
      JSON.stringify(
        await buildIndex(
          JSON.parse(await readFile(p[0], "utf8")),
          values.domain,
          undefined,
          { previousIndex, cacheDir: join(home, "structure-signatures") },
        ),
        null,
        2,
      ),
    );
  } else if (cmd === "wiki-recall" && p.length >= 2) {
    const { profile, rankStructural } = await import("./modules/structure.mjs");
    const [query, ...indexes] = await Promise.all(
      p.map(async (file) => JSON.parse(await readFile(file, "utf8"))),
    );
    if (
      !query.decision ||
      !Object.values(query.decision).some(
        (v) => typeof v === "string" && v.trim(),
      )
    )
      throw Error("Missing target decision");
    console.log(
      JSON.stringify(
        rankStructural(
          await profile(query.decision, {
            cacheDir: join(home, "structure-signatures"),
          }),
          indexes,
          {
            domain: values.domain,
            task_ids: query.task_ids,
            group_keys: query.group_keys,
          },
        ),
        null,
        2,
      ),
    );
  } else if (cmd === "wiki-search" && p.length === 1) {
    const {
      webEvidenceSchema,
      webSearchConfig,
      createWebTelemetry,
      selectContentAnchors,
      recallContentWeb,
      recallStructuralWeb,
    } = await import("./modules/web_evidence.mjs");
    const { profile } = await import("./modules/structure.mjs");
    const { proposalPages } = await import("./modules/wiki.mjs");
    const input = JSON.parse(await readFile(p[0], "utf8"));
    const wiki = input.wiki ?? (input.schema === "episode-wiki/v1" ? input : undefined);
    const taskIds = values["task-id"] ?? input.task_ids ?? [];
    check(Array.isArray(taskIds) && taskIds.every(id => typeof id === "string" && id.trim()), "Expected task IDs");
    if (input.decision !== undefined)
      check(input.decision && typeof input.decision === "object" && !Array.isArray(input.decision) &&
        Object.values(input.decision).some(v => typeof v === "string" && v.trim()), "Expected a nonempty decision");
    check(wiki || Array.isArray(input.groups) || Array.isArray(input.wiki_pages) || input.decision,
      "Expected a Wiki, round snapshot, task summaries, wiki_pages, or {decision}");
    const wikiPages = wiki ? proposalPages(wiki, taskIds.length ? taskIds :
      [...new Set(Object.values(wiki.pages).flatMap(page => page.task_ids))]) : input.wiki_pages ?? [];
    const context = { wikiPages, taskGroups: input.groups ?? [], taskIds, decision: input.decision,
      domain: values.domain ?? input.domain ?? wiki?.domain ?? "" };
    const webConfig = webSearchConfig({
      mode: values.mode ?? process.env.DSH_WEB_SEARCH_MODE ?? "dual",
      provider: values["search-provider"], searchURL: values["search-url"], searchModel: values["search-model"],
      cacheDir: join(home, "web-evidence"),
    });
    const telemetry = values.telemetry ? createWebTelemetry() : null;
    const signatures = [];
    if (["structure", "dual"].includes(webConfig.mode)) {
      const taskAnchors = selectContentAnchors({ ...context, wikiPages: [], maxAnchors: 4 });
      const anchors = taskAnchors.length ? taskAnchors : selectContentAnchors({ ...context, maxAnchors: 4 });
      for (const { decision } of anchors)
        signatures.push(await profile(decision, { cacheDir: join(home, "structure-signatures") }));
    }
    const [web_content_clues, web_structural_patterns] = await Promise.all([
      recallContentWeb(context, { webConfig, telemetry }), recallStructuralWeb(signatures, { webConfig, telemetry }),
    ]);
    console.log(JSON.stringify({ schema: webEvidenceSchema, mode: webConfig.mode, provider: webConfig.provider,
      web_content_clues, web_structural_patterns, ...(telemetry ? { telemetry } : {}) }, null, 2));
  } else if (cmd === "trajectories" && !p.length) {
    const { listRuns } = await import("./modules/trajectories.mjs");
    for (const run of listRuns(policy)) console.log(JSON.stringify(run));
  } else if (cmd === "grade" && p.length === 2) {
    const { gradeRun } = await import("./modules/trajectories.mjs");
    gradeRun(policy, p[0], p[1], values.grader);
    console.log(
      JSON.stringify({
        id: p[0],
        outcome: p[1],
        grader: values.grader ?? null,
      }),
    );
  } else if (cmd === "trajectory" && p.length === 1) {
    const { trajectory } = await import("./modules/trajectories.mjs");
    for (const row of trajectory(policy, p[0])) {
      if (!process.stdout.write(JSON.stringify(row) + "\n"))
        await once(process.stdout, "drain");
    }
  } else if (cmd === "publish" && p.length === 1) {
    const { revision, parent, components } = await publish(
      home,
      await readBundle(p[0], { compatV1 }),
      values.parent,
    );
    console.log(JSON.stringify({ revision, parent, components }, null, 2));
  } else if (cmd === "checkout" && p.length === 2) {
    const { resources } = await loadRevision(home, p[0]);
    await mkdir(p[1]);
    const created = [];
    try {
      for (const k of parts) {
        const path = join(p[1], k + ".json");
        await writeFile(path, JSON.stringify(resources[k], null, 2) + "\n", {
          flag: "wx",
        });
        created.push(path);
      }
    } catch (error) {
      for (const path of created) await rm(path, { force: true });
      if (!(await readdir(p[1])).length) await rmdir(p[1]);
      throw error;
    }
  } else if (cmd === "diff" && p.length === 2) {
    const [a, b] = await Promise.all(p.map((x) => loadRevision(home, x)));
    if (values.modules) {
      console.log(
        JSON.stringify(diffModules(a.resources, b.resources), null, 2),
      );
    } else {
      console.log(
        JSON.stringify(parts.filter((k) => a.components[k] !== b.components[k])),
      );
    }
  } else if (cmd === "remember" && p.length === 3) {
    const { remember } = await import("./modules/memory.mjs");
    await remember(home, p[0], p[1], JSON.parse(await readFile(p[2], "utf8")));
  } else if (
    cmd === "search" &&
    (p.length === 2 || (p.length === 1 && usesHistoryFilters(policy)))
  ) {
    const record = await bundle(p[0]);
    const { search } = await import("./modules/search.mjs");
    console.log(
      JSON.stringify(
        await search(record.resources.memory, policy, p[1] ?? "", {
          external: Boolean(policy.searchURL),
          explicitCall: true,
          policyResource: record.resources.policy,
        }),
        null,
        2,
      ),
    );
  } else if (cmd === "run" && p.length === 1 && boundary >= 0) {
    const record = await bundle(p[0]);
    const { revision } = record;
    const { generation, beginRun, endRun } = await import(
      "./modules/trajectories.mjs"
    );
    const round = await generation(home, record, values.round);
    const runId = beginRun(policy, record, round);
    let exitCode = 1,
      endSignal = null;
    console.error(
      "Trajectory " + runId + " | round " + round + " | revision " + revision,
    );
    let dir;
    try {
      dir = await mkdtemp(join(tmpdir(), "dsh-resources-"));
      const patch = join(dir, "resources.yml");
      const rows = [
        { id: "tools", config: { mode: "native" } },
        {
          insert: [
            {
              id: "evolvable-resources",
              name: join(root, "plugin.mjs"),
              config: {
                ...policy,
                revision,
                round,
                runId,
                workspaceDir: process.cwd(),
                diagnosticSandbox: process.env.DSH_DIAGNOSTIC_SANDBOX
                  ? JSON.parse(process.env.DSH_DIAGNOSTIC_SANDBOX)
                  : undefined,
              },
            },
          ],
        },
      ];
      if (record.resources.policy?.pruning) {
        rows.push({ id: "tool-result-pruner", disabled: true });
      }
      await writeFile(patch, JSON.stringify(rows), { mode: 0o600 });
      const native = rest.slice(boundary + 1);
      const cli = fileURLToPath(
        new URL(
          "lib/bin.js",
          import.meta.resolve("@deepseek-ai/dsh/package.json"),
        ),
      );
      const child = spawn(
        process.execPath,
        [
          "--expose-internals",
          cli,
          "--profile",
          "headless",
          "--patch",
          patch,
          ...native,
        ],
        { stdio: "inherit", env: { ...process.env } },
      );
      const forward = (s) => () => child.kill(s);
      const sigint = forward("SIGINT"),
        sigterm = forward("SIGTERM");
      process.on("SIGINT", sigint);
      process.on("SIGTERM", sigterm);
      try {
        const [code, signal] = await once(child, "close");
        exitCode = code;
        endSignal = signal;
        process.exitCode = code ?? (signal === "SIGINT" ? 130 : 143);
      } finally {
        process.off("SIGINT", sigint);
        process.off("SIGTERM", sigterm);
      }
    } finally {
      try {
        endRun(home, runId, exitCode, endSignal);
      } finally {
        if (dir) await rm(dir, { recursive: true, force: true });
      }
    }
  } else throw new Error(usage);
}

main(process.argv.slice(2)).catch((e) => {
  console.error(e.message);
  process.exitCode = 1;
});
