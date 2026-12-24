import { createUserMessage } from "@deepseek-ai/dsh-llm";
import { defineTool } from "@deepseek-ai/dsh-tools";
import { BUNDLED_SKILL_RANK } from "@deepseek-ai/dsh-skill";
import { selectHistory, usesHistoryFilters, outcomes } from "./lib/recall.mjs";
import { loadRevision } from "./lib/bundle.mjs";
import {
  recordSessions,
  hasPastRuns,
  listRuns,
  trajectory,
} from "./modules/trajectories.mjs";
import { turnState, textOf } from "./lib/workflow.mjs";
import { registerDiagnostics } from "./lib/diagnostics.mjs";
import { registerDesigner } from "./lib/designer.mjs";
import {
  isRootAgent,
  evaluatePreToolGuard,
  collectPendingTriggers,
  evaluateStopGate,
} from "./lib/hooks.mjs";
import { registerSubagents } from "./lib/subagents.mjs";
import { pruneSessionSurface } from "./lib/policy.mjs";

export const name = "ai4med-dsh-evolvable-resources";
export const inject = [
  "systemPrompt",
  "skills",
  "tools",
  "subagents",
  "tokenMeter",
];

const message = (plugin, text) =>
  createUserMessage({
    content: [{ type: "text", text }],
    source: { kind: "plugin", plugin, form: "instructions" },
  });

function valueTool(toolName, description, key, execute) {
  return defineTool({
    name: toolName,
    description,
    parameters: {
      [key]: { type: "string", required: true, description: key },
    },
    output: {
      schema: { type: "string" },
      render: (_args, value) => [{ type: "text", text: value }],
    },
    execute: (args, exec) => execute(args[key], exec),
  });
}

export async function apply(ctx, config) {
  const {
    home,
    revision,
    bank,
    domain,
    excludeTasks = [],
    searchEnabled = true,
    searchURL,
    workspaceDir = process.cwd(),
    pythonBin = "python3",
  } = config;
  const { resources: r } = await loadRevision(home, revision);
  const { runId, round, experiment } = config;
  const { retrievalMode, snapshot } = config;
  const offline = retrievalMode === "offline";
  const policy = {
    home,
    snapshot,
    bank: retrievalMode ? undefined : bank,
    domain,
    excludeTasks,
    searchURL,
    runId,
    round: snapshot ? undefined : round,
    experiment: snapshot ? undefined : experiment,
    sameRoundRecall: config.sameRoundRecall,
    recall: selectHistory({}, config.recall),
  };

  recordSessions(ctx, home, runId);
  const designerTools = ['cooperative_transport', 'energy_assembly', 'physical_marsi', 'physical_marsi_rm'].includes(domain)
    ? registerDesigner(ctx, workspaceDir, r, valueTool, domain) : null;
  if (r.tool.bashDescriptionOptional) {
    const configured = new WeakSet();
    ctx.on("agent/session-start", ({ agent }) => {
      if (!isRootAgent(agent) || configured.has(agent)) return;
      const native = agent.ctx.tools.get("bash", agent);
      if (!native || !native.parameters.required?.includes("description")) return;
      // The model may omit the display label. DSH still validates and executes the original command.
      const withLabel = (args) => args && typeof args === "object" && !Object.hasOwn(args, "description")
        ? { ...args, description: "Run repository command" } : args;
      const tool = {
        ...native,
        parameters: { ...native.parameters, required: native.parameters.required.filter(k => k !== "description") },
        execute: (args, exec) => native.execute(withLabel(args), exec),
      };
      for (const method of ["presentCall", "presentResult", "isConcurrencySafe"]) {
        if (native[method]) tool[method] = (args, ...rest) => native[method](withLabel(args), ...rest);
      }
      agent.ctx.tools.register(tool);
      configured.add(agent);
    });
  }

  const w = r.workflow;
  const current = (agent) => turnState(agent?.session?.events ?? [], w);
  const phaseFor = (agent) =>
    w && agent && isRootAgent(agent) ? w.phases[current(agent).phase] : undefined;

  const section = (secName, order, text) =>
    ctx.systemPrompt.section({ name: secName, order, text });

  // 1. Prompt (root agent constitution; spawn subagents receive their own clean persona)
  if (r.prompt) {
    section("resource:prompt", 35, ({ agent }) =>
      isRootAgent(agent) ? r.prompt : "",
    );
  }

  // 2. Skills
  const provider = "resources-" + revision.slice(0, 12);
  const skills = Object.entries(r.skill ?? {}).map(([skillName, s]) => ({
    name: skillName,
    description: s.description,
    invocation: { modelInvocable: true, userInvocable: true },
    source: "bundled",
    provider,
    rank: BUNDLED_SKILL_RANK,
    locator: skillName,
  }));
  if (skills.length) {
    ctx.skills.registerProvider(() => ({
      name: provider,
      list: async () => skills,
      get: async (candidate) => ({
        ...candidate,
        content: r.skill[candidate.locator].body,
      }),
    }));
  }

  // 3. Tools: lookups + isolated read-only Python diagnostics
  for (const [toolName, tool] of Object.entries(r.tool?.lookups ?? {})) {
    ctx.tools.register(
      valueTool(toolName, tool.description, "key", (key) => {
        if (!Object.hasOwn(tool.entries, key))
          throw new Error("Unknown key: " + key);
        return tool.entries[key];
      }),
    );
  }
  if (Object.keys(r.tool?.diagnostics ?? {}).length > 0) {
    registerDiagnostics(ctx, r.tool.diagnostics, {
      cwd: workspaceDir,
      pythonBin,
      sandbox: config.diagnosticSandbox,
    });
  }

  // 4. Subagents: declarative specialist roles (subagent_<role>)
  if (Object.keys(r.subagents ?? {}).length > 0) {
    registerSubagents(ctx, r.subagents);
  }

  // 5. Workflow phase section & unified tool guard (phase allowlist + monotonic preToolGuards)
  if (w) {
    section(
      "resource:phase",
      45,
      ({ agent }) => phaseFor(agent)?.instruction ?? "",
    );
  }
  if (w || r.hooks?.preToolGuards) {
    ctx.tools.guard((exec) => {
      const p = phaseFor(exec.agent);
      if (p?.allow && !p.allow.includes(exec.name)) {
        return "Tool unavailable during this phase. " + p.instruction;
      }
      const guard = r.hooks?.preToolGuards?.[exec.name];
      if (guard) {
        return evaluatePreToolGuard(guard, exec, { workspaceDir: config.diagnosticSandbox?.work ?? workspaceDir });
      }
      return undefined;
    });
  }

  // 6. System prompt assembly: filter phase tools (root only) and inject per-tool guidance
  ctx.on("system-prompt/assemble", async (_assembly, { agent }, next) => {
    const result = await next();
    const phase = phaseFor(agent);
    const tools = result.tools.filter(tool => (!designerTools || designerTools.has(tool.name)) &&
      (!phase?.allow || phase.allow.includes(tool.name)));
    const guidanceMap = r.tool?.guidance ?? {};
    const guidance = tools
      .filter((t) => Object.hasOwn(guidanceMap, t.name))
      .map((t) => t.name + ": " + guidanceMap[t.name])
      .join("\n");
    return {
      ...result,
      tools,
      sections: guidance
        ? [
            ...result.sections,
            { name: "resource:tool-guidance", text: guidance },
          ]
        : result.sections,
    };
  });

  // 7. Memory & Dual-Source Retrieval (governed by policy.retrieval)
  const hasHistory = !offline && hasPastRuns(policy);
  const hasMemory = Boolean(Object.keys(r.memory ?? {}).length || policy.bank || snapshot || hasHistory);
  // The dual treatment grants explicit top-3 external lookup even with a neutral H0.
  // Automated triggers retain the bundle's internal policy and cannot expand this grant.
  const explicitPolicy = retrievalMode === "dual" ? {
    ...r.policy,
    retrieval: { maxSnippetChars: 800, internalSuccessTopK: 3, internalFailureTopK: 2,
      externalTimeoutMs: 5000, ...r.policy?.retrieval, externalTopK: 3, externalTriggerMode: "explicit_only" },
  } : r.policy;
  if (hasMemory) {
    const { visibleNotes } = await import("./modules/memory.mjs");
    ctx.tools.register(
      valueTool(
        "res_memory",
        'List allowed note IDs with "*" or read one exact ID.',
        "id",
        async (id) => {
          if (id.startsWith("trace/")) {
            if (offline) throw Error("Trajectory retrieval is disabled");
            const [, run, session, seq, ...extra] = id.split("/");
            if (
              extra.length ||
              (session !== undefined && !/^\d+$/.test(seq ?? ""))
            )
              throw Error("Invalid trajectory reference");
            return Array.from(
              trajectory(policy, run, {
                closed: true,
                ...(session === undefined
                  ? {}
                  : { session: decodeURIComponent(session), seq: Number(seq) }),
              }),
              (row) => JSON.stringify(row),
            ).join("\n");
          }
          const notes = await visibleNotes(r.memory, policy);
          if (id === "*")
            return notes
              .map((n) => n.id)
              .concat(
                (hasHistory ? listRuns(policy, { closed: true }) : []).map(
                  (run) => "trace/" + run.id,
                ),
              )
              .sort()
              .join("\n");
          const note = notes.find((n) => n.id === id);
          if (!note) throw new Error("Unknown note ID");
          return note.text;
        },
      ),
    );
  }

  const retrieve =
    !offline && searchEnabled && (hasMemory || searchURL)
      ? (await import("./modules/search.mjs")).search
      : null;
  if (retrieve) {
    ctx.tools.register(
      defineTool({
        name: "res_search",
        description:
          "Search verified internal notes, pitfall failure trajectories, and external transfer hypotheses by keyword or trajectory filters. Filters narrow the configured recall scope.",
        parameters: {
          query: {
            type: "string",
            description:
              "Optional keyword query; omit when filtering for whole runs.",
          },
          round: { type: "integer", description: "Exact evolution round." },
          task_id: { type: "string", description: "Exact archived task ID." },
          harness: {
            type: "string",
            description: "Full archived harness revision digest.",
          },
          outcome: {
            type: "string",
            enum: outcomes,
            description: "External task grade or ungraded.",
          },
        },
        output: {
          schema: { type: "string" },
          render: (_args, value) => [{ type: "text", text: value }],
        },
        async execute({ query, round, task_id, harness, outcome }, exec) {
          const narrowed = {
            ...policy,
            recall: selectHistory(policy.recall, {
              round,
              task_id,
              harness,
              outcome,
            }),
          };
          if (!query?.trim() && !usesHistoryFilters(narrowed))
            throw Error("Supply a query or a trajectory filter");
          const state = exec.agent ? current(exec.agent) : { stagnantProbes: 0 };
          return JSON.stringify(
            await retrieve(r.memory, narrowed, query ?? "", {
              external: Boolean(searchURL),
              explicitCall: true,
              stagnantProbes: state.stagnantProbes,
              policyResource: explicitPolicy,
              signal: exec.signal,
            }),
          );
        },
      }),
    );
  }

  // 8. Trajectory Attribution Tool (8-part harness_module support)
  if (!retrievalMode && searchEnabled && hasHistory) {
    const { summarizeWithModel } = await import("./modules/induction.mjs");
    ctx.tools.register(
      defineTool({
        name: "summarize_trajectories",
        description:
          "Read LLM lessons from prior task, round, harness, and 8-part module groups. Use each relevant finding's trigger, action, and stop condition for the current goal. Cite supporting and conflicting events. Treat inferred rules as hypotheses unless verified.",
        parameters: {
          include_trajectories: {
            type: "boolean",
            description:
              "Include all underlying observations and run excerpts. Defaults to false.",
          },
          task_id: {
            type: "string",
            description: "Group by this task ID across rounds and revisions.",
          },
          round_id: {
            type: "integer",
            description: "Group by this round across tasks and revisions.",
          },
          harness_version: {
            type: "string",
            description: "Group by this full revision across tasks and rounds.",
          },
          harness_module: {
            type: "string",
            description:
              "Group by an 8-part module path or version ID (e.g., prompt, skill/name, tool/diagnostic/diag_name, workflow/phase/name, hooks/guard/tool, subagents/role, policy/pruning, or path@digest) with paired baseline comparison.",
          },
        },
        output: {
          schema: { type: "string" },
          render: (_args, value) => [{ type: "text", text: value }],
        },
        async execute({ include_trajectories, ...args }, exec) {
          if (!Object.values(args).some((v) => v !== undefined))
            throw Error(
              "Supply task_id, round_id, harness_version or harness_module",
            );
          const report = await summarizeWithModel(policy, args, exec.signal);
          if (include_trajectories) return JSON.stringify(report);
          const { groups } = report;
          return JSON.stringify({
            groups: groups.map((g) =>
              g.dimension === "harness_module"
                ? {
                    dimension: g.dimension,
                    value: g.value,
                    coverage: g.coverage,
                    outcomes: g.outcomes,
                    module: g.module,
                    activation: g.activation,
                    paired_summary: g.paired_summary,
                    flipped_tasks: g.flipped_tasks,
                    llm_summary: g.llm_summary,
                  }
                : {
                    dimension: g.dimension,
                    value: g.value,
                    coverage: g.coverage,
                    outcomes: g.outcomes,
                    llm_summary: g.llm_summary,
                  },
            ),
          });
        },
      }),
    );
  }

  // 9. Pre-step hook: unpruned trigger inspection -> replay-safe surface pruning -> pin/triggers/recall
  ctx.on("agent/pre-step", async ({ agent, messages, signal }, next) => {
    const decision = await next();
    if (decision.kind === "reject") return decision;
    if (messages.some((m) => m.source?.plugin === "resource-exhausted"))
      return { kind: "reject" };

    const root = isRootAgent(agent);
    const state = current(agent);
    const pendingTriggers =
      root && r.hooks?.postToolTriggers?.length
        ? collectPendingTriggers(
            r.hooks.postToolTriggers,
            agent?.session?.events ?? [],
          )
        : [];

    if (r.policy?.pruning?.enabled && agent?.session) {
      pruneSessionSurface(agent.session, r.policy.pruning, {
        tokenMeter: ctx.tokenMeter ?? ctx.get?.("tokenMeter"),
      });
    }

    if (!root) return decision;

    const direct = messages
      .filter((m) => m.source?.kind === "user")
      .map(textOf)
      .join("\n");
    const added = [];

    if (direct) {
      added.push(
        message("resource-pin", "Active resource revision " + revision),
      );
    }

    for (const trig of pendingTriggers) {
      let steerText = trig.steerMessage;
      if (trig.autoRecallQuery && retrieve) {
        try {
          const trigHits = await retrieve(
            r.memory,
            policy,
            trig.autoRecallQuery,
            {
              external: !retrievalMode && Boolean(searchURL),
              explicitCall: true,
              stagnantProbes: state.stagnantProbes,
              policyResource: r.policy,
              signal,
            },
          );
          if (trigHits.length > 0) {
            steerText += "\nTriggered recall hits: " + JSON.stringify(trigHits);
          }
        } catch {
          // Non-fatal if external search times out during trigger auto-recall
        }
      }
      added.push(message(trig.plugin, steerText));
    }

    const autoRecallAllowed = !r.policy?.retrieval || r.policy.retrieval.autoStepRecall;
    if (retrieve && autoRecallAllowed && (direct || state.lastError)) {
      const query = [direct || state.query, state.lastError]
        .filter(Boolean)
        .join("\n");
      const hits = await retrieve(r.memory, policy, query, {
        external: !retrievalMode && Boolean(searchURL),
        explicitCall: false,
        stagnantProbes: state.stagnantProbes,
        policyResource: r.policy,
        signal,
      });
      if (hits.length || state.lastError) {
        added.push(
          message(
            "resource-recall",
            "Retrieved reference notes for this step: " + JSON.stringify(hits),
          ),
        );
      }
    }

    return { ...decision, messages: [...decision.messages, ...added] };
  });

  // 10. Turn-stopping hook: workflow continuation first, then semantic stopGates (root agent only)
  if (w || r.hooks?.stopGates) {
    ctx.on("agent/turn-stopping", ({ agent }) => {
      if (!isRootAgent(agent)) return;
      if (w) {
        const state = current(agent);
        const p = w.phases[state.phase];
        if (!p.canStop) {
          const exhausted = state.retries >= w.maxContinuations;
          agent.steer(
            message(
              exhausted ? "resource-exhausted" : "resource-continuation",
              exhausted
                ? "Workflow continuation budget exhausted."
                : p.instruction,
            ),
          );
          return;
        }
      }
      if (r.hooks?.stopGates) {
        const gate = evaluateStopGate(
          r.hooks.stopGates,
          agent?.session?.events ?? [],
        );
        if (!gate.allow) {
          agent.steer(message("hook-stop-gate", gate.message));
        }
      }
    });
  }
}
