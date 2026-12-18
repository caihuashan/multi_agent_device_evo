import { defineTool } from "@deepseek-ai/dsh-tools";
import { delegationDepthOf } from "@deepseek-ai/dsh-subagent";

export const MANDATORY_CHILD_DENY = ["submit_candidate", "submit_execution", "submit_program"];

// Intersects declared allow/deny lists against currently registered restrictable tools
// so tools.restrict() never fails on optional uninstalled tools while preserving child safety.
export function resolveChildToolFilter(rawFilter, restrictableNames) {
  const known =
    restrictableNames instanceof Set
      ? restrictableNames
      : new Set(restrictableNames ?? []);
  const rawDeny = new Set([
    ...(rawFilter?.deny ?? []),
    ...MANDATORY_CHILD_DENY,
  ]);
  const deny = [...rawDeny].filter((name) => known.has(name));

  if (rawFilter?.allow !== undefined) {
    const allow = rawFilter.allow.filter(
      (name) => known.has(name) && !rawDeny.has(name),
    );
    return {
      allow,
      ...(deny.length > 0 ? { deny } : {}),
    };
  }
  if (deny.length > 0) {
    return { deny };
  }
  return undefined;
}

export function registerSubagents(ctx, subagents = {}) {
  const disposers = [];
  for (const [roleId, sub] of Object.entries(subagents)) {
    const toolName = "subagent_" + roleId;
    disposers.push(
      ctx.tools.register(
        defineTool({
          name: toolName,
          description: sub.description,
          parameters: {
            task: {
              type: "string",
              required: true,
              description: `Focused sub-task prompt and context for specialist role '${roleId}'.`,
            },
          },
          output: {
            schema: { type: "string" },
            render: (_args, value) => [{ type: "text", text: value }],
          },
          async execute({ task }, exec) {
            const service = ctx.subagents ?? ctx.get?.("subagents");
            if (!service) {
              throw new Error(
                "ctx.subagents service is not mounted in this DSH profile",
              );
            }
            if (!exec.agent) {
              throw new Error(`${toolName} requires an active parent agent`);
            }
            const currentDepth = delegationDepthOf(exec.agent);
            if (currentDepth >= sub.maxDepth) {
              throw new Error(
                `Subagent depth limit (${sub.maxDepth}) exceeded at depth ${currentDepth} for ${toolName}`,
              );
            }
            const restrictable = ctx.tools.view(exec.agent).restrictableNames;
            const toolFilter = resolveChildToolFilter(
              sub.toolFilter,
              restrictable,
            );
            const run = await service.start(sub.mode, {
              label: toolName,
              prompt: [{ type: "text", text: task }],
              parent: exec.agent,
              signal: exec.signal,
              persona: sub.persona,
              maxDepth: sub.maxDepth,
              ...(toolFilter ? { toolFilter } : {}),
              ...(sub.outputSchema ? { outputSchema: sub.outputSchema } : {}),
            });
            try {
              const outcome = await run.result;
              if (outcome.structured !== undefined) {
                return JSON.stringify(outcome.structured);
              }
              return JSON.stringify({
                role: roleId,
                stopReason: outcome.stopReason,
                output: outcome.output,
              });
            } finally {
              await Promise.allSettled([run.dispose()]);
            }
          },
        }),
      ),
    );
  }
  return disposers;
}
