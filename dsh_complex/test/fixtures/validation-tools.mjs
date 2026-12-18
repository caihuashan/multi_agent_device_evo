import { defineTool } from "@deepseek-ai/dsh-tools";

export const name = "fixture-validation-tools";
export const inject = ["tools"];

export function apply(ctx) {
  const parameters = {
    entrypoint: { type: "string", required: true },
    hypothesis: { type: "string", required: true },
  };
  const output = {
    schema: { type: "string" },
    render: (_args, value) => [{ type: "text", text: value }],
  };
  let probes = 0;
  ctx.tools.register(defineTool({
    name: "run_micro_probe", description: "Run the fixture validation.", parameters, output,
    execute() {
      probes++;
      if (probes === 1) return "L".repeat(6400) + '\nloss=NaN {"improved_over_incumbent": false}';
      return '{"result":"probe-confirmed","improved_over_incumbent":true}';
    },
  }));
  ctx.tools.register(defineTool({
    name: "submit_candidate", description: "Record a fixture submission.", parameters, output,
    execute: () => "submission-confirmed",
  }));
}
