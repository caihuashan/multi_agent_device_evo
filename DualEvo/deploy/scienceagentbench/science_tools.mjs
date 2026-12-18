import { open, readdir, realpath, stat, writeFile } from "node:fs/promises";
import { basename, resolve, sep } from "node:path";
import { defineTool } from "@deepseek-ai/dsh-tools";

export const name = "scienceagentbench-submission";
export const inject = ["tools"];

export async function apply(ctx, config) {
  const root = await realpath(config.dataset);
  let submitted = false;
  const allowed = new Set(["preview_file", "submit_program", "skill", "res_memory", "res_search"]);
  ctx.tools.guard(({ name }) => submitted ? "Submission is final. Finish the turn." : allowed.has(name) ? undefined : "Use preview_file for inputs. Submit the requested complete Python source using submit_program or in your final response.");
  ctx.on("system-prompt/assemble", async (_assembly, _agent, next) => {
    const result = await next();
    if (submitted) return { ...result, tools: [], sections: [...result.sections,
      { name: "benchmark:submitted", text: "The evaluator has accepted your final program. The task is closed. Respond with a brief acknowledgment and end the turn." }] };
    return { ...result, tools: result.tools.filter(t => allowed.has(t.name)) };
  });
  function tool(name, description, key, execute) {
    ctx.tools.register(defineTool({ name, description,
      parameters: { [key]: { type: "string", required: true, description: key } },
      output: { schema: { type: "string" }, render: (_args, value) => [{ type: "text", text: value }] },
      execute: args => execute(args[key]),
    }));
  }
  tool("preview_file", "List a dataset directory or read the beginning of an input file. Accepts the path from the question or a dataset-relative filename.", "filename", async filename => {
    const clean = filename.replace(/^(\.\/)+/, "");
    const prefix = "benchmark/datasets/" + basename(root);
    const relative = clean === prefix ? "." : clean.startsWith(prefix + "/") ? clean.slice(prefix.length + 1) : clean;
    const path = await realpath(resolve(root, relative));
    if (path !== root && !path.startsWith(root + sep)) throw Error("Outside this task's dataset.");
    const info = await stat(path);
    if (info.isDirectory()) return (await readdir(path)).slice(0, 250).join("\n");
    if (!info.isFile()) throw Error("Expected a dataset file.");
    const handle = await open(path, "r");
    try {
      const bytes = Buffer.alloc(6000);
      const {bytesRead} = await handle.read(bytes, 0, bytes.length, 0);
      return bytes.subarray(0, bytesRead).toString("utf8");
    } finally { await handle.close(); }
  });
  tool("submit_program", "Submit the final complete runnable Python source. This closes the task and the submission cannot be overwritten.", "source", async source => {
    if (!source.trim() || source.length > 150000) throw Error("Invalid program size.");
    await writeFile(config.submission, source, {mode: 0o600, flag: "wx"});
    submitted = true;
    return "Final submission accepted. Finish with a brief acknowledgment.";
  });
}
