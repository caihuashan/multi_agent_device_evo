import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

const exec = promisify(execFile);
const cli = fileURLToPath(new URL("../cli.mjs", import.meta.url));
const signature = {
  roles: ["source_record"], goals: ["preserve_representation"], observations: ["format_mismatch"],
  operations: ["compare_values"], failures: ["lossy_conversion"], acceptance: ["verbatim_match"],
};
const decision = { claim: "A conversion changed the identifier.", when_to_apply: "Reading a string field",
  action: "Compare both representations.", stop_condition: "The values match exactly." };

test("wiki-search runs standalone in content, structure and dual modes", async t => {
  const dir = await mkdtemp(join(tmpdir(), "complex-web-"));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const queries = [], anchors = [], profileInputs = [];
  const server = createServer(async (req, res) => {
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    const body = JSON.parse(Buffer.concat(chunks));
    res.setHeader("Content-Type", "application/json");
    if (req.url === "/v1/responses") {
      const query = body.input.at(-1).content;
      queries.push(query);
      const layer = query.startsWith("software engineering") ? "structure" : "content";
      res.end(JSON.stringify({ results: [{ url: "https://example.test/" + layer,
        title: "Reference", snippet: "Compare the original characters." }] }));
      return;
    }
    const prompt = body.messages[0].content;
    const input = JSON.parse(body.messages[1].content);
    let reply;
    if (prompt.includes("Encode a decision")) {
      profileInputs.push(input);
      reply = signature;
    } else if (prompt.includes("technical documentation search query")) {
      anchors.push(input);
      reply = { query: "string representation conversion" };
    } else if (prompt.includes("technical clue")) {
      reply = { claim: "Conversion drops leading zeroes.", precondition: "Numeric conversion.",
        verification: "Compare the source characters.", source_urls: [input.hits[0].url] };
    } else if (prompt.includes("verification mechanism")) {
      reply = { mechanism: "Compare before conversion.", observable_trigger: "Representation changed.",
        closure_check: "Verify equality.", source_urls: [input.hits[0].url] };
    } else {
      res.writeHead(400).end();
      return;
    }
    res.end(JSON.stringify({ choices: [{ message: { content: JSON.stringify(reply) } }] }));
  });
  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  t.after(() => server.close());
  const env = { ...process.env, AI4MED_DSH_RESOURCE_HOME: dir,
    AI4MED_DSH_SUMMARY_BASE_URL: `http://127.0.0.1:${server.address().port}/v1`,
    AI4MED_DSH_SUMMARY_MODEL: "fixture", AI4MED_DSH_SUMMARY_API: "chat/completions" };
  const group = (value, claim) => ({ dimension: "task_id", value,
    llm_summary: { findings: [{ ...decision, claim, evidence: ["trace/" + value] }] } });
  const page = { title: "How should spelling be checked?", problem_signature: "Spelling mismatch",
    applicable_conditions: "Source text is available", task_ids: ["copy"], members: ["c"] };
  const wiki = { schema: "episode-wiki/v1", pages: { identity: page },
    clues: { c: { task_id: "copy", evidence: ["trace/copy"], counterevidence: [] } } };
  async function run(input, mode) {
    const file = join(dir, "input.json");
    await writeFile(file, JSON.stringify(input));
    const { stdout } = await exec(process.execPath, [cli, "wiki-search", file, "--mode", mode,
      "--search-provider", "responses-web", "--search-url", env.AI4MED_DSH_SUMMARY_BASE_URL, "--task-id", "copy"], { env });
    return JSON.parse(stdout);
  }
  const round = { wiki, groups: [group("other", "Unrelated finding."), group("copy", decision.claim)] };
  const both = await run(round, "dual");
  assert.equal(both.web_content_clues[0].anchor_kind, "wiki_page");
  assert.equal(anchors[0].problem_signature, page.problem_signature);
  assert.deepEqual(profileInputs, [decision]);
  assert.deepEqual(both.web_content_clues[0].source_urls, ["https://example.test/content"]);
  assert.deepEqual(both.web_structural_patterns[0].source_urls, ["https://example.test/structure"]);
  assert.deepEqual(both.web_structural_patterns[0].signature, signature);
  assert.equal(queries.length, 2);
  assert.ok(queries.some(q => q.includes("compare values") && q.includes("verbatim match")));
  assert.deepEqual(await run(round, "dual"), both);
  assert.equal(queries.length, 2);
  const content = await run({ groups: round.groups }, "content");
  assert.equal(content.web_content_clues[0].anchor_kind, "task_finding");
  assert.deepEqual(anchors.at(-1), decision);
  assert.deepEqual(content.web_structural_patterns, []);
  const structural = await run({ decision }, "structure");
  assert.deepEqual(structural.web_content_clues, []);
  assert.deepEqual(structural.web_structural_patterns, both.web_structural_patterns);
});
