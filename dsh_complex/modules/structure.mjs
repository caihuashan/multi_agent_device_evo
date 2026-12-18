import { ModelCallError } from "./model_retry.mjs";
import { createHash, randomUUID } from "node:crypto";
import { mkdir, readFile, writeFile, link, rm } from "node:fs/promises";
import { join } from "node:path";
import { summaryConfig, requestSummary } from "./induction.mjs";

const schema = "wiki-structure/v1";
const axes = [
  "roles",
  "goals",
  "observations",
  "operations",
  "failures",
  "acceptance",
];
const decisionFields = [
  "problem_signature",
  "applicable_conditions",
  "observed_approaches",
  "acceptance_conditions",
  "limits",
];
const MAX_BATCH_DECISIONS = 16;
const DEFAULT_CONCURRENCY = 6;

export const structurePrompt = `Encode a decision description as domain-neutral operational structure. Return strictly one JSON object:
{"roles":["abstract actor or artifact role"],"goals":["operational objective"],"observations":["observable state, mismatch, signal or boundary"],"operations":["verification, narrowing, transformation or recovery move"],"failures":["failure mode or hazard"],"acceptance":["check required before acting or stopping"]}
Rules: 1-5 lowercase underscore tags per array; 2-4 words per tag; describe control/verification structure only. Never include benchmark names, library/package/API names, file extensions, commands, paths, URLs, IDs or task numbers.`;

export const batchStructurePrompt = `Encode each decision description item as domain-neutral operational structure. Return strictly one JSON object:
{"items":[{"index":0,"roles":["abstract actor or artifact role"],"goals":["operational objective"],"observations":["observable state, mismatch, signal or boundary"],"operations":["verification, narrowing, transformation or recovery move"],"failures":["failure mode or hazard"],"acceptance":["check required before acting or stopping"]}]}
Rules: Return one entry per input item with its exact integer index. Use 1-5 lowercase underscore tags per array; 2-4 words per tag; describe control/verification structure only. Never include benchmark names, library/package/API names, file extensions, commands, paths, URLs, IDs or task numbers.`;

const banned =
  /(?:^|_)(?:appworld|swebench|swe_bench|tau_bench|webarena|biomni|medqa|pytest|unittest|git|bash|npm|node|python|django|flask|pandas|numpy|sqlite|json|yaml|http|url|api|cli|sdk)(?:_|$)|\d/;
const normalize = (s) =>
  String(s)
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_|_$/g, "");
const unique = (xs) => [...new Set(xs)].sort();

function domainId(value) {
  const id = normalize(value ?? "");
  if (!id) throw Error("Explicit domain is required for structural indexing and recall");
  return id;
}

export function families(taskIds = [], explicit = []) {
  const out = explicit.map(normalize).filter(Boolean);
  for (const raw of taskIds) {
    const id = String(raw).trim();
    const m =
      id.match(/^([A-Za-z0-9_.-]+?)(?:__\d+|-\d+|_\d+)$/) ||
      id.match(/^([A-Za-z]+)[-_][A-Za-z0-9]+$/);
    if (m && m[1].length >= 3) out.push(normalize(m[1]));
  }
  return unique(out);
}

function validate(sig) {
  if (!sig || typeof sig !== "object") throw Error("Malformed structural signature");
  const out = {};
  for (const axis of axes) {
    if (!Array.isArray(sig[axis])) throw Error("Missing structural axis: " + axis);
    const tags = unique(sig[axis].map(normalize).filter(Boolean));
    if (!tags.length || tags.length > 5)
      throw Error("Invalid tag count for " + axis);
    for (const tag of tags) {
      const words = tag.split("_");
      if (words.length < 2 || words.length > 4 || banned.test(tag))
        throw Error("Non-abstract structural tag: " + tag);
    }
    out[axis] = tags;
  }
  return out;
}

function decisionHash(decision, config) {
  return createHash("sha256")
    .update(
      JSON.stringify([
        schema,
        structurePrompt,
        config?.model,
        config?.cacheURL,
        decision,
      ]),
    )
    .digest("hex");
}

async function readSigCache(cacheDir, key) {
  if (!cacheDir) return undefined;
  try {
    return validate(JSON.parse(await readFile(join(cacheDir, key + ".json"), "utf8")));
  } catch (err) {
    if (err.code !== "ENOENT") throw err;
    return undefined;
  }
}

async function writeSigCache(cacheDir, key, sig) {
  if (!cacheDir) return;
  await mkdir(cacheDir, { recursive: true });
  const path = join(cacheDir, key + ".json");
  const tmp = path + "." + randomUUID() + ".tmp";
  try {
    await writeFile(tmp, JSON.stringify(sig), { mode: 0o600 });
    try {
      await link(tmp, path);
    } catch (err) {
      if (err.code !== "EEXIST") throw err;
    }
  } finally {
    await rm(tmp, { force: true });
  }
}

export async function profile(decision, options = {}) {
  const config = summaryConfig();
  const cacheDir =
    options.cacheDir ??
    process.env.AI4MED_DSH_STRUCTURE_CACHE_DIR ??
    process.env.DSH_STRUCTURE_CACHE_DIR;
  const key = decisionHash(decision, config);
  const cached = await readSigCache(cacheDir, key);
  if (cached) return cached;

  let prompt = structurePrompt;
  for (let attempt = 0; ; attempt++) {
    try {
      const sig = validate(await requestSummary(config, prompt, decision));
      await writeSigCache(cacheDir, key, sig);
      return sig;
    } catch (error) {
      if (error instanceof ModelCallError || attempt >= 2) throw error;
      prompt =
        structurePrompt +
        "\nValidation failed: " +
        error.message +
        ". Replace concrete names, tool names, single words and numbers with 2-4 word lowercase_underscore operational phrases.";
    }
  }
}

async function profileBatch(decisions, options = {}) {
  if (!decisions.length) return [];
  const config = summaryConfig();
  const cacheDir =
    options.cacheDir ??
    process.env.AI4MED_DSH_STRUCTURE_CACHE_DIR ??
    process.env.DSH_STRUCTURE_CACHE_DIR;
  const concurrency = Math.max(
    1,
    options.concurrency ??
      (Number(
        process.env.AI4MED_DSH_STRUCTURE_CONCURRENCY ??
          process.env.DSH_STRUCTURE_CONCURRENCY,
      ) ||
        DEFAULT_CONCURRENCY),
  );

  const results = new Array(decisions.length);
  const uncached = [];
  for (let i = 0; i < decisions.length; i++) {
    const key = decisionHash(decisions[i], config);
    const hit = await readSigCache(cacheDir, key);
    if (hit) results[i] = hit;
    else uncached.push({ idx: i, key, decision: decisions[i] });
  }
  if (!uncached.length) return results;

  const chunks = [];
  for (let i = 0; i < uncached.length; i += MAX_BATCH_DECISIONS) {
    chunks.push(uncached.slice(i, i + MAX_BATCH_DECISIONS));
  }

  async function runChunk(chunk) {
    if (chunk.length === 1) {
      const item = chunk[0];
      results[item.idx] = await profile(item.decision, { cacheDir });
      return;
    }
    const payload = {
      items: chunk.map((c, pos) => ({ index: pos, ...c.decision })),
    };
    try {
      const ans = await requestSummary(config, batchStructurePrompt, payload);
      if (!ans || !Array.isArray(ans.items))
        throw Error("Malformed batch structure response");
      const byPos = new Map();
      for (const raw of ans.items) {
        if (typeof raw?.index === "number") byPos.set(raw.index, raw);
      }
      const fallback = [];
      for (let pos = 0; pos < chunk.length; pos++) {
        const target = chunk[pos];
        try {
          const sig = validate(byPos.get(pos));
          results[target.idx] = sig;
          await writeSigCache(cacheDir, target.key, sig);
        } catch {
          fallback.push(target);
        }
      }
      for (const target of fallback) {
        results[target.idx] = await profile(target.decision, { cacheDir });
      }
    } catch (err) {
      if (err instanceof ModelCallError) throw err;
      for (const target of chunk) {
        results[target.idx] = await profile(target.decision, { cacheDir });
      }
    }
  }

  let cursor = 0;
  const workers = Array.from(
    { length: Math.min(concurrency, chunks.length) },
    async () => {
      while (cursor < chunks.length) {
        const c = chunks[cursor++];
        await runChunk(c);
      }
    },
  );
  await Promise.all(workers);
  return results;
}

function decisionSame(a, b) {
  return decisionFields.every((f) => (a?.[f] ?? "") === (b?.[f] ?? ""));
}

export async function buildIndex(snapshot, explicitDomain, encode = profile, opts = {}) {
  const wiki = snapshot?.wiki ?? snapshot;
  if (wiki?.schema !== "episode-wiki/v1" || typeof wiki.pages !== "object")
    throw Error("Expected an episode-wiki/v1 snapshot");
  const domain = domainId(explicitDomain ?? wiki.domain ?? snapshot?.domain);

  const prevByTopic = new Map();
  if (
    opts.previousIndex?.schema === schema &&
    Array.isArray(opts.previousIndex.entries)
  ) {
    for (const prev of opts.previousIndex.entries) {
      if (prev?.topic_id && prev?.signature) prevByTopic.set(prev.topic_id, prev);
    }
  }

  const sortedPages = Object.entries(wiki.pages)
    .filter(([, p]) => p.status === "verified" && p.task_ids?.length >= 2)
    .sort((a, b) => a[0].localeCompare(b[0]));

  const prepared = sortedPages.map(([topic_id, page]) => {
    const decision = Object.fromEntries(
      decisionFields.map((f) => [f, page[f] ?? ""]),
    );
    const clues = (page.members ?? [])
      .map((id) => wiki.clues?.[id])
      .filter(Boolean);
    return {
      topic_id,
      page,
      decision,
      task_ids: unique(page.task_ids),
      families: families(page.task_ids, page.group_keys ?? opts.group_keys),
      title: page.title,
      example_refs: unique(clues.flatMap((c) => c.evidence ?? [])).slice(0, 3),
      counterevidence_refs: unique(
        [...(page.counterexample_refs ?? []), ...clues.flatMap((c) => c.counterevidence ?? [])],
      ).slice(0, 3),
    };
  });

  const encodedSignatures = new Array(prepared.length);
  const missingIndices = [];

  for (let i = 0; i < prepared.length; i++) {
    const prev = prevByTopic.get(prepared[i].topic_id);
    if (prev && decisionSame(prev, prepared[i].decision)) {
      try {
        encodedSignatures[i] = validate(prev.signature);
        continue;
      } catch {
        // Re-encode if previous signature failed validation
      }
    }
    missingIndices.push(i);
  }

  if (missingIndices.length) {
    if (encode === profile) {
      const batchSigs = await profileBatch(
        missingIndices.map((i) => prepared[i].decision),
        opts,
      );
      for (let k = 0; k < missingIndices.length; k++) {
        encodedSignatures[missingIndices[k]] = batchSigs[k];
      }
    } else {
      const concurrency = Math.max(1, opts.concurrency ?? DEFAULT_CONCURRENCY);
      let cursor = 0;
      const workers = Array.from(
        { length: Math.min(concurrency, missingIndices.length) },
        async () => {
          while (cursor < missingIndices.length) {
            const pos = cursor++;
            const idx = missingIndices[pos];
            encodedSignatures[idx] = validate(
              await encode(prepared[idx].decision),
            );
          }
        },
      );
      await Promise.all(workers);
    }
  }

  const entries = prepared.map((item, idx) => ({
    topic_id: item.topic_id,
    task_ids: item.task_ids,
    families: item.families,
    signature: encodedSignatures[idx],
    title: item.title,
    ...item.decision,
    example_refs: item.example_refs,
    counterevidence_refs: item.counterevidence_refs,
  }));

  return {
    schema,
    domain,
    usage: wiki.usage ?? snapshot.usage ?? "unspecified",
    entries,
  };
}

export function rankStructural(query, indexes, { domain, task_ids, group_keys = [] }) {
  domain = domainId(domain);
  if (
    !Array.isArray(task_ids) ||
    !task_ids.length ||
    !task_ids.every((id) => typeof id === "string" && id.trim())
  )
    throw Error("Cross-domain recall requires target task IDs");
  query = validate(query);
  const excluded = new Set(families(task_ids, group_keys));
  const ids = new Set(task_ids.map(normalize));
  const hits = [];
  for (const index of indexes) {
    if (index.schema !== schema || !Array.isArray(index.entries))
      throw Error("Expected a structural Wiki index");
    const source_domain = domainId(index.domain);
    if (source_domain === domain) continue;
    for (const entry of index.entries) {
      if (
        entry.task_ids.some((t) => ids.has(normalize(t))) ||
        entry.families.some((f) => excluded.has(normalize(f)))
      )
        continue;
      const signature = validate(entry.signature);
      const matched = {};
      let total = 0;
      for (const axis of axes) {
        const shared = query[axis].filter((t) => signature[axis].includes(t));
        if (!shared.length) continue;
        matched[axis] = shared;
        total += shared.length / new Set([...query[axis], ...signature[axis]]).size;
      }
      if (
        !matched.observations ||
        !matched.acceptance ||
        !(matched.goals || matched.roles)
      )
        continue;
      hits.push({
        source_domain,
        topic_id: entry.topic_id,
        status: "transfer_hypothesis",
        score: total / axes.length,
        matched,
        title: entry.title,
        source_approaches: entry.observed_approaches,
        source_check: entry.acceptance_conditions,
        limits: entry.limits,
        example_refs: entry.example_refs,
        counterevidence_refs: entry.counterevidence_refs,
      });
    }
  }
  return bestHits(hits);
}

export function bestHits(hits) {
  const seen = new Set(),
    result = [];
  for (const h of hits.sort(
    (a, b) =>
      b.score - a.score ||
      a.source_domain.localeCompare(b.source_domain) ||
      a.topic_id.localeCompare(b.topic_id),
  )) {
    const key = JSON.stringify([h.source_domain, h.topic_id]);
    if (seen.has(key)) continue;
    seen.add(key);
    result.push(h);
    if (result.length === 3) break;
  }
  return result;
}
