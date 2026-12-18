import { ModelCallError } from "./model_retry.mjs";
import { planWikiReviews } from "./wiki_review.mjs";
import { createHash, randomUUID } from "node:crypto";
import { mkdir, readFile, writeFile, link, rm } from "node:fs/promises";
import { join } from "node:path";
import { summaryConfig, requestSummary } from "./induction.mjs";

const clueFields = ["claim", "when_to_apply", "action", "stop_condition", "confidence"];
const pageFields = [
  "title",
  "problem_signature",
  "applicable_conditions",
  "observed_approaches",
  "acceptance_conditions",
  "limits",
];
const DEFAULT_CONCURRENCY = 4;

export const topicPrompt = `Maintain reusable topic pages from trajectory findings. Return strictly one JSON object:
{"topics":[{"title":"string","members":["input id"],"problem_signature":"observable situation","applicable_conditions":"when this topic applies","observed_approaches":"what trajectories tried and observed","acceptance_conditions":"checks before relying on it","limits":"failures, conflicts or scope limits"}],"pending":["input id"]}
Partition every input id across topics[].members and pending with no duplicates or omissions. Never invent IDs or facts. A topic must cover findings from at least two distinct task_id values; leave task-specific, single-task or weak findings in pending. Merge compatible findings into an existing compact_page by listing its id in members; split a compact_page only if you were given its member findings individually.
Review one candidate decision. Challenge it against counterexample_candidates, including cases from outside its group. These are read-only leads: never place their x-labels in members or pending. If a candidate genuinely contradicts or limits a page, explain how in limits and return its x-label in that page's counterexample_ids array. Otherwise use []. Keep all ordinary input cards accounted for. Preserve useful prior limits unless evidence changes them.`;

const id = (p, v) =>
  p + createHash("sha256").update(JSON.stringify(v)).digest("hex").slice(0, 16);
const clean = (s) => (typeof s === "string" && s.trim()) || "";
const unique = (xs) => [...new Set(xs)].sort();
const pick = (o, ks) => Object.fromEntries(ks.map((k) => [k, o[k]]));

const STOPWORDS = new Set([
  "the", "and", "for", "with", "that", "this", "from", "when", "into", "only",
  "must", "before", "after", "using", "used", "use", "have", "has", "had", "not",
  "are", "was", "were", "will", "can", "may", "should", "would", "could", "their",
  "there", "these", "those", "such", "than", "then", "them", "they", "what", "where",
  "which", "while", "each", "every", "both", "any", "all", "some", "more", "most",
  "other", "over", "under", "between", "through", "during", "without", "within",
  "task", "tasks", "run", "runs", "step", "steps", "call", "calls", "tool", "tools",
]);

function tokenize(text) {
  const latin = (String(text || "").toLowerCase().match(/[a-z][a-z0-9_]{2,}/g) ?? []).filter(
    (t) => !STOPWORDS.has(t),
  );
  for (const span of String(text).match(/[㐀-鿿]+/g) ?? [])
    for (let i = 0; i < Math.max(1, span.length - 1); i++) latin.push(span.slice(i, i + 2));
  return latin;
}

function clueText(clue) {
  return clueFields.filter(f => f !== "confidence").map((f) => clue[f] || "").join(" ");
}

function pageText(page, clues) {
  return [
    ...pageFields.map((f) => page[f] || ""),
    ...(page.members ?? []).map((cid) => (clues[cid] ? clueText(clues[cid]) : "")),
  ].join(" ");
}

function buildVectors(ids, clues, pages) {
  const docs = new Map();
  const df = new Map();
  for (const k of ids) {
    const raw = clues[k] ? clueText(clues[k]) : pageText(pages[k], clues);
    const tf = new Map();
    for (const tok of tokenize(raw)) tf.set(tok, (tf.get(tok) ?? 0) + 1);
    docs.set(k, tf);
    for (const tok of tf.keys()) df.set(tok, (df.get(tok) ?? 0) + 1);
  }
  const N = Math.max(1, ids.length);
  const vectors = new Map();
  for (const [k, tf] of docs) {
    const vec = new Map();
    let norm = 0;
    for (const [tok, count] of tf) {
      const w = (1 + Math.log(count)) * (Math.log((N + 1) / ((df.get(tok) ?? 0) + 1)) + 1);
      vec.set(tok, w);
      norm += w * w;
    }
    norm = Math.sqrt(norm) || 1;
    for (const [tok, w] of vec) vec.set(tok, w / norm);
    vectors.set(k, vec);
  }
  return vectors;
}

function cosine(a, b) {
  if (!a || !b || !a.size || !b.size) return 0;
  const [small, large] = a.size <= b.size ? [a, b] : [b, a];
  let dot = 0;
  for (const [tok, w] of small) {
    const v = large.get(tok);
    if (v !== undefined) dot += w * v;
  }
  return dot;
}

export function extractClues(groups = []) {
  const byId = new Map();
  for (const g of groups) {
    if (!["task", "task_id"].includes(g.dimension) || typeof g.value !== "string") continue;
    for (const f of g.llm_summary?.findings ?? []) {
      const evidence = unique((f.evidence ?? []).filter(clean));
      const body = pick(f, clueFields);
      if (!evidence.length || !clueFields.every((k) => clean(body[k]))) continue;
      const counterevidence = unique((f.counterevidence ?? []).filter(clean));
      const cid = id("clue_", [g.value, body, evidence, counterevidence]);
      byId.set(cid, {
        id: cid,
        task_id: g.value,
        ...body,
        evidence,
        counterevidence,
        outcomes: g.outcomes ?? {},
      });
    }
  }
  return [...byId.values()].sort((a, b) => a.id.localeCompare(b.id));
}

async function decide(prompt, cards, roundContext, challenges) {
  if (roundContext) prompt += "\nUse round_context to qualify the scope and limits of findings. Only the task cards supply topic members and independent evidence.";
  const labels = new Map(cards.map((c, i) => ["c" + (i + 1), c.id]));
  const items = cards.map((c, i) => ({ ...c, id: "c" + (i + 1) }));
  const answer = await requestSummary(summaryConfig(), prompt, { items, counterexample_candidates: challenges, round_context: roundContext });
  return { topics: answer.topics.map(t => ({ ...t, members: t.members.map(k => labels.get(k)) })),
    pending: answer.pending.map(k => labels.get(k)) };
}

function validate(answer, members, clues, challenges) {
  if (
    !answer ||
    !Array.isArray(answer.topics) ||
    !Array.isArray(answer.pending)
  )
    throw Error("Malformed Wiki judgment");
  const confirmed = page => {
    const labels = page.counterexample_ids ?? [];
    if (!Array.isArray(labels) || labels.some(label => !challenges.has(label)))
      throw Error("Unknown counterexample label");
    return [...new Set(labels.map(label => challenges.get(label)))];
  };
  const seen = new Set();
  const mark = (k) => {
    if (!members.has(k) || seen.has(k))
      throw Error("Invalid Wiki partition: " + k);
    seen.add(k);
  };
  for (const k of answer.pending) {
    mark(k);
    if (members.get(k).length > 1) throw Error("Compact page cannot be left pending");
  }
  const pages = answer.topics.map((t) => {
    if (!Array.isArray(t?.members) || !t.members.length)
      throw Error("Empty Wiki topic");
    for (const k of t.members) mark(k);
    const expanded = unique(t.members.flatMap((k) => members.get(k)));
    const tasks = unique(expanded.map((c) => clues[c].task_id));
    if (tasks.length < 2) throw Error("Single-task Wiki topic");
    const fields = Object.fromEntries(pageFields.map((f) => [f, clean(t[f])]));
    if (Object.values(fields).some((v) => !v))
      throw Error("Incomplete Wiki topic");
    const hasCounter = expanded.some(
      (c) => clues[c].counterevidence.length > 0,
    );
    const verified = expanded.every(
      (c) =>
        clues[c].confidence === "high" &&
        !clues[c].counterevidence.length &&
        (clues[c].outcomes.success ?? 0) > 0 &&
        !(clues[c].outcomes.failure ?? 0),
    );
    return {
      ...fields,
      counterexample_clues: confirmed(t),
      status: hasCounter || confirmed(t).length ? "contested" : verified ? "verified" : "hypothesis",
      members: expanded,
      task_ids: tasks,
    };
  });
  if (seen.size !== members.size) throw Error("Incomplete Wiki partition");
  return pages;
}

export async function compileWiki(
  groups,
  previous = { clues: {}, pages: {}, pending: [] },
  judge = decide,
  options = {},
  roundContext,
) {
  const windowSize = Math.max(
    1,
    options.concurrency ??
      (Number(
        process.env.AI4MED_DSH_WIKI_CONCURRENCY ??
          process.env.DSH_WIKI_CONCURRENCY,
      ) ||
        DEFAULT_CONCURRENCY),
  );
  const clues = { ...previous.clues };
  const pages = { ...previous.pages };
  const pending = new Set(previous.pending);
  const order = [];
  for (const clue of extractClues(groups)) {
    if (clues[clue.id]) continue;
    clues[clue.id] = clue;
    order.push(clue.id);
  }
  const base = { ...previous, schema: "episode-wiki/v1", clues, pages, pending: [...pending].sort() };
  const round = roundContext?.round_id ?? options.roundId;
  const previousRound = previous?.review_state?.round;
  const sameRound = round != null && previousRound != null && String(round) === String(previousRound);
  // Evidence arriving after its page was reviewed is eligible in the next explicit round.
  const late = previous?.review_state?.late ?? [];
  const eligible = !sameRound && round != null && previousRound != null ? unique([...order, ...late]) : order;
  if (!eligible.length) return base;
  const reviewed = new Set(sameRound ? previous.review_state.pages : []);
  const used = sameRound ? previous.review_state.count : 0;
  const budget = Number(options.reviewBudget ?? process.env.DSH_WIKI_REVIEW_BUDGET ?? 20);
  if (!Number.isSafeInteger(budget) || budget < 1) throw Error("Invalid Wiki review budget");
  const vectors = buildVectors([...Object.keys(pages), ...Object.keys(clues)], clues, pages);
  const schedule = planWikiReviews({ clues, pages, previous, added: eligible, vectors, cosine,
    limit: Math.max(0, budget - used), reviewed });
  const directory =
    judge === decide &&
    (process.env.AI4MED_DSH_WIKI_CHECKPOINT_DIR ??
      process.env.DSH_WIKI_CHECKPOINT_DIR);
  const config = directory ? summaryConfig() : undefined;

  async function evaluate(cards, members, challenges, labels) {
    const key = createHash("sha256")
      .update(
        JSON.stringify([
          config?.model,
          config?.cacheURL,
          topicPrompt,
          cards, challenges, [...labels],
          [...members],
          ...(roundContext ? [roundContext] : []),
        ]),
      )
      .digest("hex");
    if (directory) {
      try {
        const answer = JSON.parse(
          await readFile(join(directory, key + ".json"), "utf8"),
        );
        return { answer, drafts: validate(answer, members, clues, labels) };
      } catch (error) {
        if (error.code !== "ENOENT") throw error;
      }
    }
    let prompt = topicPrompt,
      answer,
      drafts;
    for (let attempt = 0; ; attempt++) {
      try {
        answer = await judge(prompt, cards, roundContext, challenges);
        drafts = validate(answer, members, clues, labels);
        break;
      } catch (error) {
        if (error instanceof ModelCallError || attempt >= 2) throw error;
        prompt =
          topicPrompt +
          "\nReturn a valid partition. Each input ID must occur exactly once. " +
          "Keep compact pages together and only group findings from at least two distinct tasks.";
      }
    }
    if (directory) {
      await mkdir(directory, { recursive: true });
      const path = join(directory, key + ".json");
      const tmp = path + "." + randomUUID() + ".tmp";
      try {
        await writeFile(tmp, JSON.stringify(answer), { mode: 0o600 });
        try {
          await link(tmp, path);
        } catch (error) {
          if (error.code !== "EEXIST") throw error;
          answer = JSON.parse(await readFile(path, "utf8"));
          drafts = validate(answer, members, clues, labels);
        }
      } finally {
        await rm(tmp, { force: true });
      }
    }
    return { answer, drafts };
  }

  async function review(plan) {
    const card = cid => ({ id: cid, ...pick(clues[cid], [...clueFields, "task_id", "evidence", "counterevidence"]) });
    const cards = plan.selected.map(card);
    const members = new Map(plan.selected.map(cid => [cid, [cid]]));
    if (plan.page) {
      const p = pages[plan.page];
      cards.push({ id: plan.page, kind: "compact_page", ...pick(p, pageFields), distinct_tasks: p.task_ids.length });
      members.set(plan.page, p.members);
    }
    const labels = new Map(plan.challenges.map((cid, i) => ["x" + (i + 1), cid]));
    const challenges = [...labels].map(([label, cid]) => ({ ...card(cid), id: label }));
    return evaluate(cards, members, challenges, labels);
  }
  const results = new Array(schedule.plans.length);
  let cursor = 0;
  await Promise.all(Array.from({ length: Math.min(windowSize, results.length) }, async () => {
    while (cursor < results.length) { const i = cursor++; results[i] = await review(schedule.plans[i]); }
  }));
  for (const [i, plan] of schedule.plans.entries()) {
    if (plan.page) reviewed.add(plan.page);
    for (const draft of results[i].drafts) {
      const prior = pages[plan.page];
      const inherits = prior && draft.members.includes(prior.members[0]);
      const key = inherits ? plan.page : id("topic_", draft.members);
      const gained = !inherits || draft.members.length > prior.members.length ||
        draft.counterexample_clues.some(k => !(prior.counterexample_clues ?? []).includes(k));
      if (gained) {
        draft.counterexample_clues = unique([...(inherits ? prior.counterexample_clues ?? [] : []), ...draft.counterexample_clues]);
        draft.counterexample_refs = unique(draft.counterexample_clues.flatMap(k =>
          clues[k].counterevidence.length ? clues[k].counterevidence : clues[k].evidence));
        if (draft.status === "verified" && draft.counterexample_clues.length) draft.status = "contested";
        pages[key] = draft;
      }
      reviewed.add(key);
      for (const cid of draft.members) schedule.pending.delete(cid);
    }
  }
  return { ...base, pages, pending: [...schedule.pending].sort(), deferred: [...schedule.deferred].sort(),
    review_state: { round: round ?? null, count: used + results.length, pages: [...reviewed].sort(),
      ...(sameRound && (late.length || schedule.postponed.size)
        ? { late: unique([...late, ...schedule.postponed]).sort() } : {}) } };
}

// Keep direct task evidence first. A new task can retrieve a page without becoming a member.
export function proposalPages(wiki, taskIds, query = "") {
  const targets = new Set(taskIds);
  const ids = Object.keys(wiki.pages);
  const queryId = "__query__";
  const vectors = query && ids.length ? buildVectors([...ids, queryId],
    { [queryId]: { claim: query }, ...wiki.clues }, wiki.pages) : null;
  function relevance(id) {
    if (!vectors) return 0;
    const q = vectors.get(queryId), page = vectors.get(id);
    if ([...q.keys()].filter(term => page.has(term)).length < 2) return 0;
    return cosine(q, page);
  }
  const ranked = Object.entries(wiki.pages)
    .map(([key, page]) => ({
      key,
      page,
      overlap: page.task_ids.filter((t) => targets.has(t)).length,
      score: relevance(key),
    }))
    .filter((p) => p.overlap || p.score >= 0.16)
    .sort((a, b) => b.overlap - a.overlap || b.score - a.score || a.key.localeCompare(b.key));
  return ranked.slice(0, 3).map(({ key, page, overlap }) => {
    const examples = page.members
      .map((cid) => wiki.clues[cid])
      .sort((a, b) => targets.has(b.task_id) - targets.has(a.task_id));
    const perTask = new Map();
    for (const c of examples)
      if (!perTask.has(c.task_id)) perTask.set(c.task_id, c.evidence[0]);
    return {
      topic_id: key,
      ...(overlap ? {} : { match: "tfidf" }),
      ...pick(page, pageFields),
      status: page.status,
      distinct_tasks: page.task_ids.length,
      example_refs: [...perTask.values()].slice(0, 3),
      counterevidence_refs: unique(
        [...(page.counterexample_refs ?? []), ...examples.flatMap((c) => c.counterevidence)],
      ).slice(0, 3),
    };
  });
}
