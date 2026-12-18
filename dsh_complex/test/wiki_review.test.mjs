import test from "node:test";
import assert from "node:assert/strict";
import { compileWiki, proposalPages } from "../modules/wiki.mjs";

const find = (task, observation, counter = false, text = "cursor pagination") => ({
  dimension: "task_id", value: task, run_ids: [task],
  llm_summary: { id: task, findings: [{
    claim: observation, when_to_apply: text, action: text, stop_condition: text, confidence: "medium",
    evidence: ["trace/" + task], counterevidence: counter ? ["trace/" + task + "/1"] : [],
  }] },
});
const page = (cards, counters = []) => ({
  topics: [{ title: "Review", problem_signature: "gap", applicable_conditions: "scope", observed_approaches: "attempt", acceptance_conditions: "check", limits: "scope", members: cards.map(c => c.id), counterexample_ids: counters }], pending: [],
});

test("retrieves counterexamples across topic ownership and locks reviewed pages per round", async () => {
  const old = find("outside", "failed cursor pagination", true, "unrelated telemetry");
  const background = Array.from({ length: 36 }, (_, i) => find("noise" + i, "noise" + i, false, "noise" + i));
  const first = await compileWiki([old, ...background], undefined, () => assert.fail("singleton"), { roundId: 1 });
  // The counterexample already belongs to another page. It is only a reference in this review.
  const outside = first.pending.find(k => first.clues[k].task_id === "outside");
  const second = find("other", "calibrate", false, "unrelated telemetry");
  const otherWiki = await compileWiki([second], first, (_, cs) => page(cs), { roundId: 2 });
  const oldKey = Object.keys(otherWiki.pages)[0];
  const initialTopic = await compileWiki([find("a", "cursor pagination"), find("b", "cursor pagination")], undefined, (_, cs) => page(cs));
  const installed = { ...otherWiki, pages: { ...otherWiki.pages, ...initialTopic.pages },
    clues: { ...otherWiki.clues, ...initialTopic.clues } };
  // Keep this old topic distinct while testing archive-wide clue retrieval.
  const a = Array.from({length: 30}, (_, i) => find("p" + i, "cursor pagination"));
  let calls = 0;
  const changed = await compileWiki(a, installed, (_, cs, ctx, challenges) => {
    calls++;
    const hit = challenges.find(x => x.task_id === "outside");
    assert.ok(hit, "independently owned contrary finding should be visible");
    return page(cs, [hit.id]);
  }, { roundId: 3, reviewBudget: 1 });
  assert.equal(calls, 1);
  const [key, topic] = Object.entries(changed.pages).find(([k]) => k !== oldKey);
  assert.deepEqual(installed.pages[oldKey], changed.pages[oldKey]);
  assert.ok(topic.counterexample_clues.includes(outside));
  assert.ok(!topic.members.includes(outside));
  assert.ok(proposalPages(changed, topic.task_ids)[0].counterevidence_refs.includes("trace/outside/1"));
  const ids = [...Object.values(changed.pages).flatMap(p => p.members), ...changed.pending];
  assert.equal(ids.length, new Set(ids).size);
  assert.equal(ids.length, Object.keys(changed.clues).length);
  const noCall = () => assert.fail("already reviewed");
  const replay = await compileWiki(a, changed, noCall, { roundId: 3 });
  assert.deepEqual(replay, changed);
  const locked = await compileWiki([find("new", "cursor pagination")], replay, noCall, { roundId: "3" });
  assert.deepEqual(locked.pages[key], topic);
  assert.equal(locked.review_state.count, 1);
  let nextCalls = 0;
  const next = await compileWiki([], locked, (_, cs) => { nextCalls++; return page(cs); }, {roundId: 4});
  assert.equal(nextCalls, 1);
  assert.ok(next.pages[key].task_ids.length > topic.task_ids.length);
  assert.deepEqual(await compileWiki([], next, noCall, {roundId: 5}), next);
});

test("C3 task aliases and TF-IDF can retrieve pages for unseen tasks without changing membership", async () => {
  const inputs = ["a", "b"].map(t => ({ ...find(t, "cursor pagination"), dimension: "task" }));
  const wiki = await compileWiki(inputs, undefined, (_, cards) => page(cards));
  const original = JSON.stringify(wiki);
  assert.equal(proposalPages(wiki, ["z"]).length, 0);
  assert.equal(proposalPages(wiki, ["z"], "unrelated waveform telemetry").length, 0);
  const hit = proposalPages(wiki, ["z"], "cursor pagination").at(0);
  assert.equal(hit.match, "tfidf");
  assert.equal(hit.distinct_tasks, 2);
  assert.equal(JSON.stringify(wiki), original);
});
