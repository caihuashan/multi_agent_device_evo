// Route new evidence first, then search the whole local clue index once per review.
function rank(query, ids, vectors, cosine) {
  return ids.map(id => ({ id, score: cosine(query, vectors.get(id)) }))
    .sort((a, b) => b.score - a.score || a.id.localeCompare(b.id));
}

function distinctTasksFirst(ids, clues) {
  const seen = new Set(), first = [], rest = [];
  for (const id of ids) {
    const task = clues[id].task_id;
    (seen.has(task) ? rest : first).push(id);
    seen.add(task);
  }
  return [...first, ...rest];
}

function errorSignal(clue) {
  if (clue.counterevidence?.length) return 2;
  const observed = clue.attempt_result ?? clue.claim ?? "";
  return /\b(fail(?:ed|ure)?|unverified|missing|omitted|incorrect|despite|instead|regression)\b|失败|遗漏|错误|反例/i.test(observed) ? 1 : 0;
}

export function planWikiReviews({ clues, pages, previous, added, vectors, cosine, limit, reviewed }) {
  const postponed = new Set();
  const plans = [], pending = new Set(previous?.pending);
  const deferred = new Set(previous?.deferred);
  const fresh = [...new Set([...added, ...deferred])].sort();
  const pageIds = Object.keys(pages).sort();
  // A page can paraphrase its sources. Compare against its title/body and a bounded
  // sample of the actual member findings when routing the next round.
  const pageExamples = new Map(pageIds.map(k => [k, distinctTasksFirst(pages[k].members, clues).slice(0, 5)]));
  const owners = new Map(), seeds = [];
  const existingEvidence = new Map(pageIds.map(id => [id, new Set(pages[id].members.flatMap(k =>
    [...clues[k].evidence, ...clues[k].counterevidence].map(ref => clues[k].task_id + "|" + ref)))]));
  for (const cid of fresh) {
    pending.add(cid);
    const vec = vectors.get(cid);
    const bestPage = pageIds.map(id => ({ id, score: Math.max(cosine(vec, vectors.get(id)),
      ...pageExamples.get(id).map(k => cosine(vec, vectors.get(k)))) }))
      .sort((a, b) => b.score - a.score || a.id.localeCompare(b.id))[0];
    let group;
    if (bestPage?.score >= 0.16) {
      const page = bestPage.id;
      const c = clues[cid], refs = [...c.evidence, ...c.counterevidence];
      if (refs.every(ref => existingEvidence.get(page).has(c.task_id + "|" + ref))) {
        deferred.delete(cid);
        continue;
      }
      if (reviewed.has(page)) { deferred.add(cid); postponed.add(cid); continue; }
      if (!owners.has(page)) owners.set(page, { anchor: page, page, added: [] });
      group = owners.get(page);
    } else {
      const nearest = rank(vec, seeds, vectors, cosine)[0];
      if (nearest?.score >= 0.19) group = owners.get(nearest.id);
      else {
        seeds.push(cid);
        group = { anchor: cid, added: [] };
        owners.set(cid, group);
      }
    }
    group.added.push(cid);
  }
  const freshSet = new Set(fresh);
  const newIds = new Set(added);
  const oldPending = [...pending].filter(k => !freshSet.has(k));
  const priority = group => new Set(group.added.map(k => clues[k].task_id)).size;
  const ranked = [...owners.values()].sort((a,b) => priority(b) - priority(a) || a.anchor.localeCompare(b.anchor));
  // Reserve opportunities for new decisions even when existing topics attract many hits.
  const updates = ranked.filter(g => g.page), newTopics = ranked.filter(g => !g.page);
  const ordered = [];
  for (let i = 0; i < Math.max(updates.length, newTopics.length); i++) {
    if (updates[i]) ordered.push(updates[i]);
    if (newTopics[i]) ordered.push(newTopics[i]);
  }
  const claimed = new Set();
  const all = Object.keys(clues);
  for (const group of ordered) {
    if (!group.added.some(k => newIds.has(k))) continue;
    const query = vectors.get(group.anchor);
    const prior = rank(query, oldPending.filter(k => !claimed.has(k)), vectors, cosine)
      .filter(x => x.score >= 0.16).slice(0, 3).map(x => x.id);
    const primary = rank(query, group.added, vectors, cosine).map(x => x.id);
    const candidates = distinctTasksFirst([...primary, ...prior], clues);
    const selected = candidates.slice(0, 9);
    const tasks = new Set(selected.map(k => clues[k].task_id));
    if (group.page) for (const t of pages[group.page].task_ids) tasks.add(t);
    if (tasks.size < 2) { for (const k of group.added) deferred.delete(k); continue; }
    for (const k of group.added) deferred.add(k);
    if (plans.length >= limit) {
      for (const k of group.added) if (newIds.has(k)) postponed.add(k);
      continue;
    }
    for (const k of selected) { claimed.add(k); deferred.delete(k); }
    const exclude = new Set([...selected, ...(pages[group.page]?.members ?? [])]);
    const probes = [query, ...selected.slice(0, 3).map(k => vectors.get(k))];
    const scored = all.filter(k => !exclude.has(k) && errorSignal(clues[k]))
      .map(id => ({ id, score: Math.max(...probes.map(probe => cosine(probe, vectors.get(id)))) }))
      .filter(row => row.score >= 0.10)
      .map(row => ({ ...row, score: row.score * (errorSignal(clues[row.id]) === 2 ? 1.5 : 1) }))
      .sort((a,b) => b.score - a.score || a.id.localeCompare(b.id));
    const challenges = distinctTasksFirst(scored.map(row => row.id), clues).slice(0, 3);
    plans.push({ page: group.page, selected, challenges });
  }
  return { plans, pending, deferred, postponed };
}
