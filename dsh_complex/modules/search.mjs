import { visibleNotes } from "./memory.mjs";
import { recordExternalRequest, searchHistory } from "./trajectories.mjs";
import { resolveRetrievalPlan } from "../lib/policy.mjs";

const tokens = (s) => [...new Set(s.toLowerCase().match(/[a-z0-9_]{2,}/g) ?? [])];

function rankNotes(notes, query, limit, maxSnippetChars) {
  if (limit <= 0) return [];
  const q = tokens(query);
  if (!q.length) return [];
  return notes
    .map((n) => {
      const words = new Set(tokens(n.id + " " + n.text));
      const overlap = q.filter((t) => words.has(t)).length;
      return (
        overlap && {
          id: n.id,
          source: n.source,
          role: "verified_internal",
          score: overlap / q.length,
          snippet: n.text.slice(0, maxSnippetChars),
        }
      );
    })
    .filter(Boolean)
    .sort((a, b) => b.score - a.score || a.id.localeCompare(b.id))
    .slice(0, limit);
}

async function fetchExternalHits(searchURL, query, policy, limit, maxSnippetChars, timeoutMs, signal) {
  if (!searchURL || !query.trim() || limit <= 0) return [];
  let hits;
  try {
    hits = await requestHits(searchURL, query, policy, limit, maxSnippetChars, timeoutMs, signal);
  } catch (error) {
    recordExternalRequest(policy, "error");
    throw error;
  }
  recordExternalRequest(policy, hits.length ? "hit" : "empty");
  return hits;
}

async function requestHits(searchURL, query, policy, limit, maxSnippetChars, timeoutMs, signal) {
  const url = new URL(searchURL);
  url.searchParams.set("limit", String(limit));
  url.searchParams.set("q", query);
  if (policy.domain) url.searchParams.set("domain", policy.domain);
  const signals = [AbortSignal.timeout(timeoutMs ?? 5000)];
  if (signal) signals.push(signal);
  const combinedSignal =
    typeof AbortSignal.any === "function"
      ? AbortSignal.any(signals)
      : signals[0];
  const res = await fetch(url, { signal: combinedSignal });
  if (!res.ok) throw new Error("External search HTTP " + res.status);
  const body = await res.json();
  if (!Array.isArray(body.results)) throw new Error("Invalid external search results");
  const blocked = new Set(policy.excludeTasks ?? []);
  return body.results
    .filter((r) => !(r.tasks ?? []).some((t) => blocked.has(t)))
    .slice(0, limit)
    .map((r, i) => ({
      id: String(r.id ?? "ext-" + i),
      source: "external",
      status: "transfer_hypothesis",
      score: Number(r.score ?? 0),
      snippet: String(r.snippet ?? r.text ?? "").slice(0, maxSnippetChars),
    }));
}

export async function search(
  bundleMemory,
  policy,
  query = "",
  {
    external = false,
    explicitCall = false,
    stagnantProbes = 0,
    policyResource = null,
    signal,
  } = {},
) {
  // Backward-compatible mode when policy.json has no retrieval section and caller did not supply policyResource
  if (!policyResource?.retrieval) {
    const maxSnippetChars = 400;
    const noteHits = rankNotes(
      await visibleNotes(bundleMemory, policy),
      query,
      5,
      maxSnippetChars,
    );
    const traceHits =
      query.trim() || Object.keys(policy.recall ?? {}).length
        ? searchHistory(policy, query, { limit: 5, maxSnippetChars })
        : [];
    const internal = [...noteHits, ...traceHits]
      .sort((a, b) => b.score - a.score || a.id.localeCompare(b.id))
      .slice(0, 5);
    if (!external || !policy.searchURL || !query.trim()) return internal;
    const extHits = await fetchExternalHits(
      policy.searchURL,
      query,
      policy,
      4,
      maxSnippetChars,
      5000,
      signal,
    );
    return [...internal, ...extHits];
  }

  // Policy-governed dual-source retrieval (split verified internal vs pitfall failures vs external transfer hypotheses)
  const plan = resolveRetrievalPlan(policyResource, {
    explicitCall: Boolean(explicitCall),
    stagnantProbes,
    hasSearchURL: Boolean(external && policy.searchURL),
  });
  if (!plan.enabled) return [];

  const maxSnippetChars = plan.maxSnippetChars;
  const requestedOutcomes = policy.recall?.outcome;
  const hasFilters = Object.keys(policy.recall ?? {}).length > 0;

  // If caller explicitly filtered by outcome (e.g., res_search({ outcome: "failure" })), respect exact filter
  if (Array.isArray(requestedOutcomes) && requestedOutcomes.length > 0) {
    const totalInternal = Math.max(
      1,
      plan.internalSuccessTopK + plan.internalFailureTopK,
    );
    const notes = requestedOutcomes.includes("success")
      ? rankNotes(
          await visibleNotes(bundleMemory, policy),
          query,
          plan.internalSuccessTopK,
          maxSnippetChars,
        )
      : [];
    const traces =
      query.trim() || hasFilters
        ? searchHistory(policy, query, {
            limit: totalInternal,
            maxSnippetChars,
          })
        : [];
    const internal = [...notes, ...traces]
      .sort((a, b) => b.score - a.score || a.id.localeCompare(b.id))
      .slice(0, totalInternal);
    if (!plan.allowExternal || !query.trim()) return internal;
    const extHits = await fetchExternalHits(
      policy.searchURL,
      query,
      policy,
      plan.externalTopK,
      maxSnippetChars,
      plan.externalTimeoutMs,
      signal,
    );
    return [...internal, ...extHits];
  }

  // Dedicated verified internal slots (bundle/bank notes + success/ungraded trajectories)
  const positiveHits = [];
  if (plan.internalSuccessTopK > 0) {
    const notes = rankNotes(
      await visibleNotes(bundleMemory, policy),
      query,
      plan.internalSuccessTopK,
      maxSnippetChars,
    );
    const positivePolicy = {
      ...policy,
      recall: { ...(policy.recall ?? {}), outcome: ["success", "ungraded"] },
    };
    const traces =
      query.trim() || hasFilters
        ? searchHistory(positivePolicy, query, {
            limit: plan.internalSuccessTopK,
            maxSnippetChars,
          }).map((h) => ({ ...h, role: "verified_internal" }))
        : [];
    positiveHits.push(
      ...[...notes, ...traces]
        .sort((a, b) => b.score - a.score || a.id.localeCompare(b.id))
        .slice(0, plan.internalSuccessTopK),
    );
  }

  // Dedicated failure pitfall slots so failed runs warn against dead-ends without crowding out verified wins
  const failureHits = [];
  if (plan.internalFailureTopK > 0 && (query.trim() || hasFilters)) {
    const failurePolicy = {
      ...policy,
      recall: { ...(policy.recall ?? {}), outcome: ["failure"] },
    };
    failureHits.push(
      ...searchHistory(failurePolicy, query, {
        limit: plan.internalFailureTopK,
        maxSnippetChars,
      }).map((h) => ({ ...h, role: "pitfall_warning" })),
    );
  }

  const combined = [...positiveHits, ...failureHits];
  if (!plan.allowExternal || !query.trim() || plan.externalTopK <= 0) {
    return combined;
  }

  const extHits = await fetchExternalHits(
    policy.searchURL,
    query,
    policy,
    plan.externalTopK,
    maxSnippetChars,
    plan.externalTimeoutMs,
    signal,
  );
  return [...combined, ...extHits];
}
