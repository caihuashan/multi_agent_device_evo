// Single-query bridge for proposal retrieval. No raw trajectories or credentials in argv.
import { readFileSync } from "node:fs";
import { executeWebSearch, sanitizeContentQuery, webSearchConfig } from "./web_evidence.mjs";

const { route, query, domain, taskIds } = JSON.parse(readFileSync(0, "utf8"));
if (!["R2", "R3"].includes(route)) throw Error("Invalid retrieval route");
const clean = sanitizeContentQuery(query, { domain, taskIds });
if (!clean || query !== clean) {
  process.stdout.write(JSON.stringify({ rejected: true, hits: [] }));
} else {
  // Proposal retrieval must never inherit the summary endpoint or its API key.
  const { DSH_WEB_SEARCH_URL: url, DSH_WEB_SEARCH_MODEL: model, DSH_WEB_SEARCH_PROVIDER: provider } = process.env;
  if (!provider || (provider !== "mwmbl" && !url)) throw Error("Missing independent search service");
  const config = webSearchConfig({
    mode: route === "R2" ? "structure" : "content",
    provider, summaryConfig: { url, model }, searchKey: process.env.DSH_WEB_SEARCH_API_KEY ?? "",
  });
  const { hits } = await executeWebSearch(config, clean, AbortSignal.timeout(30000));
  process.stdout.write(JSON.stringify({ hits: hits.slice(0, 5) }));
}
