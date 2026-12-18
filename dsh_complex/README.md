# dsh_complex

Eight-part evolvable agent harness for the native DSH runtime and DualEvo.

## 8-Part Resource Bundle (`ai4med-dsh-resources/v1`)

Every content-addressed revision binds eight JSON components under SHA-256:

1. `prompt.json`: Root research constitution and domain safety invariants.
2. `skill.json`: Lazy-loaded procedural protocols (`skill/<name>`).
3. `memory.json`: Verified internal tactics and checklists (`memory/<id>`).
4. `tool.json`: Per-tool guidance (`tool/guidance/*`), static reference tables (`tool/lookup/res_*`), and isolated read-only Python data diagnostics (`tool/diagnostic/diag_*` running under `python3 -I -B` with `sys.addaudithook`).
5. `workflow.json`: Root phase state machine, phase tool allowlists, and `onSuccess` transitions (`workflow/config`, `workflow/phase/*`).
6. `hooks.json`: Pre-tool guards (`hooks/guard/*`), post-tool reflex triggers (`hooks/trigger/*`), and semantic stop gates (`hooks/stopGate`).
7. `subagents.json`: Declarative `spawn` and `fork` specialist roles (`subagents/<role>`) with restricted tool filters, depth caps (`maxDepth <= 2`), and JSON Schema structured outputs.
8. `policy.json`: Zero-LLM replay-safe context pruning (`policy/pruning`) and stagnation-aware split-slot internal/external retrieval budgets (`policy/retrieval`).

## C3 experience memory and C4 Wiki

The Python package `dsh_memory` and the Node reader in `modules/stream_memory.mjs` implement the full training-memory lifecycle. They work independently of DualEvo. Use Python 3.10+ and Node 24+ with the repository's Node dependencies. The Python package uses the standard library.

| Responsibility | Implementation |
| --- | --- |
| Archive and query full JSONL runs in SQLite | `dsh_memory/trajectory_bank.py` |
| Prefetch completed training tasks and induce `task`, `round`, `harness` | `dsh_memory/stream_prefetch.py`, `modules/follow_stream.mjs`, `modules/stream_memory.mjs`, `modules/induction.mjs` |
| Compare parent and child on matched tasks | `dsh_memory/interventions.py`, `dsh_memory/delta_analysis.py` |
| Compile multi-task domain pages and challenge them with counterexamples | `modules/wiki.mjs`, `modules/wiki_review.mjs` |
| Match controls, cluster failures, summarize past interventions and route evidence | `dsh_memory/wiki_synthesis.py`, `dsh_memory/proposal_wiki.py`, `dsh_memory/evidence.py` |
| Compile and retrieve K1–K4 together | `dsh_memory/knowledge.py`, `dsh_memory/profiles.py`, `dsh_memory/knowledge_synthesis.py` |
| Coordinate cutoffs, retrieval, audits, atomic snapshots and resume | `dsh_memory/stream.py` |

An application provides a config object with `base_url`, `api_key` and `model`, plus an `Analyzer(model, complete)` callback that accepts an instruction, a JSON-compatible payload and a token limit, and returns decoded JSON. The callback supports paired analysis, failure synthesis and optional interpretation of the measured C4 profiles. Node induction uses the summary configuration. The integration test in `test/test_stream_memory.py` demonstrates the interface with a local fixture.

1. Create `ExperienceMemory(output, config, analyzer=analyzer)`. Use `ingest` or `ingest_lines` to archive runs. The optional `prefetch` context overlaps induction with streaming.
2. Call `prepare(archive, incumbent, domain, limit)` after each completed training sweep. This makes `stream_delta` available for a promoted revision on its next training sweep. An unchanged incumbent creates no new comparison.
3. Pass the application's selected windows to `materialize(prepared, planning)`, then `commit(prepared, incumbent)`. A committed snapshot lives in the experiment's `stream_memory/round_NN.json`.
4. Call `record_screen(number, incumbent, evaluated)` after screening, including rejected candidates. `pareto_delta` is visible only from the next round. To resume, replay `resume(archive)` and `record_screen` in chronological order. Identical comparisons reuse existing interpretations.

The SQLite archive supports explicit audit queries across phases. Only training stream rows feed induction and domain pages. Development comparisons supply aggregate evidence to the proposal process. Test data is excluded. `DSH_EVOLUTION_WIKI=off` keeps C3 active. `DSH_PARETO_FEEDBACK=off` removes development evidence and preserves training comparisons.

### One internal C4 treatment

Use `internal_memory_mode="in_domain_full"` and set `evolution_wiki=True` or `False` for the entire treatment. Without an explicit argument, `DSH_EVOLUTION_WIKI=on` (default) or `off` selects the arm. Keep the Pareto feedback setting constant across arms. Use separate output directories. Set `executor_model` and `retrieval_mode` on the store so the profile describes the deployed executor. Missing executor metadata is marked `unreported`.

| Snapshot field | Evidence and interpretation |
| --- | --- |
| K1 `c4.task` | Cross-task domain pages with acceptance checks and counterexamples, plus current failure mechanisms and matched successful controls |
| K2 `c4.model` | Measured training behavior by harness revision and current problem, including repeated errors, later successful calls and final success |
| K3 `c4.harness` | Native contracts for the eight resources, installed state, tool access and observed usage history. Unknown activation stays null |
| K4 `c4.intervention` | Comparisons grouped by problem and population, retaining alternative edits, co-edits, activation, gains, regressions and paired token deltas. Empty until a matched comparison exists |

The `dsh.c4/v1` snapshot stores statistics and source references. The first training revision provides the baseline. Use `ExperienceMemory(..., c4_interpretation="on")` (default with C4) or `"off"`, or set `DSH_C4_INTERPRETATION`. K1 synthesis is independent. The first four K2 cards, all eight K3 components and up to six recent K4 cards are eligible. Each request covers at most four cards of the same kind with a 3,200-token output allowance. Two additional attempts at 6,400 tokens are available for malformed or incomplete replies. Transport retries belong to the client. Explicitly unsupported cards may be omitted.

Measurements and evidence references stay intact. Validated findings and transfer limits are stored under `interpretation` alongside `statistics` with status `hypothesis`. Batches are cached separately. Inspect `memory_audit.c4` for counts, failures and per-attempt diagnostics. Use a new output directory when changing the switch. R1 indexes each selected knowledge type and can use validated K2, K3 and K4 hypotheses when encoding and reviewing analogies. It tracks source card IDs, keeps source effects separate from target evidence and supports frozen snapshots without interpretations.

The proposer sees each selected card once in `global_lessons.wiki` or `problems[].wiki`. Card references are for audit. Proposal citations still require visible training steps. Turning C4 off skips compilation, interpretation and routing, while retaining C3 and its configured development feedback.

Domain retrieval ranks direct task matches first and can fill the remaining three-page budget with text matches. Text matches require two shared terms and TF-IDF cosine similarity of at least 0.16. They do not add the target to the page's supporting evidence.

Run `python3 -B -m unittest discover -s test` and `node --test test/*.test.mjs` from this directory.

## CLI Commands

```bash
node cli.mjs publish examples/h0
node cli.mjs publish LEGACY_5_PART_DIR --compat-v1
node cli.mjs checkout <REV> <NEW_DIR>
node cli.mjs diff <REV_A> <REV_B> [--modules]
node cli.mjs summarize --observations-only --harness-module "*"
node cli.mjs run examples/h0 -- "Inspect the task workspace"
node --test
```

## Fixed proposal retrieval

With C4 enabled, `ExperienceMemory` accepts `retrieval_routes=("R1", "R2", "R3")` and `retrieval_sources=[path_to_foreign_round]`. Default routes are empty. Use `internal_memory_mode="in_domain_full"` and `web_search_mode="none"` to avoid duplicate legacy retrieval. Include sources only with R1. All processing runs in `dsh_memory/retrieval` and `modules/retrieval_search.mjs`.

The store selects up to three unresolved problems from the current proposal windows. Repeated windows share the same evidence. The analyzer may abstain.

* R1 reads explicitly supplied `dsh.c4/v1` training snapshots. Each of K1, K2, K3 and K4 can independently supply an analogy. Choose source views with `r1_kinds=("K2", "K3")` or `DSH_R1_KINDS=K2,K3`. All are selected by default. K2 and K3 transfer aggregate measurements and may also supply context for K1 and K4 if selected. The source domain and identifiable overlapping task families are excluded. Numeric IDs alone are local to a domain. The caller must ensure disjoint evaluation data. Each problem takes one candidate per view at a time up to 20 overall. Source gains and regressions stay attached to the source population.
  * Each view encodes batches of up to eight cards. Malformed responses trigger recursive bisection down to individual cards. A malformed individual card gets one final retry with a constrained format. Transport and storage errors do not trigger bisection. Only complete, validated recoveries are cached as a group. Inspect `audit.r1_index_retries` for splits and retries and `audit.errors` for unresolved failures.
  * The `concept-tfidf/v2` ranker uses a fixed English concept vocabulary and binary TF-IDF vectors over abstract tags and descriptions. Each source view supplies its own document frequencies. The score combines 60% structural similarity and 40% cosine similarity. Each axis uses the higher Jaccard overlap of exact tags or normalized terms. Roles, goals, observations, operations, failures and acceptance carry weights of 5, 15, 15, 15, 25 and 25 percent respectively.
  * Candidates need a score of at least 0.05 and some same-axis evidence outside roles. Normally two axes and two distinct aligned terms must match. With three or more shared terms and cosine similarity of at least 0.16, one aligned axis can suffice. Inspect `shared`, `structure`, `cosine` and `score` in each R1 candidate. A review containing R1 candidates can retry a malformed reply once. Inspect `audit.r1_review_retries` for these attempts. Only reviewed hypotheses can enter proposals. Start a new output directory when changing the R1 ranker.
* R2 searches for general methods using the abstract relation and signature. R3 searches for concrete facts using public technical terms observed in the problem's training rows. It can abstain. Each route uses 3–5 English keywords per query. When no eligible new page remains, it can try up to two alternative phrases. A service error stops that route for the problem. The two routes share URL deduplication per problem, including tracking variants and localized documentation. Inspect `observed_terms` and `search_attempts` in the gap and `duplicate_pages` in the round audit. Set `retrieval_search=dict(provider="http-json", url=endpoint, key_env="SEARCH_TOKEN")` or `DSH_RETRIEVAL_SEARCH_URL` for a GET service accepting `q` and returning a `results` array with `url` and `snippet`. Use `DSH_RETRIEVAL_SEARCH_PROVIDER=mwmbl` for Mwmbl. For `responses-web`, specify the dedicated endpoint, model and optional key with `DSH_RETRIEVAL_SEARCH_URL`, `DSH_RETRIEVAL_SEARCH_MODEL`, and `DSH_RETRIEVAL_SEARCH_KEY_ENV`. The search subprocess receives no implicit model credentials. No fallback to the proposer is performed. Only the filtered query goes to the search provider. Query filtering is heuristic. Use an approved endpoint for sensitive workloads.
* A shared review checks source applicability against local evidence and controls. Only supplied IDs may be cited. URLs and measured effects are joined from the original results. Cards remain hypotheses in `problems[].retrieved_knowledge`. A failed route records a diagnostic and other routes can still supply evidence. An invalid review yields no cards for that problem.

The round stores `retrieval.config`, `retrieval.gaps`, `retrieval.problems` and `memory_audit.retrieval`. Input hashes key the local `retrieval_cache`. Source fingerprints and selected routes are checked on resume. No policy training, feedback scores, retrieval weight updates or writes to foreign snapshots occur. The snapshot keeps full reviewed fields. DualEvo reserves up to one eighth of the proposal budget for retrieval, capped at 3,000 estimated tokens. A card that exceeds the remaining share may omit its entire mechanism explanation. If it still cannot fit, the pack drops the card. Applicability, limitations, verification and source references stay intact on visible cards.

## Standalone Wiki web search

With Node.js 24+ and the package dependencies installed, configure the summary model with
`DSH_SUMMARY_BASE_URL`, `DSH_SUMMARY_MODEL`, and its API key if required.

```sh
node cli.mjs wiki-search round_01.json --mode dual
node cli.mjs wiki-search wiki.json --mode content --task-id example
node cli.mjs wiki-search decision.json --mode structure
```

Input can be a Wiki, a round snapshot, task summary groups, or a JSON object with a
`decision` field containing a decision description as an object. Content search uses related Wiki pages
or task findings. Structural search uses six-axis signatures. Results in `web_content_clues`
and `web_structural_patterns` carry source URLs and are marked as external hypotheses.
The default search provider uses a Responses endpoint with web search. Select a separate endpoint
with `--search-url` and `--search-model`, or use `--search-provider http-json|mwmbl`.
Set `DSH_WEB_SEARCH_API_KEY` for a separately authenticated search service.
