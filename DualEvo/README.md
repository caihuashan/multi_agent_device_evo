# DualEvo (`dual_evo`)

For the native DSH robot designer experiment, see [PhysicalMARSI](../PhysicalMARSI/README.md). DualEvo evolves the eight harness resources; the executor produces and tests robot designs.

**DualEvo** is a full-stream longitudinal Agent Harness optimization (`C0/C1`) and multi-round `C2/C3` knowledge & skill distillation engine built on top of **Lily** (`R = (P, M, S, U, F, W)`), designed specifically to exploit large `Train` splits across three diverse agentic benchmarks:

- **AppWorld**: `Train = 320` (`|D_pareto| = 60`, `|D_stream| = 260`) / `Val = 150` / `Test = 262`
- **SWE-Gym**: `Train = 240` (`|D_pareto| = 48`, `|D_stream| = 192`) / `Val = 100` / `Test = 160` (11 Python repositories)
- **DBBench**: `Train = 1,600` (`|D_pareto| = 96`, `|D_stream| = 1,504`) / `Val = 200` / `Test = 300`

---

## Single-incumbent stream-memory evolution

`dual-evo evolve --consolidation-mode stream_memory` activates the four-step loop. The CLI selects it by default for full-layer (`C0+C1`) LLM evolution. Select `merge` or `routed_pool` explicitly to run those experiments. The execution backend is Lily. The bank uses the independent DSH trajectory-induction module. Set `DSH_COMPLEX_REPO` if DSH is installed outside the sibling `harness_v/dsh_complex` layout. Node 24+ is required. By default induction uses the proposal model and endpoint. The DSH summary environment variables can select a separate model.

1. At each round run the entire training stream once with the incumbent bundle. Round 1 uses H0.
2. After grading, archive the stream sweep and induce cumulative LLM lessons grouped independently by task ID and mounted harness digest. Both successful and failed runs from the first sweep through the current one contribute. A digest can occur across multiple rounds. The bank lives under `stream_memory/`; identical group inputs reuse their cached lessons.
3. The proposal model first reads a row for every current success and failure, including its previous outcome if available, alongside cumulative task and harness lessons, Wiki topics and the incumbent’s change history. Large sweeps are reviewed in batches before a global selection. The model selects repair questions, representative failures and passing tasks to protect. It can defer questions. For each selected question it then reads the implicated failure evidence, concrete tool actions and observations, same-task historical successes when available, current passing contrasts, and the editable incumbent resources. It chooses one prompt, skill, tool-guidance or workflow change with local step citations, or abstains.
4. Validate and rank proposed deltas with the prescreener. Evaluate the shortlist on the disjoint Pareto gate. Select by mean instance score with lower token cost as the tie-breaker. Keep the incumbent if no candidate improves. The local trajectory memory bank stores every evaluated sweep. Proposal induction and the training Wiki consume only training stream records. A round with zero failures updates memory and retains its incumbent.

The `wiki` in each snapshot discovers decision topics across task Episodes within this experiment. Each cited finding can seed a clue. A lexical shortlist retrieves pending clues and earlier pages. The configured DSH summary model compares the evidence, names a shared decision, or leaves the clues pending. A page requires two distinct task IDs and remains a candidate. Each page stores its limits and links to its underlying clues, Episode IDs, and trace references. The proposer receives at most three pages associated with its direction’s task IDs.

Each `stream_memory/round_NN.json` contains the full planning overview, batch reviews, selected directions, group membership, findings and per-direction evidence packets. Comparison references of the form `trace/<run>/steps/<n>` point to the zero-based `parsed.steps` entry of the archived run. `trace/<run>/raw/<offset>` locates a segment of the compact JSON serialization of the archived Lily trajectory after credential redaction (offset in JavaScript string units). The round log records the bank path, failure coverage and selected base. Static DSH snapshots via `--dsh-summary` remain optional.

The full per-experiment trajectory bank is `<output_dir>/stream_memory/trajectories.sqlite` in stream-memory mode. It stores the complete archived JSON for H0, every evaluated candidate (including rejected candidates), and any final validation/test sweeps. `round_id` is the execution round, `harness_id` the executed bundle digest, and `candidate_id` the human-readable candidate label. Use any combination of filters; without `--full` the command returns one metadata row per run. A missing raw capture is visible as `has_raw=0` and the grader record is retained.

```bash
python3 -m dual_evo recall-trajectories --bank "$RUN/stream_memory/trajectories.sqlite" --phase pareto --round-id 0
python3 -m dual_evo recall-trajectories --bank "$RUN/stream_memory/trajectories.sqlite" --task-id "$TASK" --harness-id "$DIGEST" --outcome failure --full
python3 -m dual_evo import-trajectories --bank "$RUN/stream_memory/trajectories.sqlite" "$RUN"/trajectories/*.jsonl
```

## Native DSH execution

The `evolve-dsh` command uses the native DSH CLI for publishing, checkout, schema validation, execution, grade recording and revision diffs. Each candidate proposal identifies a failure mechanism and supplies its concrete native resource edit in the same model response. DualEvo prepares a round-wide training overview and bounded trace excerpts before generation, along with configured memory, Wiki and Web evidence. The direction is recorded alongside the applied edit and its local step citations. An eight-file dsh_complex bundle is required and prompt, skill, memory, tool, workflow, hooks, subagents and policy are all editable. Each valid candidate runs on the same D_pareto development split. The same score and token-cost promotion rule applies. A token tie-break requires measured usage on both sides.

```sh
python3 -m dual_evo evolve-dsh --executor-retrieval-mode offline --dsh-tasks tasks.json \
  --executor-patch model.yml --proposer-base-url http://localhost:4141/v1 \
  --rounds 2 --output-dir /path/to/new-experiment
```

To override the dsh_complex checkout, pass `--dsh-repo /path/to/dsh_complex`. The default seed is `examples/h0`. Use `--seed-bundle` to select a benchmark-specific seed. DualEvo still uses the task's expected answer or the configured grader for promotion.

Use `--executor-retrieval-mode offline` (alias `--executor-no-search`) for static bundle memory only. For `internal`, pass `--executor-retrieval-snapshot train.sqlite`. Create that file once from a completed training archive:

```sh
DSH_RESOURCE_HOME="$TRAIN_RUN/revisions" node "$DSH_COMPLEX_REPO/cli.mjs" freeze-retrieval train.sqlite --domain "$DOMAIN"
```

Only completed stream runs of that domain enter the snapshot. An optional `--bank TRAIN_BANK` includes notes from a designated training bank. For `dual`, pass the same snapshot and `--executor-search-url` pointing to the experiment’s external corpus. Explicit tool queries return up to three external hits. The report records the snapshot and executor patch SHA-256, selected model where available, and external hit, empty and error request counts. Supply `--executor-serving-metadata serving.json` to record operator-declared `checkpoint_revision`, `enable_thinking`, `temperature`, `context_window` and `external_corpus_id`. Omitted values are null. Omitting the retrieval mode preserves the existing round-scoped behavior. These modes control executor memory tools. The benchmark sandbox controls filesystem and network access for shell tools.

#### Native proposal evidence

C3 and C4 Wiki live in the matching `dsh_complex` checkout. Deploy the complete checkout including its `dsh_memory` Python package and `modules` directory. The bridge resolves an explicit checkout, `DSH_COMPLEX_REPO`, a sibling checkout or the development layout. Existing experiment output paths and the trajectory database schema are unchanged. Legacy imports in DualEvo forward to the DSH implementation.

DualEvo supplies model transport, selects proposal slots, applies the final input budget and C5 text, publishes edits and selects candidates. The memory backend produces the evidence and owns its archive, cutoffs and replay. Lily's independent native memory backend keeps its own protocol.

Native DualEvo uses five C3 dimensions in full memory modes. Each round snapshot stores them in `groups` and reports their counts in `memory_audit.c3_counts`.

| Dimension | Evidence | First available |
| --- | --- | --- |
| `task` | One training task across observed runs | Current stream sweep |
| `round` | All training tasks in the current round | Current stream sweep |
| `harness` | Training runs for a single revision | Current stream sweep |
| `stream_delta` | Promoted revision vs. its previous incumbent on shared training tasks | After the promoted revision runs on D_stream, before that round's proposals |
| `pareto_delta` | Each screened candidate vs. the round parent on the same development tasks, including rejected candidates | After the complete screen, for proposals starting next round |

Both deltas use one comparison routine and one analysis prompt. They record edits, observable activations, behavior changes, gains, regressions, stable successes and changed or unchanged failures. A changed failure means the normalized tool or verifier error signature differed. It counts as a failure. Missing tasks are counted separately. Removed modules use parent activations. A null activation or zero observed tasks means insufficient instrumentation. Changes to multiple modules are flagged as co-edits. Neither the module summaries nor the Wiki claim isolated causal effects.

Local audit files live in `stream_memory/stream_delta/round_NN.json` and `stream_memory/pareto_delta/round_NN.json`. The model receives up to eight anonymized before/after examples with tool names, status and relevant events. Development prompts, arguments, outputs, grader text and run IDs stay out of the analysis request. Invalid model evidence falls back to the computed statistics. C4 routes historical attempts by source-qualified delta ID, and the proposal pack keeps their source and dimension. Legacy `pareto_interventions` files remain readable if the new file is absent.

Use a separate test split for final evaluation. `--no-pareto-feedback` disables only `pareto_delta`. The three baseline arms share full C3, Pareto feedback, offline execution and no Structure or Web search. Use one output directory per arm.

| Native CLI or ScienceAgentBench runner | C3 | C4 (K1–K4 together) | General C5 |
| --- | --- | --- | --- |
| `--ablation C3` | On | Off | Off |
| `--ablation C3+C4` | On | On | Off |
| `--ablation C3+C4+C5` | On | On | On |

#### Fixed proposal retrieval

| Additional arm | Evidence before proposing | General C5 |
| --- | --- | --- |
| `C3+C4+R1` | Analogies from other domains' C4 training snapshots | Off |
| `C3+C4+R2` | Web questions about domain-neutral mechanisms | Off |
| `C3+C4+R3` | Web queries about specific public APIs or domain facts | Off |
| `C3+C4+R` | R1, R2 and R3 | Off |
| `C3+C4+R+C5` | R1, R2 and R3 | On |

Append the following flags to the native command above for all three routes.

```sh
--ablation C3+C4+R --retrieval-source "$FOREIGN_RUN/stream_memory/round_03.json" \
  --r1-kinds K1,K2,K3,K4 --retrieval-search-url "$SEARCH_URL"
```

R1 requires at least one explicit frozen snapshot. Repeat `--retrieval-source` for additional domains or set `DSH_RETRIEVAL_SOURCES` to a JSON array of absolute paths. Use a separate output directory and the same frozen sources across comparable runs. Only supply training snapshots that are disjoint from target evaluation tasks. Legacy Wiki-only snapshots lack the required C4 data.

R1 indexes K1 tasks, K2 executor behavior, K3 harness measurements and K4 intervention effects independently. Select a subset with `--r1-kinds K2,K3` or `DSH_R1_KINDS=K2,K3`. All four are enabled by default when R1 is active. The selection affects foreign evidence only. Each view ranks its own candidates and shares a 20-result review budget. Unused slots flow to other views. The reviewer may decline any result.

R2 and R3 require an explicit search service. They never automatically call the proposer or summary bridge for tool use. The analyzer still generates queries and verifies evidence using ordinary completions. The executor stays offline.

R2 generates generic method queries. R3 requires a public technology or format observed in the corresponding training examples and filters results for relevance. Either route may abstain. A gap can trigger up to three 3–5 word searches per route if earlier attempts yield no eligible new pages. Inspect `retrieval.gaps[problem_id].search_attempts` for per-query counts and `memory_audit.retrieval.duplicate_pages` for duplicate pages removed across both routes within a gap.

| Service | Additional arguments for R2/R3 |
|---|---|
| Independent HTTP JSON service | `--retrieval-search-url "$SEARCH_URL"` and optionally `--retrieval-search-key-env SEARCH_TOKEN` |
| Mwmbl public search | `--retrieval-search-provider mwmbl` (requires outbound access) |
| Dedicated Responses service with Web tools | `--retrieval-search-provider responses-web --retrieval-search-url "$BASE_URL" --retrieval-search-model "$SEARCH_MODEL" --retrieval-search-key-env SEARCH_TOKEN` |

The HTTP provider sends a GET request with query parameter `q` and expects `{"results":[{"url":"https://example.org/doc","title":"Reference","snippet":"Evidence"}]}`. The bearer token is optional. Set `DSH_RETRIEVAL_SEARCH_PROVIDER`, `DSH_RETRIEVAL_SEARCH_URL`, `DSH_RETRIEVAL_SEARCH_MODEL` and `DSH_RETRIEVAL_SEARCH_KEY_ENV` (or `DSH_RETRIEVAL_SEARCH_API_KEY`) for supervisors and workers. Supply the same endpoint and credentials on restart. Dedicated settings take precedence as a group over legacy explicit `DSH_WEB_SEARCH_*` or `--proposer-web-search-*` settings. Leave legacy routes disabled. Use separate output directories for new source kinds or services.

Inspect `epistemic_config.retrieval` for routes, R1 kinds and search endpoint fingerprint. Each round records `indexed_by_kind`, `recalled_by_kind` and `accepted_sources_by_kind` in `memory_audit.retrieval` when R1 is active. Counts after indexing are per problem and may include repeated sources. Each source's `source_kind` comes from the frozen card. A reviewer's `knowledge_type` describes its target use. The final evidence audit reports `visible_r1_sources`, `visible_retrieval_ids` and `fields.retrieved_knowledge` when cards were available. Retrieval is limited to one eighth of the proposal budget or 3,000 estimated tokens, whichever is smaller. Cards listed in `compacted_retrieval_ids` omit the mechanism explanation in this prompt only. All visible cards retain their complete limitations, applicability, verification and references. The snapshot retains all reviewed fields.

The same names work in `DSH_ABLATION` for supervised launches. The ScienceAgentBench runner restores the arm from its saved protocol. The native report records `epistemic_config.ablation`. Explicit conflicting flags are rejected. Without a preset, the existing low-level options remain available.

Native DSH sends `round_summary`, `problems`, and `global_lessons`. Each problem carries its selected training cases, available C3 task summaries and related Wiki analysis. A shared success appears once, with matching task IDs on other problems. Only displayed case steps can be cited. Full stream rows, the round overview and the intermediate direction inputs remain in the local archives. The final input is assembled after the parent resources and earlier candidates are known.

C4 lives in `dsh_complex/dsh_memory`. Its four views are task knowledge (K1), observed executor behavior (K2), harness capabilities and usage (K3), and paired intervention results (K4). The snapshot stores these under `c4.task/model/harness/intervention`. K4 separates D_stream and D_pareto and starts empty. Each proposal reads routed cards under `problems[].wiki` or `global_lessons.wiki` within the shared input budget. Inspect `visible_c4_ids` and `fields.wiki` in the request budget audit. Set `--c4-interpretation on` (default with C4) or `--c4-interpretation off` independently of the ablation arm. The environment equivalent is `DSH_C4_INTERPRETATION=on|off`. For a matched comparison use separate output directories and the same sources, seeds and budget.

- Both settings retain K1 synthesis and the measured K2–K4 evidence. With interpretation enabled, each selected card can carry an additional grounded hypothesis. The packer prioritizes one card per knowledge type and favors cards with complete interpretations, evidence and limits. Under pressure it first shortens earlier proposals, lower-ranked unannotated material and long traces. It can drop executor final answers and redundant summaries, then restores whole trace steps when space permits. The default proposal budget is 48,000 estimated tokens.
- The `grounded_evidence_v2` audit records `input_interpreted_c4_ids` and `input_retrieval_ids` after routing. Compare them with `dropped_interpreted_c4_ids` and `dropped_retrieval_ids` to identify packing losses. Empty inputs mean the packer received no cards of that kind. The subset `retrieval_over_cap_ids` missed the separate retrieval allowance. Other losses can occur when the total budget is too small to fit the parent resources, citable cases and selected cards. Saturated requests can retain different case details.
- Check `memory_audit.c4` for requested and interpreted counts, per-batch attempts, fallback and cache hits. Compare `visible_interpreted_c4_ids` with `visible_c4_ids` in the final evidence budget. These IDs describe what the proposer could read, not which explanation caused an edit.
- R1 can use the frozen source's validated K2–K4 hypotheses in structural indexing and review. Off also excludes these source annotations. Existing statistics-only training snapshots remain usable. The switch never activates a retrieval route.

With evolution Wiki on, the configured proposer (default `gpt-6.2-sol`) also analyzes up to 12 failures per batch with matched successes and up to 12 recent interventions. It can regroup symptoms, describe behavioral differences and interpret historical results. Hypotheses do not establish causality. Invalid or unassigned cases fall back to existing Wiki topics or observed symptoms. See `memory_audit.wiki_synthesis` for coverage and fallback counts. Wiki analysis incurs additional model calls. Switching Wiki off bypasses these calls. The domain-page compiler retains its independent review and counterexample checks.

The default `--proposals-per-round 6` reserves up to four focused windows, an alternative and a cross-problem comparison when multiple patterns exist. Spare slots use additional examples or other interventions on the same problem. A round without failures produces no proposals. The local ScienceAgentBench 9B runner accepts `DSH_PROPOSALS_PER_ROUND` and reuses the saved protocol limit when resuming.

The approximate proposal input budget includes system text, resources and earlier proposals. An explicit `--proposal-budget` takes precedence over `DSH_PROPOSAL_BUDGET`, which defaults to 48,000. Use `--proposal-budget 24000` to reproduce the previous budget. Each evaluated candidate records the local estimate and per-field counts under `evidence_budget`. Oversized fixed resources can exceed the soft budget. Invalid edits get up to two corrections before rejection.

#### Human proposal prompt (C5)

Native `evolve-dsh` defaults to C5 off. Use `--general-c5` for the [general instructions](dual_evo/general_c5.txt) or `--proposer-expert-prior my_prompt.txt` for your own UTF-8 text. DualEvo appends the text verbatim after a blank line to the joint proposal system message. Custom drivers can pass `expert_prior_path=GENERAL_C5_PATH` or their own file path to `StreamMemory`.

The run freezes the supplied text in `stream_memory/expert_prior.txt` and records its SHA-256 for reproducibility. Older v1 JSON checklists can still be read as prose. For an ablation, run both arms from the same code revision in separate output directories with identical evidence, retrieval settings and task budgets.

A complex proposal can edit a single object key while preserving siblings, for example `component: "tool"` with `path: ["diagnostics", "diag_schema"]` and its definition in `value`. It can include `enable_in_phases: {"inspect": ["diag_schema"]}` to make a newly defined tool available in an existing restricted phase. Both files are validated and published in one revision, then tested together on the gate. Only promoted revisions are used for the next stream sweep.

H0 and repeated incumbents add no new stream delta. Domain Wiki pages use only training evidence, with the current diff in `round_context.module_changes`. The trajectory database, recall filters and native DSH induction cache retain their existing identifiers, including `task_id`, `round_id` and `harness_id`.

The task manifest has a `domain` string and two nonempty arrays, `stream` and `pareto`, with disjoint task IDs. A task has `task_id`, `prompt`, an optional `group_key`, optional `files` (relative UTF-8 fixture paths mapped to text), and an `expected` final answer for exact matching. For another benchmark, pass a trusted executable via `--grader`: it receives JSON with `task`, `answer` and native `trajectory` on stdin, runs in the rollout workspace, and returns JSON with boolean `passed`, numeric `score` in [0,1] and string `summary`. Tasks execute in fresh working directories. A supplied model patch is applied in a fresh DSH home for each rollout. DSH archives share a revision store, with the stream and each gate sweep in separate experiment scopes.

`dualevo_report.json` records the H0 gate, round incumbents, proposals, citations, gate scores and selected revisions. `stream_memory/trajectories.sqlite` supports the same `recall-trajectories` command as above. A DSH `harness_id` is the 64-character native revision. Full records contain the native event export and parsed tool steps with native session and event sequence IDs. The `revisions/` directory can also be used as `DSH_RESOURCE_HOME` for native CLI inspection.

## Core Architecture

1. **Group-Disjoint Train Partitioning ($D_{\text{train}} = D_{\text{pareto}} \sqcup D_{\text{stream}}$)**:
   - Verifies `splits/manifest.json` SHA-256 digests and carves out a group-disjoint gate set $D_{\text{pareto}}$ via exact whole-group subset-sum DP (`group_disjoint_whole_group_pack`), retaining **100% of `Train` tasks** (`|D_pareto| + |D_stream| == |Train|`, zero discarded tasks) while strictly enforcing `pareto_groups ∩ stream_groups == ∅` (scenario-family disjoint on AppWorld, repository disjoint on SWE-Gym, schema/SQL-type group disjoint on DBBench).
2. **Per-Round Full-Stream Execution under Frozen Mounted Elite $\Phi^{(e-1)}$**:
   - In Round $e = 1, \dots, E$, DualEvo freezes and directly mounts $\Phi^{(e-1)}$ (the bundle promoted by Round $e-1$'s $D_{\text{pareto}}$ gate; $\Phi^{(0)}$ is the seed bundle) and concurrently executes **all** tasks in $D_{\text{stream}}$.
   - Because every task $x \in D_{\text{stream}}$ runs under the mounted base $\Phi^{(e-1)}$ each round, trajectories align longitudinally $(\tau^{(1)}(x), \dots, \tau^{(e)}(x))$ into `fail_to_pass`, `pass_to_fail`, `fail_to_fail`, and `pass_to_pass`.
3. **Cluster-Scoped `C0/C1` Evolution + `renderCallView` Prescreen + Pure Monotonic $D_{\text{pareto}}$ Holdout Gate**:
   - Aggregates all failed $D_{\text{stream}}$ runs into ranked `FailureCluster`s alongside `pass_to_fail` regression alerts.
   - Mutates `C0 = (P, U, S)`, `C1 = (F, W)`, or `C0+C1` candidates directly off the currently mounted base $\Phi^{(e-1)}$, prescreens them offline at zero container cost via Lily `POST /api/runs/:id/calls/:callId/view`, evaluates shortlisted candidates on the group-disjoint holdout $D_{\text{pareto}}$, and promotes $\Phi'$ to $\Phi^{(e)}$ via `MonotonicHoldoutGate` iff $\bar{\mu}(\Phi', D_{\text{pareto}}) > \bar{\mu}(\Phi^{(e-1)}, D_{\text{pareto}})$ (with strictly lower `mean_total_tokens` solely as an exact score tie-breaker; otherwise $\Phi^{(e)} = \Phi^{(e-1)}$). Post-hoc orthogonal `C0×C1` composition is provided via standalone `compose_c0_c1_bundles`.
4. **Lossless Full-Trajectory Archiving & Decoupled Post-Hoc `C2/C3` Replay (`TrajectoryArchiveStore` + `distill_from_trajectory_dir`)**:
   - **Self-Contained Trajectory Archive (`<output_dir>/trajectories/`)**: Every evaluation sweep (`round_XX_stream.jsonl`, `round_XX_pareto_*.jsonl`, `final_val_*.jsonl`, `final_test_*.jsonl`, plus `manifest.json`) losslessly persists each task's prompt/group metadata, full verifier stdout/stderr, parsed `StepDigest`/`AbstractOpTag` sequence, and complete raw Lily trajectory (`calls`, tool envelopes, messages, workflow state) independently of `LILY_HOME`.
   - **Post-Hoc Offline `C2/C3` Construction**: The main `C0/C1` evolution loop runs cleanly without inline C2/C3 coupling (`enable_inline_distillation=False` by default). After evolution completes, `python3 -m dual_evo distill --trajectories-dir <run_dir>/trajectories --output-dir <kb_dir>` (or `replay_longitudinal_tracker` / `distill_from_trajectory_dir`) replays all rounds completely offline with zero Lily or container overhead to construct/iterate on `C2/C3` databases (`skills_kb.{json,jsonl}`, `experience_bank.{json,jsonl}`, and `round_XX/` snapshots).

---

## Quick Start

```bash
# 1. Run all unit + real `lily serve` E2E tests across AppWorld, DBBench, and SWE-Gym
python3 -m unittest discover -s tests -v

# 2. Inspect exact group-disjoint splits on mounted real benchmark directories
python3 -m dual_evo inspect-splits --domain appworld --data-root ~/Documents/harness_benchmark/AppWorld
python3 -m dual_evo inspect-splits --domain swe_gym  --data-root ~/Documents/harness_benchmark/SWE-Gym
python3 -m dual_evo inspect-splits --domain dbbench  --data-root ~/Documents/harness_benchmark/DBBench

# 3. Run standalone multi-round DualEvo demo across all 3 benchmarks (spawns real `lily serve`)
python3 examples/demo_dualevo.py

# 4. Post-hoc offline C2/C3 database construction from archived trajectories (zero Lily/container calls)
python3 -m dual_evo distill --trajectories-dir <run_output_dir>/trajectories --output-dir <run_output_dir>/posthoc_kb

# 5. Run 5-variant ablation study (H_base, C0, C1, C0+C1, C0xC1_compose)
python3 deploy/protocol_v2/study_dualevo.py --mock-domain appworld --lily-repo ~/Documents/Lily
```

### AppWorld paired evolution from frozen H₀

Use the same frozen Lily bundle, split files, executor and proposal budget in both runs.
`C1-2` evolves the attached prompt, skills, tool guidance and workflow. `C1-4` evolves
those same components and ingests scored training-stream failures as episode memories.
Its sessions query BM25 and the external search provider at run start. They exclude
the current task from internal retrieval. Held-out searches contribute no entries to
the shared bank. A fresh output directory keeps each evolution independent.

```bash
for arm in C1-2 C1-4; do
  python3 -m dual_evo evolve --domain appworld --layer-mode "$arm" \
    --seed-bundle "$H0_BUNDLE" --lily-repo "$LILY_REPO" \
    --data-root "$APPWORLD_SPLITS" --appworld-root "$APPWORLD_ROOT" \
    --executor-model vllm/Qwen3.5-4B --executor-base-url "$EXECUTOR_URL" \
    --proposer-base-url "$PROPOSER_URL" --proposer-api-key "$PROPOSER_API_KEY" \
    --rounds 3 --proposals-per-round 4 --consolidation-mode routed_pool --rule-based-router \
    --appworld-max-turns 32 --appworld-timeout-ms 1800000 --runs-per-task 1 \
    --output-dir "$RUN_DIR/$arm" || break
done
```

Real C1-4 defaults to anonymous Mwmbl web search with one keyword query per task
start. The client caches repeated queries and spaces requests within one Lily
process. Custom HTTP JSON search services can be selected with
`--external-search-url` and optionally `--external-search-key-env`. For a Responses
web-search gateway, pass its full `/v1/responses` URL and `--external-search-model gpt-6.2-sol`.
Only source URLs, cited titles and available source snippets enter the executor context. For an existing
Lily server, configure its external provider before startup. Mock runs use internal
search for offline integration testing. The command above uses one trial per
validation and test task.

### AppWorld C0 trajectory contrasts

With an OpenAI-compatible proposer, AppWorld C0 pairs a failed D_stream rollout with a passing
one, preferring the same task in the previous round and otherwise a related task in the same
family with a common application API. The proposer receives the two task descriptions and
numbered excerpts from raw actions and observations. An edit needs a matching quote and
decision call from each trace. The edit appends a conditional instruction to the mounted parent.
Lily re-renders the parent and candidate on both calls. Missing evidence, a missing prompt delta,
or a changed message history or tool list cannot pass this screen. The render tests prompt
delivery. Its score is not an estimated task pass rate. A second model call checks each diagnosis
against both timelines, including earlier actions and later recovery. When the original AppWorld
training evaluation report is available, it also receives the named checks that passed and failed;
the test bodies and reference answers are excluded. If every edit is rejected,
the mounted parent carries forward.

Replay a saved C0 arm against its own historical parents with a Lily server that can read the
arm's archived runs and registry. Supply an empty/new output path (the path must not yet exist):

```sh
python -m dual_evo.replay_c0 --arm-dir "$ARM_DIR" --output-dir "$NEW_OUTPUT_DIR" \
  --proposer-base-url "$MODEL_BASE_URL" --model "$MODEL" --lily-url "$LILY_URL"
```

The replay writes candidate bundles and replay.json with the proposed prompt changes, step
references, render results, and skipped pairs. It never starts a benchmark episode.

## DSH trajectory evidence for the proposal model

Configure the DSH summary model and export one matching DSH training experiment and bank. Use the same benchmark task IDs and the same H0-based version chronology as the evolution run.

```bash
node ../dsh_complex/cli.mjs summarize \
  --experiment study --bank train > /tmp/dsh-study-train.json
```

Append `--dsh-summary /tmp/dsh-study-train.json` to the existing `dual-evo evolve` command. The LLM proposer loads this snapshot once at startup. For proposal round 1 it sees eligible H0 observations. At round N it can use DSH rounds 0 through N−1. Each direction sees its own stream tasks. AppWorld C0 uses the two tasks in the selected contrast. The option requires an LLM proposer, including in mock mode.

The input includes up to six sampled runs, favors same-task success/failure pairs, and includes goal and tool-result references. Rule and workflow counts are recomputed for the eligible runs before taking examples from task, round, and harness groups. The candidate evidence field `dsh_presented_runs` identifies the individual run samples shown for an LLM-refined candidate. AppWorld C0 also records these in its contrast audit and still requires grounded quotes from both local episodes. DSH references support proposal reasoning. DualEvo's normal candidate evaluation and promotion use its existing Lily backend.

The proposer receives DSH-generated semantic lessons in `llm_group_summaries`, including executable conditions, component hypotheses, counterexamples and validation tests. It selects one relevant group per available dimension. Every source run of a selected summary must belong to the training stream and predate the proposal round. To make a task summary available at an early round, export a training snapshot through that cutoff (for H0 use `--recall-round 0`). An aggregate containing held-out or future evidence cannot be partially redacted. Candidate evidence records the presented `dsh_summary_ids`. Legacy observation-only exports remain readable.

In stream-memory mode, set `DSH_CROSS_DOMAIN_INDEXES` to a JSON array of paths to frozen source
indexes produced by DSH's `wiki-index` command, for example `["/path/appworld-index.json"]`.
Use training-only source snapshots and canonical domain names. Each target failure direction queries
the indexes using its task Episode findings. The proposer receives up to three distinct source pages with
matched structural labels, target and source evidence, limits, and a transfer-hypothesis label. An
unset variable or an empty array runs the same-domain baseline.
