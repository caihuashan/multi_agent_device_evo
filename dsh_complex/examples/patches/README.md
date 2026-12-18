# Controlled Executor Model Patches and Clean H0 Seed Guide

This directory provides ready-to-use `--executor-patch` files for running controlled scale-gradient experiments across open-weight dense executors (`Qwen3.5-4B`, `Qwen3.5-9B`, `Qwen3.5-27B`) and closed-weight ceiling executors (`gpt-4.1`, `claude-sonnet-4.5`) with `dsh_complex` and `DualEvo`.

## 1. Hygiene Guarantees Built Into Every Patch

Every patch file in this folder enforces five experimental hygiene controls:

1. Disables `session-title-llm` (`disabled: true`), preventing extra background LLM calls per rollout.
2. Disables `agent-instructions` and `skill-filesystem` (`disabled: true`), preventing ambient `AGENTS.md`, `CLAUDE.md`, or host `.claude/skills` files from contaminating `H0`.
3. Disables native `tool-web` (`web_search`) and interactive/duplicate built-in orchestration surfaces (`plan-mode`, `tool-ralph`, `tool-goal`, `tool-jobs`, `tool-todo`, `tool-str-replace-editor`, `tool-workflow`, and unscoped `tool-subagent*`). This narrows the `H0` tool schema to clean workspace primitives (`bash`, `read`, `read_image`, `write`, `edit`, `glob`, `grep`, `skill`), while keeping the underlying `subagent` spawn/fork services active so `subagents.json` roles (`subagent_<role>`) work seamlessly once evolved.
4. Pins `maxTokens: 4096`, `reasoning: "off"`, and `reasoningEfforts: false` inside `@deepseek-ai/dsh-llm-pi-ai` to align the client output budget. These settings do not establish the serving model’s thinking mode or temperature. Record those values from the deployment configuration.
5. Separates local vLLM routes (`vllm-local` with placeholder `Authorization: Bearer local-vllm` header for keyless local servers) from `:4141` `copilot-api` routes (`copilot-proxy` reading `OPENAI_API_KEY` from the runtime environment after `source ~/copilot-api.env`, with zero `chat_template_kwargs` sent to `:4141`).

## 2. Recommended vLLM Launch Commands (Non-Thinking + Native Tool Calling)

Because `dsh_complex/cli.mjs` configures native structured tool calling (`mode: "native"`) and `@deepseek-ai/dsh-llm-pi-ai` does not forward per-request `chat_template_kwargs`, disable thinking and enable native tool parsing directly at the `vllm serve` layer:

```bash
# Example for Qwen/Qwen3.5-4B (swap model ID for 9B or 27B; adjust --tensor-parallel-size as needed)
vllm serve Qwen/Qwen3.5-4B \
  --host 127.0.0.1 \
  --port 8000 \
  --max-model-len 32768 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --generation-config vllm \
  --override-generation-config '{"temperature": 0.0}'
```

Notes:
- Passing `--override-generation-config '{"temperature": 0.0}'` pins greedy decoding (`temperature = 0.0`) at the vLLM server level for every rollout step.
- If your vLLM version uses `hermes` for Qwen3/Qwen3.5 tool calls, replace `--tool-call-parser qwen3_coder` with `--tool-call-parser hermes`.
- If your vLLM server runs on a different host or port, update `baseURL` inside the corresponding `vllm_qwen35_*_nothink.json` file.

## 3. Pairing With Clean 8-Part Seed (`examples/h0`) in `DualEvo`

`examples/h0` provides the domain-agnostic, zero-prior 8-component seed bundle:
- All 8 resource files (`prompt`, `skill`, `memory`, `tool`, `workflow`, `hooks`, `subagents`, `policy`) are present as valid non-null JSON structures so `DualEvo` unlocks the full 8-part edit space.
- `tool.json` sets `"bashDescriptionOptional": true` so `4B` and `9B` models are not rejected when omitting `bash.description`.
- `workflow.json` starts in a single unrestricted `solve` phase (`canStop: true`, no `allow` whitelist) so newly evolved `diag_*`, `res_*`, and `subagent_*` tools are immediately visible unless later phases tighten `allow`.
- `policy.json` sets `pruning.enabled: false`, `retrieval.autoStepRecall: false`, `retrieval.externalTopK: 0`, and `retrieval.externalTriggerMode: "never"` for a strictly unaugmented `H0` baseline.

Example launch command:

```bash
source ~/copilot-api.env
python3 -m dual_evo.cli evolve-dsh \
  --dsh-repo /path/to/dsh_complex \
  --seed-bundle /path/to/dsh_complex/examples/h0 \
  --executor-patch /path/to/dsh_complex/examples/patches/vllm_qwen35_4b_nothink.json \
  --executor-no-search \
  --dsh-tasks /path/to/tasks.json \
  --proposer-base-url http://127.0.0.1:4141/v1 \
  --proposer-model gpt-6.2-sol \
  --internal-memory-mode in_domain_full \
  --proposer-web-search dual \
  --output-dir runs/qwen35_4b_in_domain_dual
```

Use `--executor-retrieval-mode offline` (alias `--executor-no-search`) for a static-only executor. To enable frozen training retrieval use `internal` and supply `--executor-retrieval-snapshot`. To add explicit external top-3 queries use `dual` with the same snapshot and a separate `--executor-search-url`. The proposer has its own search settings.
