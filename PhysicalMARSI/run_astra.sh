#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
export MARSI_ASTRA_KEY="${MARSI_ASTRA_KEY:-local-4141}"
export DSH_PROPOSER_API_KEY="$MARSI_ASTRA_KEY"
export DSH_SUMMARY_API_KEY="$MARSI_ASTRA_KEY"
export DSH_SUMMARY_BASE_URL=http://127.0.0.1:4141/v1
export DSH_SUMMARY_MODEL=gpt-6.3-astra
export DSH_SUMMARY_API=responses
export PYTHONPATH="$root/DualEvo${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" -m dual_evo evolve-dsh \
  --dsh-repo "$root/dsh_complex" \
  --dsh-tasks "$root/PhysicalMARSI/designer/tasks.json" \
  --executor-patch "$root/dsh_complex/examples/patches/copilot_gpt63_astra.json" \
  --proposer-base-url "$DSH_SUMMARY_BASE_URL" --proposer-model "$DSH_SUMMARY_MODEL" \
  --proposer-expert-prior "$root/PhysicalMARSI/designer/prior.txt" \
  --no-pareto-feedback --proposer-web-search none --evolution-wiki \
  --rounds 1 --proposals-per-round 1 --timeout 900 \
  --output-dir "$root/PhysicalMARSI/runs/astra_$(date +%Y%m%d_%H%M%S)" "$@"
