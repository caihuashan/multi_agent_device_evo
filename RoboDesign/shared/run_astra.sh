#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
task=$1
shift
case "$task" in
  cooperative_transport) timeout=900 ;;
  energy_assembly) timeout=1800 ;;
  *) echo "Unknown RoboDesign task: $task" >&2; exit 2 ;;
esac
designer="$root/RoboDesign/$task/designer"
export MARSI_ASTRA_KEY="${ROBODESIGN_ASTRA_KEY:-${MARSI_ASTRA_KEY:-local-4141}}"
export DSH_PROPOSER_API_KEY="$MARSI_ASTRA_KEY" DSH_SUMMARY_API_KEY="$MARSI_ASTRA_KEY"
export DSH_SUMMARY_BASE_URL=http://127.0.0.1:4141/v1 DSH_SUMMARY_MODEL=gpt-6.3-astra DSH_SUMMARY_API=responses
export PYTHONPATH="$root/DualEvo${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" -m dual_evo evolve-dsh \
  --dsh-repo "$root/dsh_complex" --dsh-tasks "$designer/tasks.json" \
  --executor-patch "$root/dsh_complex/examples/patches/copilot_gpt63_astra.json" \
  --proposer-base-url "$DSH_SUMMARY_BASE_URL" --proposer-model "$DSH_SUMMARY_MODEL" \
  --proposer-expert-prior "$designer/prior.txt" \
  --no-pareto-feedback --proposer-web-search none --evolution-wiki \
  --rounds 1 --proposals-per-round 1 --timeout "$timeout" \
  --output-dir "$root/experiments/$task/astra_$(date +%Y%m%d_%H%M%S)" "$@"
