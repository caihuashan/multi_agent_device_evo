#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
export MUJOCO_GL=${MUJOCO_GL:-egl}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec bash "$here/../shared/run_astra.sh" energy_assembly "$@"
