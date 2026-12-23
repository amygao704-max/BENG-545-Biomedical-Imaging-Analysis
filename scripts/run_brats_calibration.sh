#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project directory}"
stage=${1:?expected prepare, calibration, select, test, or report}
run_dir=${2:?expected an evaluation run directory}
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
if [[ "$stage" == prepare ]]; then
    .venv/bin/python -u scripts/calibrate_brats.py prepare "$run_dir" "${@:3}"
elif [[ "$stage" == calibration || "$stage" == test ]]; then
    module load PyTorch/2.7.1-foss-2024a-CUDA-12.6.0
    .venv-gpu/bin/python -u scripts/calibrate_brats.py "$stage" "$run_dir" \
        --shard "${SLURM_ARRAY_TASK_ID:?}" --shards "${3:?expected shard count}"
else
    .venv/bin/python -u scripts/calibrate_brats.py "$stage" "$run_dir"
fi
