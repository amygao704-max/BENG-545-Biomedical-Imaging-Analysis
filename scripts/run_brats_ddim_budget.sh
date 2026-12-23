#!/bin/bash -l
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
stage=${1:?Expected infer, calibrate, or test-report}
run=${2:?Expected a run directory}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
if [[ "$stage" == infer ]]; then
    module load PyTorch/2.7.1-foss-2024a-CUDA-12.6.0 SciPy-bundle/2024.05-gfbf-2024a
    .venv-gpu/bin/python -B -u scripts/evaluate_brats_ddim_budget.py infer "$run" \
        --split "${3:?Expected the split}" --shard "${SLURM_ARRAY_TASK_ID:?}" \
        --shards "${4:?Expected the shard count}"
else
    module load SciPy-bundle/2024.05-gfbf-2024a
    python -B -u scripts/evaluate_brats_ddim_budget.py "$stage" "$run"
fi
