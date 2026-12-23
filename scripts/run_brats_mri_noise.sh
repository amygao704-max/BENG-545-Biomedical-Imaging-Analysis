#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project directory}"
stage=${1:?expected infer or report}
run_dir=${2:?expected a noise evaluation run directory}
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

case "$stage" in
    infer)
        module load PyTorch/2.7.1-foss-2024a-CUDA-12.6.0
        .venv-gpu/bin/python -u scripts/evaluate_brats_mri_noise.py infer "$run_dir" \
            --shard "${SLURM_ARRAY_TASK_ID:?}" --shards "${3:?expected shard count}"
        ;;
    report)
        module load matplotlib/3.9.2-gfbf-2024a
        export MPLCONFIGDIR="$run_dir/.matplotlib"
        mkdir -p "$MPLCONFIGDIR"
        python -u scripts/evaluate_brats_mri_noise.py report "$run_dir"
        ;;
    *)
        printf 'Unknown stage: %s\n' "$stage" >&2
        exit 2
        ;;
esac
