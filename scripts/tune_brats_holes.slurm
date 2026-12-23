#!/bin/bash
#SBATCH --job-name=brats-holes
#SBATCH --partition=gpu,gpu_h100
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=results/brats-holes-%j.log
set -euo pipefail
module load PyTorch/2.7.1-foss-2024a-CUDA-12.6.0 matplotlib/3.9.2-gfbf-2024a
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" MPLBACKEND=Agg
export MPLCONFIGDIR="${TMPDIR:-/tmp}/brats-mpl-${SLURM_JOB_ID}"
scores=results/brats2020.Gn0VgQ/threshold-calibration
exec .venv-gpu/bin/python -Bu scripts/tune_brats_holes.py "$scores" "results/brats-holes-${SLURM_JOB_ID}" \
    --references data/full/raw-original "$@"
