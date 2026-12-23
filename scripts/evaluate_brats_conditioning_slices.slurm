#!/bin/bash
#SBATCH --job-name=brats-cond-pair
#SBATCH --partition=gpu,gpu_h100,gpu_h200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=results/conditioning-slices-%j.log
set -euo pipefail
module load PyTorch/2.7.1-foss-2024a-CUDA-12.6.0
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
exec .venv-gpu/bin/python -Bu scripts/evaluate_brats_conditioning_slices.py \
    results/brats2020.Gn0VgQ/threshold-calibration/protocol.json \
    results/brats2020-unconditional.Fw6JPF/eval/protocol.json "results/conditioning-slices-${SLURM_JOB_ID}"
