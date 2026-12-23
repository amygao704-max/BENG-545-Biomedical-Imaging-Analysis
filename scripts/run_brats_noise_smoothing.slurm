#!/bin/bash
#SBATCH --job-name=brats-noise-smooth
#SBATCH --partition=gpu_h100,gpu
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:40:00
set -euo pipefail
module load PyTorch/2.7.1-foss-2024a-CUDA-12.6.0
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
root=results/brats2020.Gn0VgQ
exec .venv-gpu/bin/python -Bu scripts/evaluate_brats_noise_smoothing.py infer \
  "$root/mri-noise-robustness" results/brats-refinement.ERcAdv/selection.json "$1" \
  --level "${2:-0.50}" --shard "$SLURM_ARRAY_TASK_ID" --shards "$SLURM_ARRAY_TASK_COUNT"
