#!/bin/bash
#SBATCH --job-name=brats-unet-noise
#SBATCH --partition=gpu_b200,gpu_rtx6000,gpu_h100,gpu_h200,gpu,scavenge_gpu
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:10:00
#SBATCH --output=results/brats-unet-noise-%j.log
set -euo pipefail
module load PyTorch/2.7.1-foss-2024a-CUDA-12.8.0
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
exec .venv-gpu/bin/python -Bu scripts/evaluate_brats_probabilistic_noise.py \
    results/brats-prob-unet-36677001 "results/brats-unet-noise-${SLURM_JOB_ID}" "$@"
