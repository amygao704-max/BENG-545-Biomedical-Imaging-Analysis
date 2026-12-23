#!/bin/bash
#SBATCH --job-name=brats-prob-unet
#SBATCH --partition=gpu_b200,gpu_rtx6000,gpu_h100,gpu_h200,gpu
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:12:00
#SBATCH --output=results/brats-prob-unet-%j.log
set -euo pipefail
module load PyTorch/2.7.1-foss-2024a-CUDA-12.8.0 matplotlib/3.9.2-gfbf-2024a
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" MPLBACKEND=Agg
export MPLCONFIGDIR="${TMPDIR:-/tmp}/brats-prob-unet-mpl-${SLURM_JOB_ID}"
exec .venv-gpu/bin/python -Bu scripts/train_brats_probabilistic_unet.py \
    results/brats-mri-refiner-36479258/selection.json "results/brats-prob-unet-${SLURM_JOB_ID}" "$@"
