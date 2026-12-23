#!/bin/bash
#SBATCH --job-name=brats-ref-alone
#SBATCH --partition=gpu,gpu_h100,gpu_h200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:12:00
#SBATCH --output=results/refiner-alone-%j.log
set -euo pipefail
module load PyTorch/2.7.1-foss-2024a-CUDA-12.6.0
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
exec .venv-gpu/bin/python -Bu scripts/evaluate_brats_refiner_alone.py \
    results/brats-mri-refiner-36479258/selection.json "results/refiner-alone-${SLURM_JOB_ID}"
