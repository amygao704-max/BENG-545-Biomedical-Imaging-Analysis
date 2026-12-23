#!/bin/bash
#SBATCH --job-name=brats-verify
#SBATCH --partition=gpu_b200,gpu_rtx6000,gpu_h100,gpu_h200,gpu,scavenge_gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:08:00
#SBATCH --output=results/qualitative80k/check-%j.log
set -eu
module load PyTorch/2.7.1-foss-2024a-CUDA-12.8.0
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec .venv-gpu/bin/python -Bu scripts/brats_qualitative.py verify
