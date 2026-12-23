#!/bin/bash
set -euo pipefail

run_dir=${1:?expected output directory}
resume_checkpoint=${2:?expected resume checkpoint}
module load PyTorch/2.7.1-foss-2024a-CUDA-12.6.0
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
python_bin=.venv-gpu/bin/python
"$python_bin" -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), flush=True)'

# The scheduler uses global steps. At step 60000 this base LR yields 2e-5.
printf '%s\n' 'Conditional resume to step 80000; effective LR starts at 2e-5 at 60000 and linearly anneals.'
exec "$python_bin" -u scripts/segmentation_train.py \
    --image_size 256 --num_channels 128 --num_res_blocks 2 --num_heads 1 \
    --attention_resolutions 16 --learn_sigma True --use_scale_shift_norm False \
    --diffusion_steps 1000 --noise_schedule linear \
    --volume_dir data/full/prepared-2020 --output_dir "$run_dir" \
    --resume_checkpoint "$resume_checkpoint" \
    --batch_size 4 --microbatch 1 --seed 62020 --ema_rate 0.9999 \
    --lr 0.00008 --lr_anneal_steps 80000 --max_steps 80000 \
    --log_interval 100 --save_interval 5000
