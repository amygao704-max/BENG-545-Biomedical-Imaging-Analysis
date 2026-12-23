#!/bin/bash
set -euo pipefail

stage=${1:?expected prepare, train, or evaluate}
run_dir=${2:?expected a run directory}

module load PyTorch/2.7.1-foss-2024a-CUDA-12.6.0
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
python_bin=.venv-gpu/bin/python

volume_dir=data/full/prepared-2020
steps=50000
flags=(--image_size 256 --num_channels 128 --num_res_blocks 2 --num_heads 1
       --attention_resolutions 16 --learn_sigma True --use_scale_shift_norm False
       --diffusion_steps 1000 --noise_schedule linear)
case "$stage" in
    prepare)
        source_dir=${3:-data/full/raw-original}
        if [[ -f "$source_dir" ]]; then
            archive=$source_dir
            source_dir=data/full/raw-original
            mkdir -p "$source_dir"
            unzip -nq "$archive" 'BraTS2020_TrainingData/*.nii*' -d "$source_dir"
        fi
        "$python_bin" -u scripts/prepare_brats.py --source "$source_dir" --output "$volume_dir"
        ;;
    train)
        "$python_bin" -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
        start=${3:?expected the previous stage step count}
        stop=${4:?expected the new stage step count}
        conditioning=()
        case "${5:-conditioned}" in
            conditioned) ;;
            t1|t1ce|t2|flair) conditioning=(--modality "$5") ;;
            unconditional) conditioning=(--unconditional) ;;
            *) echo "Unknown conditioning mode: $5" >&2; exit 2 ;;
        esac
        resume=()
        if ((start > 0)); then
            printf -v checkpoint '%s/train-%d/savedmodel%06d.pt' "$run_dir" "$start" "$((start - 1))"
            resume=(--resume_checkpoint "$checkpoint")
        fi
        "$python_bin" -u scripts/segmentation_train.py "${flags[@]}" \
            --volume_dir "$volume_dir" --output_dir "$run_dir/train-$stop" --batch_size 4 \
            --microbatch 1 --lr_anneal_steps "$steps" --max_steps "$stop" \
            --save_interval 5000 --seed "$((2020 + start))" "${resume[@]}" "${conditioning[@]}"
        ;;
    evaluate)
        "$python_bin" -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
        printf -v checkpoint '%s/train-%d/emasavedmodel_0.9999_%06d.pt' "$run_dir" "$steps" "$((steps - 1))"
        "$python_bin" -u scripts/evaluate_brats.py "${flags[@]}" \
            --volume_dir "$volume_dir" --model_path "$checkpoint" --output_dir "$run_dir/eval" \
            --timestep_respacing ddim25 --num_ensemble 5 --batch_size 4
        ;;
    *)
        echo "Unknown stage: $stage" >&2
        exit 2
        ;;
esac
