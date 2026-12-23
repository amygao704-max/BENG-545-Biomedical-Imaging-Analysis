# Brain tumor segmentation with diffusion models on BraTS 2020

This project uses T1, contrast-enhanced T1 (T1ce), T2, and FLAIR MRI to predict the whole tumor. It studies how MRI conditioning affects localization, how segmentation accuracy changes with MRI noise, and how to convert continuous diffusion predictions into binary masks.

The **80,000-step conditional model achieved a mean 3D Dice of 0.8285 on 49 local test patients** with clean MRI. The selected rule applies a **3 × 3 × 3 mean filter** to the ensemble median and labels voxels with scores **strictly greater than 0.35** as tumor.

The code builds on Julia Wolleb et al.'s PyTorch implementation at commit `676f214035e90edd0357f51feab45841e4aefcfb`. Local changes cover BraTS data loading, training, checkpoint recovery, DDPM and DDIM sampling, and patient-level evaluation.

[Upstream repository](https://github.com/JuliaWolleb/Diffusion-based-Segmentation) · [Paper](https://arxiv.org/abs/2112.03145) · [MIT license](LICENSE)

[Browse the curated experiment results](experiment-results/README.md) · [Compare diffusion and U-Net models](experiment-results/02-diffusion-vs-unets/noise-comparison-means.csv)

## Study design

We split 369 labeled BraTS 2020 patients by patient ID using seed 2020. We trained on 295 patients and held out 74. After using patient 007 for exploration, we split the remaining 73 patients using seed 2021 into **24 calibration patients and 49 test patients**. These groups were disjoint. The test cohort was reused across experiments, so the results describe this local cohort and do not establish external generalization.

We standardized nonzero voxels separately for each patient and MRI modality. The model processes axial slices padded to 256 × 256 pixels. We cropped predictions to the original field of view and treated every positive BraTS label (`seg > 0`) as whole tumor. Unless stated otherwise, we computed Dice over each patient's full 3D volume and averaged patients equally.

[Final evaluation protocol and cohort sizes](experiment-results/01-diffusion-80k-mri-noise/protocol.json)

> This release includes source code and selected metrics. Supply your own BraTS data for training and evaluation. Model weights, raw outputs and MRI slices are excluded.

## Final diffusion model at 80,000 steps

### Filter and threshold selection

1. Use the exponential moving average (EMA) checkpoint `emasavedmodel_0.9999_079999.pt` to generate five 25-step DDIM predictions per slice.
2. Take the voxelwise median of the five continuous predictions and stack the slices into a 155 × 240 × 240 volume.
3. Apply a cubic uniform mean filter across all three axes, including adjacent slices. SciPy's `uniform_filter` with `mode="nearest"` replicates edge values. Width 1 leaves the scores unchanged.
4. Apply `filtered_score > threshold` to obtain the binary mask. A score equal to the threshold counts as background.

The inference pipeline calls [sample_batch](scripts/calibrate_brats.py#L85-L99), which returns the continuous median for subsequent filtering. With five members, thresholding the unsmoothed median gives the same mask as majority voting. Smoothing the median before thresholding preserves information that a binary vote would discard.

We evaluated **all 64 combinations** of four widths (1, 3, 7, 11 voxels) and 16 thresholds (0.10 through 0.85 in steps of 0.05) on the same clean predictions for all 24 calibration patients. Recomputing the 1,536 patient-level Dice scores from the saved predictions and labels reproduced all 64 reported means exactly.

| Filter width | Best threshold for that width | Mean calibration Dice |
| ---: | ---: | ---: |
| 1 (no smoothing) | 0.55 | 0.820907 |
| **3** | **0.35** | **0.844938** |
| 7 | 0.35 | 0.841707 |
| 11 | 0.35 | 0.825944 |

We selected the pair with the highest mean calibration Dice. The code breaks exact ties by preferring the smaller width, then the lower threshold. The winning pair was fixed for every test noise level. The grid establishes the best pair among the values tested.

[All 64 results](experiment-results/01-diffusion-80k-mri-noise/filter-width-and-threshold-grid.csv)

### MRI noise robustness

We added Gaussian noise only to nonzero voxels in each standardized MRI channel. Each patient had the same underlying noise pattern scaled to each standard deviation (SD), with diffusion sampling randomness held fixed across conditions. The intervals below use 10,000 paired bootstrap resamples of patients.

| MRI noise SD | Mean test Dice | Change from clean MRI | 95% CI for change |
| ---: | ---: | ---: | --- |
| 0.00 | 0.8285 | Reference | — |
| 0.10 | 0.8275 | −0.0010 | [−0.0018, −0.0003] |
| 0.25 | 0.8224 | −0.0061 | [−0.0110, −0.0017] |
| 0.50 | 0.7953 | −0.0332 | [−0.0536, −0.0146] |

On clean MRI, the unsmoothed historical baseline at 0.70 scored 0.7963. The 0.0321 increase reflects both smoothing and a threshold change. The test run evaluated only these two rules. The best unsmoothed calibration threshold of 0.55 was outside this test comparison.

[Patient-level results](experiment-results/01-diffusion-80k-mri-noise/test-per-patient.csv) · [Summary and confidence intervals](experiment-results/01-diffusion-80k-mri-noise/test-summary.json)

## Earlier experiments

### MRI conditioning

We trained the conditional and unconditional models separately, setting all four MRI channels to zero during training and inference for the unconditional model. At 50,000 steps, the conditional model achieved **0.5421** mean test Dice at threshold 0.70 and the unconditional model achieved **0.0229** at threshold 0.00. Each model used its own calibrated threshold.

[Conditional results](experiment-results/03-mri-conditioning-50k/four-modality/test-summary.json) · [Unconditional results](experiment-results/03-mri-conditioning-50k/unconditional/test-summary.json)

### MRI noise at 50,000 steps

This experiment used the same 49 test patients and a fixed threshold of 0.70. At least three of five predictions had to exceed the threshold. The intervals use paired patient bootstrap resampling.

| MRI noise SD | Mean test Dice | Change from clean MRI | 95% CI for change |
| ---: | ---: | ---: | --- |
| 0.00 | 0.5421 | Reference | — |
| 0.10 | 0.5401 | −0.0020 | [−0.0024, −0.0016] |
| 0.25 | 0.5295 | −0.0126 | [−0.0147, −0.0106] |
| 0.50 | 0.4903 | −0.0518 | [−0.0594, −0.0444] |

[Patient-level results](experiment-results/05-smoothing-and-noise-50k/threshold-only-noise-per-patient.csv) · [Summary](experiment-results/05-smoothing-and-noise-50k/threshold-only-noise-summary.json)

### Post-processing and MRI fusion at 50,000 steps

All four comparisons used the same five-member median scores on clean MRI. We selected parameters on the 24 calibration patients. The fusion experiment also trained a small U-Net on the original training patients.

| Method | Mean test Dice | Mean recall | Results |
| --- | ---: | ---: | --- |
| Median > 0.70 | 0.5421 | 0.4705 | [Threshold only](experiment-results/03-mri-conditioning-50k/four-modality/test-summary.json) |
| 7 × 7 × 7 mean filter, then > 0.25 | 0.7938 | 0.7666 | [Smoothing](experiment-results/05-smoothing-and-noise-50k/clean-smoothing-summary.json) |
| Add axial hole filling for all enclosed holes | 0.7949 | 0.7682 | [Hole filling](experiment-results/07-hole-filling-and-unet-fusion/axial-hole-filling/test-summary.json) |
| Incorporate MRI U-Net predictions with weight 0.25 | 0.8290 | 0.8136 | [Fusion](experiment-results/07-hole-filling-and-unet-fusion/diffusion-unet-fusion/test-summary.json) |

Smoothing and retuning the threshold improved Dice for 48 of 49 patients. The mean gain was 0.2517 (paired 95% CI 0.2269–0.2762). Patient 087 fell from 0.0066 to zero. Compared with hole filling, fusion reduced mean false negatives from 24,323 to 19,551 voxels per patient and increased mean false positives from 8,744 to 9,086.

[Fusion metrics](experiment-results/07-hole-filling-and-unet-fusion/diffusion-unet-fusion/test-per-patient.csv)

### Training duration and sampling budget

- **Training duration.** [Calibrated whole-volume Dice](experiment-results/04-training-duration/calibrated-dice-by-training-step.csv) increased from 0.7938 at 50k to 0.8067 at 60k and 0.8285 at 80k. Each checkpoint used its own filter and threshold. [Training loss](experiment-results/04-training-duration/conditional-training-loss.png)
- **DDIM budget.** We compared 5 × 25, 10 × 25, and 5 × 49 (members × steps) using majority voting or mean scores. Matching the baseline false-positive budget on calibration data selected 10 × 25 with mean scores and threshold 0.398 (calibration Dice 0.6997). In this run, mean test Dice was 0.6652 versus 0.5458 for 5 × 25 majority voting. [Selection](experiment-results/06-ddim-sampling-budget/selection.json) · [Test results](experiment-results/06-ddim-sampling-budget/test-summary.json)

### Figures from the 50,000-step experiments

- [MRI noise and Dice](experiment-results/05-smoothing-and-noise-50k/threshold-only-noise-dice.png) shows the fixed-threshold results for 49 patients.
- [Paired Dice](experiment-results/05-smoothing-and-noise-50k/clean-smoothing-paired-dice.png) compares 49 patients before and after smoothing and threshold adjustment.

## Repository layout

- [guided_diffusion/](guided_diffusion/) contains the data loaders, U-Net, diffusion process, and training loop.
- [scripts/](scripts/) contains training, sampling, evaluation, and post-processing entry points.
- Place your example slices in `data/training/` and `data/testing/`. Use `data/full/` for the full dataset and prepared arrays.
- `results/` holds checkpoints, Slurm logs, protocols, scores, masks, and figures. Directories with `smoke` or `check` in their names contain pipeline checks.

## Installation

Run the following commands from the project root with Python 3.11. On Yale clusters, use `module avail Python` to list available versions.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
python -m pip install -r requirements.txt
python -m pip check
```

For a standalone GPU installation, create a separate environment such as `.venv-gpu`. Replace `/whl/cpu` with a [PyTorch CUDA index](https://pytorch.org/get-started/previous-versions/) compatible with the driver, such as `/whl/cu124`. Install the same requirements and run `python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'` on a GPU node. The last value should be `True`.

## Example slice data

Each directory contains equally sized 2D NIfTI files. Training requires all four MRI modalities and a segmentation. Sampling reads only the MRI files. The loader accepts both long names such as `brats_train_006_t1_080_w.nii.gz` and short names such as `t1.nii.gz`. It center-crops or zero-pads to `--image_size`. Saved slice predictions use that processed grid.

```text
data/
├── training/
│   └── 000001/
│       ├── t1.nii.gz
│       ├── t1ce.nii.gz
│       ├── t2.nii.gz
│       ├── flair.nii.gz
│       └── seg.nii.gz
└── testing/
    └── 000246/
        ├── t1.nii.gz
        ├── t1ce.nii.gz
        ├── t2.nii.gz
        └── flair.nii.gz
```

## CPU smoke test

This Bash example uses the slices you prepared, small images, and a short diffusion chain to check loading, training, checkpointing, and sampling. Each run creates a fresh output directory.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results
RUN_DIR=$(mktemp -d results/smoke.XXXXXX)

MODEL_FLAGS=(--image_size 32 --channel_mult 1,2 --num_channels 32
             --num_res_blocks 1 --num_heads 1 --attention_resolutions 16
             --learn_sigma True --use_scale_shift_norm False
             --diffusion_steps 8 --noise_schedule cosine)

python scripts/segmentation_train.py "${MODEL_FLAGS[@]}" \
  --data_dir data/training --output_dir "$RUN_DIR/train" \
  --batch_size 2 --microbatch 1 --lr_anneal_steps 2 --log_interval 1

python scripts/segmentation_sample.py "${MODEL_FLAGS[@]}" \
  --data_dir data/testing --model_path "$RUN_DIR/train/savedmodel000001.pt" \
  --output_dir "$RUN_DIR/ddpm" --num_samples 2 --batch_size 2 --num_ensemble 2
```

Each slice directory receives `mask_000.pt` and `mask_001.pt`, continuous CPU tensors of shape `[1, H, W]`. For a quick binary preview, use `mask > 0`. To sample with DDIM, add `--use_ddim True` and choose a separate output directory.

### Resume training

Set `--lr_anneal_steps` to the cumulative target. Checkpoint names use zero-based indices, so `savedmodel000001.pt` contains the weights after two updates. Keep the corresponding optimizer and EMA files beside the checkpoint for automatic recovery.

```bash
python scripts/segmentation_train.py "${MODEL_FLAGS[@]}" \
  --data_dir data/training --output_dir "$RUN_DIR/resumed" \
  --resume_checkpoint "$RUN_DIR/train/savedmodel000001.pt" \
  --batch_size 2 --microbatch 1 --lr_anneal_steps 3 --log_interval 1
```

## Single-GPU training with Slurm

On Yale clusters, create a GPU environment using the installed PyTorch module. Load the same module whenever reusing this environment.

```bash
module load PyTorch/2.7.1-foss-2024a-CUDA-12.6.0
export PYTHONNOUSERSITE=1
python -m venv --system-site-packages .venv-gpu
.venv-gpu/bin/python -m pip install nibabel==5.3.2 blobfile==3.0.0 tqdm==4.67.1
```

Submit from the project root. Adjust resources for your cluster. This example uses a 224-pixel center crop with attention at resolution 14, corresponding to 16-fold downsampling. Use matching architecture and base diffusion settings when sampling.

```bash
sbatch --partition=gpu --gpus=1 --ntasks=1 --cpus-per-task=4 \
  --mem=24G --time=04:00:00 --chdir="$PWD" <<'SLURM'
#!/bin/bash
set -euo pipefail
module load PyTorch/2.7.1-foss-2024a-CUDA-12.6.0
export PYTHONNOUSERSITE=1
source .venv-gpu/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
python scripts/segmentation_train.py \
  --data_dir data/training --output_dir "results/train-${SLURM_JOB_ID}" \
  --image_size 224 --num_channels 128 --num_res_blocks 2 \
  --num_heads 1 --attention_resolutions 14 --learn_sigma True \
  --use_scale_shift_norm False --diffusion_steps 1000 --noise_schedule linear \
  --batch_size 2 --microbatch 1 --lr_anneal_steps 10000
SLURM
```

If GPU memory is limited, reduce `--microbatch` first. For shorter diffusion chains, use the cosine schedule or keep the base schedule and use `--timestep_respacing`. The sampler reports the available slice count if a request exceeds it. Logs go to `--output_dir`. Visdom is optional.

### Recorded smoke tests

- Python 3.11.11 and PyTorch 2.6.0+cpu completed two updates and a third after resuming. Checks covered optimizer steps, gradients across two microbatches, 224-pixel cropping, 256-pixel padding, fixed variance, and respaced DDPM sampling.
- DDPM and DDIM each produced two predictions for each of two slices. All eight tensors were finite with shape `[1, 32, 32]`. Outputs are in `results/smoke.kHvtzy/`.

## Full-volume BraTS 2020 workflow

Obtain the labeled training volumes through [CBICA](https://www.med.upenn.edu/cbica/brats2020/registration.html) or [the NIfTI mirror](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation). The preparation script accepts a ZIP archive or an extracted directory containing files such as `BraTS20_Training_001_t1.nii`. It also supports `.nii.gz`. Reserve about 62 GiB for preprocessing. The default output path `data/full/prepared-2020` must be new.

### Original 50,000-step training schedule

After setting up the Yale GPU environment, submit this dependency chain from the project root. Set SLURM_ACCOUNT to your allocation before submitting.

```bash
mkdir -p results
RUN_DIR=$(mktemp -d results/brats2020.XXXXXX)
SUBMIT=(sbatch --parsable --account="$SLURM_ACCOUNT" --chdir="$PWD" --output="$RUN_DIR/%x-%j.log")
PREP=$("${SUBMIT[@]}" --partition=day --cpus-per-task=2 --mem=16G --time=04:00:00 \
  --job-name=brats-prepare scripts/full_brats_job.sh prepare "$RUN_DIR" data/full/raw-original)
previous=${PREP%%;*}
start=0
for stop in 10000 20000 30000 40000 50000; do
  TRAIN=$("${SUBMIT[@]}" --partition=gpu --gpus=1 --cpus-per-task=2 \
    --mem=16G --time=06:00:00 --dependency="afterok:$previous" --kill-on-invalid-dep=yes \
    --job-name="brats-train-$stop" scripts/full_brats_job.sh train "$RUN_DIR" "$start" "$stop")
  previous=${TRAIN%%;*}
  start=$stop
done
EVAL=$("${SUBMIT[@]}" --partition=gpu --gpus=1 --cpus-per-task=2 --mem=12G --time=06:00:00 \
  --dependency="afterok:$previous" --kill-on-invalid-dep=yes --job-name=brats-eval \
  scripts/full_brats_job.sh evaluate "$RUN_DIR")
printf '%s\n' "$RUN_DIR" "$PREP" "$EVAL"
```

The five stages each train for 10,000 updates with four slices per update. Each stage restores optimizer and EMA state and uses the cumulative 50,000-step learning-rate schedule. The generic evaluation job uses the final EMA checkpoint, five 25-step DDIM samples, and majority voting. It writes patient metrics to `eval/per_patient.csv` and summary statistics to `eval/summary.json`.

The reported 50k baseline used the [calibration workflow](scripts/run_brats_calibration.sh) with separate calibration and test stages.

### Final 80,000-step run

The final model continued training through 60,000 and 80,000 updates. The last stage resumed the 60k checkpoint with batch size 4, EMA decay 0.9999, and an effective learning rate starting at 0.00002 and decreasing linearly to zero. The final evaluation used separate prediction and reporting scripts.

[80k training script](experiment-results/04-training-duration/resume-training-60k-to-80k.sh) · [Evaluation protocol](experiment-results/01-diffusion-80k-mri-noise/protocol.json)

## Optional post-processing for the 50,000-step model

### Axial hole filling

Submit a single-GPU job using saved five-member median volumes. The default grid tests two widths, three thresholds, and five hole-area limits (30 combinations). Each volume is smoothed once per width. Areas are measured in pixels per axial slice. Zero disables filling. A limit of `-1` fills all four-connected background regions that do not touch the slice boundary.

```bash
sbatch scripts/tune_brats_holes.slurm
# Custom candidate grid
sbatch scripts/tune_brats_holes.slurm --widths 5 7 9 --thresholds 0.225 0.25 --max-hole-areas 0 32 128 -1
```

The baseline uses width 7 and threshold 0.25. Eligible candidates must maintain or improve mean calibration Dice, reduce missed tumor voxels inside contours, and recover some ground truth inside baseline holes. The script selects the highest eligible Dice or retains the baseline if no candidate qualifies. It saves `selection.json` before testing.

The output directory `results/brats-holes-<job-id>/` contains patient metrics and MRI-aligned masks under `masks/`. To export a mask from new scores generated with the same settings, run

```bash
python scripts/apply_brats_readout.py scores.npy flair.nii.gz selection.json whole_tumor.nii.gz
```

### MRI U-Net fusion

With the diffusion model frozen, train a small 2D U-Net on the original training patients using the four standardized MRI modalities, binary cross-entropy, and soft Dice loss. The default comparison uses 600 updates, two learning rates, three fusion weights, and the hole-filling baseline. Learning-rate candidates share initialization and training samples.

```bash
sbatch scripts/tune_brats_mri_refiner.slurm results/brats-holes-36478626/selection.json \
    --learning-rates 0.001 0.0003 --mri-weights 0.25 0.5 0.75
```

The selected configuration maximizes mean calibration Dice while matching or exceeding the baseline mean recall. The directory `results/brats-mri-refiner-<job-id>/` contains `selection.json` with the checkpoint and fusion weight, plus test masks in `masks/`. For new patients, provide an aligned MRI array with axes `[Z, modality, X, Y]` and channels ordered T1, T1ce, T2, FLAIR.

```bash
python scripts/apply_brats_readout.py scores.npy flair.nii.gz selection.json whole_tumor.nii.gz \
    --mri-volume prepared_patient.npy --device cuda
```
