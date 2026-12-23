# BraTS 2020 segmentation results

The 80,000-step conditional diffusion model reached **0.8285 mean 3D Dice** on clean MRI and **0.7953** at a noise standard deviation of 0.50. We used 295 training patients, 24 calibration patients and 49 local test patients. One additional patient was reserved for exploration.

## Results by research question

| Experiment | What the results show |
| --- | --- |
| [01 · Final diffusion model and MRI noise](01-diffusion-80k-mri-noise/test-summary.json) | The [64-pair calibration grid](01-diffusion-80k-mri-noise/filter-width-and-threshold-grid.csv) selected a 3 × 3 × 3 mean filter and a strict threshold of 0.35. The same rule was used at all four noise levels. |
| [02 · Diffusion and two U-Net models](02-diffusion-vs-unets/noise-comparison-means.csv) | Compare the three pipelines across noise levels or use the [paired patient table](02-diffusion-vs-unets/noise-comparison-per-patient.csv) to examine individual differences. |
| [03 · MRI conditioning at 50k](03-mri-conditioning-50k/) | With separately calibrated thresholds, four MRI channels scored 0.5421, FLAIR alone 0.5524, and zeroed MRI channels 0.0229. |
| [04 · Training duration](04-training-duration/calibrated-dice-by-training-step.csv) | Test Dice rose from 0.7938 at 50k to 0.8067 at 60k and 0.8285 at 80k. Each checkpoint used its own calibrated filter and threshold. |
| [05 · Smoothing and noise at 50k](05-smoothing-and-noise-50k/) | Smoothing and retuning the threshold improved clean Dice for [48 of 49 patients](05-smoothing-and-noise-50k/clean-smoothing-paired-dice.png). For noisy inputs, compare the smoothed result with the matching replay baseline. |
| [06 · DDIM sampling budget](06-ddim-sampling-budget/test-summary.json) | Five 25-step samples with majority voting scored 0.5458. Ten with mean aggregation and a new threshold scored 0.6652 in the same run. |
| [07 · Hole filling and U-Net fusion](07-hole-filling-and-unet-fusion/) | After smoothing, hole filling scored 0.7949 and fusion scored 0.8290. The standalone U-Net control scored 0.8358 at threshold 0.50 in its separate evaluation. |
| [08 · Supplementary checks](08-supplementary-checks/) | The fixed seven-slice comparison checks MRI conditioning on sampled slices. The threshold sensitivity study explores a finer grid on whole volumes. |

## How to interpret the model comparison

| MRI noise SD | Diffusion, ensemble mask | Deterministic U-Net | Probabilistic U-Net, mean sample Dice |
| ---: | ---: | ---: | ---: |
| 0.00 | 0.8285 | 0.8352 | 0.8437 |
| 0.10 | 0.8275 | 0.8347 | 0.8432 |
| 0.25 | 0.8224 | 0.8318 | 0.8403 |
| 0.50 | 0.7953 | 0.8186 | 0.8269 |

Each row covers the same 49 patients. Diffusion combines five continuous predictions by taking their median before smoothing and thresholding. The deterministic U-Net thresholds one probability map at 0.50. For the probabilistic U-Net, we average Dice across eight sampled masks per patient. The pipelines differ in training, noise generation and prediction aggregation. These comparisons alone cannot isolate an architecture effect.

The U-Net evaluation at SD 0.25 comes from a separate run. The comparison table joins all four levels by patient and uses the deterministic baseline from each corresponding U-Net run. The 80k calibration Dice of 0.8449 is a model selection statistic and should be reported separately from test performance.

## File conventions and provenance

- All patient means weight patients equally. The same codes T01 through T49 identify matching test cases across tables. The original ID mapping is excluded.
- [sources.csv](sources.csv) maps each published data file to its original local path. Multiple rows for a file identify the inputs to a combined table. The original run directories are local and excluded from Git.
- Protocols omit patient lists and shorten absolute paths to filenames. The [80k protocol](01-diffusion-80k-mri-noise/protocol.json) describes the implemented median and smoothing sequence. The original sampling label described majority voting.
- The [training loss plot](04-training-duration/conditional-training-loss.png) covers the first 50k updates. The [training log](04-training-duration/training-metrics-60k-to-80k.csv) and [Slurm environment training script](04-training-duration/resume-training-60k-to-80k.sh) cover the final 60k to 80k stage. The script requires the original compute environment, data and a 60k checkpoint.
- This collection excludes MRI volumes, patient images, masks, prediction arrays, model weights and scheduler logs.
