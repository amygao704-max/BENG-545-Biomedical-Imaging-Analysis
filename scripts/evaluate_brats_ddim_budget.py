"""Compare nested DDIM ensembles on disjoint BraTS calibration and test patients."""

import argparse
import csv
import json
from pathlib import Path
import uuid

import numpy as np

from calibrate_brats import load_inference_model, write_json


BASELINE = "5x25_majority"
MEMBERS = {"5x25": (5, 25), "10x25": (10, 25), "5x49": (5, 49)}
CONFIGS = tuple(f"{budget}_{rule}" for budget in MEMBERS for rule in ("majority", "mean"))
GRID = (np.arange(501) / 500).astype(np.float32)
FIXED_THRESHOLD = 0.70
BATCH_SIZE = 4


def prepare(run, baseline):
    protocol = json.loads((baseline / "protocol.json").read_text())
    manifest = json.loads((Path(protocol["volumes"]) / "split.json").read_text())
    calibration, test = set(protocol["calibration"]), set(protocol["test"])
    excluded = protocol["excluded_patient"]
    if (len(calibration) != 24 or len(test) != 49 or calibration & test
            or calibration | test != set(manifest["holdout"]) - {excluded}
            or (calibration | test) & set(manifest["train"]) or protocol.get("unconditional")):
        raise ValueError("Expected the original disjoint 24/49 conditioned split")
    Path(protocol["checkpoint"]).resolve(strict=True)
    run.mkdir(parents=True)
    protocol.update(
        baseline_config=BASELINE, reference_threshold=FIXED_THRESHOLD,
        member_seeds=list(range(2020, 2030)), batch_size=BATCH_SIZE,
        noise="Independent per-patient, per-member CPU RNG streams; identical initial tensors across schedules.",
        schedule49="Midpoints inserted between the original DDIM25 steps. Same start and end as DDIM25.",
        configs=list(CONFIGS), strict_majority=True,
        core="Three iterations of 4-connected in-plane erosion of each annotated axial mask.",
        fp_matching="Match cohort total FP of 5x25 majority at 0.70; use the globally closest threshold on 0.002 grid.",
        selection="Among configs within 2% of the FP target, minimize mean interior FN, breaking ties by higher mean Dice, then lower compute.",
    )
    write_json(run / "protocol.json", protocol)


def interior(truth):
    from scipy.ndimage import binary_erosion

    cross = np.zeros((3, 3, 3), dtype=bool)
    cross[1, 1, :] = cross[1, :, 1] = True
    return binary_erosion(truth, cross, iterations=3)


def sample(model, diffusion, initial):
    for final in diffusion.ddim_sample_loop_progressive(
        model, initial[:, -1:].shape, noise=initial, device=initial.device, eta=0.0,
    ):
        pass
    return final["sample"][:, 0]


def denser_schedule(baseline):
    from guided_diffusion.gaussian_diffusion import get_named_beta_schedule
    from guided_diffusion.respace import SpacedDiffusion

    original = baseline.timestep_map
    steps = sorted(set(original) | {(a + b) // 2 for a, b in zip(original, original[1:])})
    if len(steps) != 49 or steps[::2] != original:
        raise ValueError("Expected exactly one midpoint in every DDIM25 interval")
    return SpacedDiffusion(
        use_timesteps=steps, betas=get_named_beta_schedule("linear", 1000),
        model_mean_type=baseline.model_mean_type, model_var_type=baseline.model_var_type,
        loss_type=baseline.loss_type, rescale_timesteps=baseline.rescale_timesteps,
    )


def operating_configs(run, split):
    if split == "calibration":
        return CONFIGS
    selected = json.loads((run / "selection.json").read_text())["selected"]["config"]
    return tuple(dict.fromkeys((BASELINE, selected)))


def infer(run, protocol, split, shard, shards, device):
    import torch

    from guided_diffusion.brats_volumes import BraTSVolumeSlices

    patients = protocol[split]
    if not 0 <= shard < shards <= len(patients):
        raise ValueError("Invalid patient shard")
    output = run / split
    output.mkdir(exist_ok=True)
    pending = set(patients[shard::shards]) - {p.name for p in output.iterdir() if p.is_dir()}
    if not pending:
        return
    configs = operating_configs(run, split)
    budgets = {config.split("_")[0] for config in configs}
    model, baseline = load_inference_model(protocol, device)
    schedules = {25: baseline}
    if "5x49" in budgets:
        schedules[49] = denser_schedule(baseline)
    if device == "cuda":
        print(f"GPU {torch.cuda.get_device_name()}", flush=True)
    dataset = BraTSVolumeSlices(protocol["volumes"], "holdout", 256)
    offset = 0
    for patient, volume in dataset.volumes:
        indices = range(offset, offset + len(volume))
        offset += len(volume)
        if patient in pending:
            infer_patient(patient, volume, dataset, indices, output, configs, schedules,
                          model, protocol["member_seeds"], device)


def infer_patient(patient, volume, dataset, indices, output, configs, schedules, model, seeds, device):
    import torch

    truth = volume[:, -1] > 0
    core = interior(truth)
    depth, height, width = truth.shape
    top, left = (256 - height) // 2, (256 - width) // 2
    budgets = {config.split("_")[0] for config in configs}
    n25 = 10 if "10x25" in budgets else 5
    patient_id = int(patient.rsplit("_", 1)[-1])
    generators = [torch.Generator().manual_seed(seed * 1000 + patient_id) for seed in seeds[:n25]]
    staging = output / f".{patient}.{uuid.uuid4().hex}.partial"
    staging.mkdir()
    maps = {config: np.lib.format.open_memmap(staging / f"{config}.npy", mode="w+",
                                             dtype=np.float32, shape=truth.shape)
            for config in configs}
    core_members = {budget: [] for budget in budgets}
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, indices), batch_size=BATCH_SIZE)
    print(f"{patient}: {depth} slices, {sorted(budgets)}", flush=True)
    with torch.inference_mode():
        for batch, (images, _, _) in enumerate(loader):
            start = batch * BATCH_SIZE
            batch_slice = slice(start, start + len(images))
            shape = images[:, :1].shape
            images = images.to(device)
            scores25, scores49 = [], []
            for i, generator in enumerate(generators):
                noise = torch.randn(shape, generator=generator, dtype=images.dtype).to(device)
                initial = torch.cat((images, noise), dim=1)
                scores25.append(sample(model, schedules[25], initial))
                if 49 in schedules and i < 5:
                    scores49.append(sample(model, schedules[49], initial))
            samples = {25: torch.stack(scores25)}
            if scores49:
                samples[49] = torch.stack(scores49)
            for budget in budgets:
                count, steps = MEMBERS[budget]
                scores = samples[steps][:count, :, top:top + height, left:left + width]
                if not scores.isfinite().all():
                    raise ValueError(f"Non-finite scores for {patient}, batch {batch}, {budget}")
                majority = f"{budget}_majority"
                average = f"{budget}_mean"
                if majority in maps:
                    # The lower median implements strict majority, including ties for 10 members.
                    maps[majority][batch_slice] = scores.median(dim=0).values.cpu().numpy()
                if average in maps:
                    maps[average][batch_slice] = scores.mean(dim=0).cpu().numpy()
                core_members[budget].append(scores.cpu().numpy()[:, core[batch_slice]])
            if (batch + 1) % 10 == 0 or batch + 1 == len(loader):
                print(f"{patient}: {batch + 1}/{len(loader)} batches", flush=True)
    for score_map in maps.values():
        score_map.flush()
    np.savez_compressed(staging / "core_members.npz",
                        **{key: np.concatenate(parts, axis=1) for key, parts in core_members.items()})
    staging.rename(output / patient)
    print(f"{patient}: saved", flush=True)


def false_positive_curve(score, truth):
    # A score mapped to bin k exceeds exactly thresholds [0, k).
    bins = np.searchsorted(GRID, score[~truth], side="left")
    counts = np.bincount(bins, minlength=len(GRID) + 1)
    return counts[:0:-1].cumsum()[::-1]


def score_row(patient, config, threshold, score, truth, core):
    from scipy.ndimage import binary_fill_holes

    pred = score > np.float32(threshold)
    fn_mask = truth & ~pred
    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth))
    fn = int(fn_mask.sum())
    enclosed = sum(np.count_nonzero(binary_fill_holes(mask) & misses)
                   for mask, misses in zip(pred, fn_mask & core) if misses.any())
    return dict(patient=patient, config=config, threshold=threshold, dice=2 * tp / (2 * tp + fp + fn),
                recall=tp / (tp + fn), fp=fp, fn=fn, interior_fn=int(np.count_nonzero(core & fn_mask)),
                enclosed_interior_fn=int(enclosed))


def aggregate(rows):
    measures = ("dice", "recall", "fp", "fn", "interior_fn", "enclosed_interior_fn")
    return dict(patients=len(rows), **{f"mean_{key}": float(np.mean([row[key] for row in rows]))
                                      for key in measures}, total_fp=sum(row["fp"] for row in rows))


def patient_data(run, protocol, split, patient):
    folder = run / split / patient
    truth = np.load(Path(protocol["volumes"]) / f"{patient}.npy", mmap_mode="r")[:, -1] > 0
    return folder, truth, interior(truth)


def calibrate(run, protocol):
    fp_curves = {config: np.zeros(len(GRID), dtype=np.int64) for config in CONFIGS}
    for patient in protocol["calibration"]:
        folder = run / "calibration" / patient
        truth = np.load(Path(protocol["volumes"]) / f"{patient}.npy", mmap_mode="r")[:, -1] > 0
        for config in CONFIGS:
            score = np.load(folder / f"{config}.npy", mmap_mode="r")
            fp_curves[config] += false_positive_curve(score, truth)
    target = int(fp_curves[BASELINE][round(FIXED_THRESHOLD * 500)])
    if not target:
        raise ValueError("The 5x25 baseline has no false positives at the reference threshold")
    matched = {config: round(float(GRID[np.argmin(np.abs(curve - target))]), 3)
               for config, curve in fp_curves.items()}
    matched[BASELINE] = FIXED_THRESHOLD
    fixed = {config: FIXED_THRESHOLD for config in CONFIGS}
    summary = report(run, protocol, "calibration", {"fixed": fixed, "matched_fp": matched})
    candidates = summary["matched_fp"]
    for row in candidates:
        row["fp_relative_difference"] = (row["total_fp"] - target) / target
    eligible = [row for row in candidates if abs(row["fp_relative_difference"]) <= 0.02]
    selected = min(eligible, key=lambda row: (row["mean_interior_fn"], -row["mean_dice"],
                                             np.prod(MEMBERS[row["config"].split("_")[0]])))
    write_json(run / "calibration_summary.json", summary)
    write_json(run / "selection.json", dict(selected=selected, target_total_fp=target,
                                             baseline_threshold=FIXED_THRESHOLD))
    print(json.dumps({"target_total_fp": target, "selected": selected}, indent=2), flush=True)


def report(run, protocol, split, operating_points):
    rows, recurrence = [], []
    for patient in protocol[split]:
        folder, truth, core = patient_data(run, protocol, split, patient)
        for point, settings in operating_points.items():
            for config, threshold in settings.items():
                score = np.load(folder / f"{config}.npy", mmap_mode="r")
                rows.append(dict(point=point, **score_row(patient, config, threshold, score, truth, core)))
            if point == "matched_fp":
                with np.load(folder / "core_members.npz") as members:
                    missed = []
                    for config, threshold in settings.items():
                        if not config.endswith("_majority"):
                            continue
                        budget = config.split("_")[0]
                        scores = members[budget]
                        votes = np.count_nonzero(scores > np.float32(threshold), axis=0)
                        missed.append(votes <= len(scores) // 2)
                        recurrence.append(dict(patient=patient, budget=budget, threshold=threshold,
                                               interior_voxels=int(core.sum()), minority_voxels=int(missed[-1].sum()),
                                               zero_vote_voxels=int(np.count_nonzero(votes == 0))))
                    if len(missed) > 1:
                        recurrence.append(dict(patient=patient, budget="shared_majority_misses", threshold=None,
                                               interior_voxels=int(core.sum()),
                                               minority_voxels=int(np.logical_and.reduce(missed).sum()),
                                               zero_vote_voxels=None))
    save_csv(run / f"{split}_per_patient.csv", rows)
    if recurrence:
        save_csv(run / f"{split}_interior_recurrence.csv", recurrence)
    summary = {}
    resamples = np.random.default_rng(2020).integers(
        len(protocol[split]), size=(10000, len(protocol[split]))
    )
    for point, settings in operating_points.items():
        groups = {config: [row for row in rows if row["config"] == config and row["point"] == point]
                  for config in settings}
        baseline = groups[BASELINE]
        summary[point] = []
        for config, threshold in settings.items():
            group = groups[config]
            deltas = {}
            for key in ("dice", "interior_fn", "fp"):
                changes = np.array([a[key] - b[key] for a, b in zip(group, baseline, strict=True)])
                deltas[key] = dict(mean=float(changes.mean()), ci95=np.quantile(
                    changes[resamples].mean(axis=1), [0.025, 0.975]
                ).tolist())
            summary[point].append(dict(config=config, threshold=threshold, **aggregate(group),
                                       paired_delta_vs_baseline=deltas))
    return summary


def save_csv(path, rows):
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def test_report(run, protocol):
    selection = json.loads((run / "selection.json").read_text())["selected"]
    settings = {BASELINE: FIXED_THRESHOLD, selection["config"]: selection["threshold"]}
    summary = report(run, protocol, "test", {"locked": settings})
    write_json(run / "test_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "infer", "calibrate", "test-report"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path("results/brats2020.Gn0VgQ/threshold-calibration"))
    parser.add_argument("--split", choices=("calibration", "test"), default="calibration")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.run, args.baseline)
        return
    protocol = json.loads((args.run / "protocol.json").read_text())
    if args.stage == "infer":
        infer(args.run, protocol, args.split, args.shard, args.shards, args.device)
    elif args.stage == "calibrate":
        calibrate(args.run, protocol)
    else:
        test_report(args.run, protocol)


if __name__ == "__main__":
    main()
