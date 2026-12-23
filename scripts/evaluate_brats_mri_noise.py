"""Evaluate paired clean and Gaussian-corrupted BraTS MRI inputs with frozen weights."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from calibrate_brats import load_inference_model, patient_metrics, sample_batch, write_json


def prepare(run, baseline, levels):
    baseline = baseline.resolve(strict=True)
    protocol = json.loads((baseline / "protocol.json").read_text())
    threshold = json.loads((baseline / "selection.json").read_text())["threshold"]
    patients = protocol["test"]
    if protocol.get("unconditional") or threshold != 0.7 or len(set(patients)) != 49:
        raise ValueError("Expected the conditioned 49-patient baseline at threshold 0.70")
    Path(protocol["checkpoint"]).resolve(strict=True)
    Path(protocol["volumes"]).resolve(strict=True)
    for patient in patients:
        for extension in ("json", "npy"):
            (baseline / "test" / f"{patient}.{extension}").resolve(strict=True)
    if not levels or any(not np.isfinite(level) or level <= 0 for level in levels):
        raise ValueError("MRI noise levels must be positive and finite")
    if sorted(set(levels)) != levels:
        raise ValueError("MRI noise levels must be unique and increasing")
    protocol.update(
        baseline=str(baseline), threshold=threshold, levels=[0.0, *levels],
        mri_seed=17021, noise_support="Nonzero voxels in each standardized MRI channel",
        clean_verification="Replay first batch and compare saved scores and thresholded mask",
    )
    run.mkdir(parents=True, exist_ok=False)
    (run / "patients").mkdir()
    write_json(run / "protocol.json", protocol)


def infer(run, protocol, shard, shards, device):
    import torch

    from guided_diffusion.brats_volumes import BraTSVolumeSlices

    if not 0 <= shard < shards <= len(protocol["test"]):
        raise ValueError("Invalid patient shard")
    patients = protocol["test"][shard::shards]
    pending = [patient for patient in patients if not (run / "patients" / f"{patient}.json").exists()]
    if not pending:
        return
    dataset = BraTSVolumeSlices(protocol["volumes"], "holdout", 256)
    model, diffusion = load_inference_model(protocol, device)
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name()}", flush=True)
        get_rng_state, set_rng_state = torch.cuda.get_rng_state, torch.cuda.set_rng_state
    else:
        get_rng_state, set_rng_state = torch.get_rng_state, torch.set_rng_state

    baseline = Path(protocol["baseline"]) / "test"
    threshold = protocol["threshold"]
    levels = protocol["levels"]
    offset = 0
    for patient, volume in dataset.volumes:
        indices = range(offset, offset + len(volume))
        offset += len(volume)
        if patient not in pending:
            continue
        truth = volume[:, -1] > 0
        h, w = truth.shape[-2:]
        cached_clean = np.load(baseline / f"{patient}.npy", mmap_mode="r", allow_pickle=False)
        patient_number = int(patient.rsplit("_", 1)[-1])
        torch.manual_seed(protocol["inference_seed"] + patient_number)
        mri_rng = torch.Generator(device="cpu").manual_seed(protocol["mri_seed"] + patient_number)
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, indices), batch_size=4)
        batches = {level: [] for level in levels}
        reuse_clean = False
        print(f"Sampling {patient}: {len(volume)} slices, MRI noise SDs {levels[1:]}", flush=True)
        with torch.inference_mode():
            for i, (images, _, _) in enumerate(loader):
                noise = torch.randn(images.shape, dtype=images.dtype, generator=mri_rng)
                noise.masked_fill_(images == 0, 0.0)
                images, noise = images.to(device), noise.to(device)
                mask_rng = get_rng_state()
                if not reuse_clean:
                    clean = sample_batch(model, diffusion, images, h, w)
                    if i == 0:
                        cached_batch = cached_clean[: len(clean)]
                        reuse_clean = (
                            np.allclose(clean, cached_batch, rtol=1e-5, atol=1e-5)
                            and np.array_equal(clean > threshold, cached_batch > threshold)
                        )
                        source = "verified cached clean" if reuse_clean else "rerunning paired clean"
                        print(f"{patient}: {source}", flush=True)
                    if not reuse_clean:
                        batches[0.0].append(clean)
                for level in levels[1:]:
                    # Replay the original DDIM RNG sequence independently of MRI corruption.
                    set_rng_state(mask_rng)
                    batches[level].append(sample_batch(model, diffusion, images + level * noise, h, w))
        if reuse_clean:
            clean_metrics = json.loads((baseline / f"{patient}.json").read_text())
        else:
            clean_metrics = patient_metrics(patient, np.concatenate(batches[0.0]), truth, [threshold])
        if len(clean_metrics) != 1 or clean_metrics[0]["threshold"] != threshold:
            raise ValueError(f"Unexpected clean metrics for {patient}")
        clean_row = clean_metrics[0]
        rows = [dict(clean_row, mri_noise_sd=0.0, dice_delta=0.0, reused_clean=reuse_clean)]
        for level in levels[1:]:
            metrics = patient_metrics(patient, np.concatenate(batches[level]), truth, [threshold])[0]
            rows.append(dict(metrics, mri_noise_sd=level,
                             dice_delta=metrics["dice"] - clean_row["dice"], reused_clean=reuse_clean))
        write_json(run / "patients" / f"{patient}.json", rows)
        print(f"Saved {patient}: Dice {[round(row['dice'], 4) for row in rows]}", flush=True)


def summarize(run, protocol):
    rows = []
    for patient in protocol["test"]:
        report = json.loads((run / "patients" / f"{patient}.json").read_text())
        if ([row["mri_noise_sd"] for row in report] != protocol["levels"]
                or any(row["patient"] != patient or row["threshold"] != protocol["threshold"]
                       for row in report)):
            raise ValueError(f"Invalid result for {patient}")
        rows.extend(report)
    summary = []
    # The same bootstrap resamples are used at every level to retain patient pairing.
    n = len(protocol["test"])
    resamples = np.random.default_rng(2020).integers(n, size=(10000, n))
    for level in protocol["levels"]:
        group = [row for row in rows if row["mri_noise_sd"] == level]
        dice = np.array([row["dice"] for row in group])
        deltas = np.array([row["dice_delta"] for row in group])
        dice_low, dice_high = np.quantile(dice[resamples].mean(axis=1), [0.025, 0.975])
        delta_low, delta_high = np.quantile(deltas[resamples].mean(axis=1), [0.025, 0.975])
        summary.append({
            "mri_noise_sd": level, "patients": n,
            "mean_dice": float(dice.mean()), "median_dice": float(np.median(dice)),
            "mean_dice_ci95": [float(dice_low), float(dice_high)],
            "mean_dice_delta": float(deltas.mean()),
            "mean_dice_delta_ci95": [float(delta_low), float(delta_high)],
            "reused_clean_patients": sum(row["reused_clean"] for row in group),
        })
    path = run / "per_patient.csv"
    temporary = path.with_suffix(".csv.partial")
    with temporary.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    write_json(run / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    plot(run, summary)


def plot(run, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    levels = [row["mri_noise_sd"] for row in summary]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    for ax, measure, label, color in (
        (axes[0], "mean_dice", "Mean patient 3D Dice", "#176E80"),
        (axes[1], "mean_dice_delta", "Mean paired Dice change vs. clean", "#8E4D27"),
    ):
        values = np.array([row[measure] for row in summary])
        lower, upper = np.array([row[f"{measure}_ci95"] for row in summary]).T
        ax.plot(levels, values, "o-", color=color, linewidth=1.8, markersize=5)
        ax.vlines(levels, lower, upper, color=color, linewidth=1.3, alpha=0.7)
        ax.set(xlabel="MRI noise SD (z-score units)", ylabel=label, xticks=levels)
        ax.set_xticklabels([f"{level:.2f}" for level in levels])
        ax.grid(axis="y", alpha=0.23)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].axhline(0, color="0.5", linestyle="--", linewidth=0.8, zorder=0)
    fig.suptitle(f"MRI noise robustness · BraTS 2020 · {summary[0]['patients']} patients")
    fig.savefig(run / "mri_noise_dice.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "infer", "report"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path(
        "results/brats2020.Gn0VgQ/threshold-calibration"))
    parser.add_argument("--levels", nargs="+", type=float, default=[0.10, 0.25, 0.50])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.run, args.baseline, args.levels)
        return
    protocol = json.loads((args.run / "protocol.json").read_text())
    if args.stage == "infer":
        infer(args.run, protocol, args.shard, args.shards, args.device)
    else:
        summarize(args.run, protocol)


if __name__ == "__main__":
    main()
