"""Apply the clean-calibrated 3D smoothing and threshold to paired MRI scores."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from calibrate_brats import load_inference_model, patient_metrics, sample_batch, write_json
from guided_diffusion.brats_volumes import BraTSVolumeSlices
from refine_brats_scores import smooth


@torch.inference_mode()
def evaluate(args, protocol, rule):
    patients = protocol["test"][args.shard::args.shards]
    if all((args.output / f"{p}.json").exists() for p in patients):
        return
    device = "cuda"
    model, diffusion = load_inference_model(protocol, device)
    dataset = BraTSVolumeSlices(protocol["volumes"], "holdout", 256)
    baseline = Path(protocol["baseline"]) / "test"
    offset = 0
    for patient, volume in dataset.volumes:
        indices = range(offset, offset + len(volume))
        offset += len(volume)
        target = args.output / f"{patient}.json"
        if patient not in patients or target.exists():
            continue
        truth = volume[:, -1] > 0
        print(f"{torch.cuda.get_device_name()} sampling {patient}", flush=True)
        patient_number = int(patient.rsplit("_", 1)[-1])
        torch.manual_seed(protocol["inference_seed"] + patient_number)
        mri_rng = torch.Generator(device="cpu").manual_seed(protocol["mri_seed"] + patient_number)
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, indices), batch_size=4)
        batches = []
        for images, _, _ in loader:
            noise = torch.randn(images.shape, dtype=images.dtype, generator=mri_rng)
            noise.masked_fill_(images == 0, 0.0)
            batches.append(sample_batch(model, diffusion,
                                        images.to(device) + args.level * noise.to(device),
                                        *truth.shape[-2:]))
        scores = [np.load(baseline / f"{patient}.npy", allow_pickle=False), np.concatenate(batches)]
        rows = []
        for index, level in enumerate((0., args.level)):
            before, = patient_metrics(patient, scores[index], truth, [protocol["threshold"]])
            old_rows = json.loads((args.source / "patients" / f"{patient}.json").read_text())
            reference = next(r for r in old_rows if r["mri_noise_sd"] == level)
            filtered = smooth(torch.from_numpy(scores[index]).cuda(), rule["width"]).cpu().numpy()
            after, = patient_metrics(patient, filtered, truth, [rule["threshold"]])
            rows.append(dict(after, mri_noise_sd=level, before_dice=reference["dice"],
                             replay_before_dice=before["dice"], smoothing_width=rule["width"]))
        write_json(target, rows)
        print(patient, [round(row["dice"], 5) for row in rows], flush=True)


def report(args, protocol):
    reports = [args.output / f"{p}.json" for p in protocol["test"]]
    missing = [path.stem for path in reports if not path.exists()]
    if missing:
        raise SystemExit(f"Missing {len(missing)} patients: {', '.join(missing)}")
    pairs = [json.loads(path.read_text()) for path in reports]
    rows = [row for pair in pairs for row in pair]
    with (args.output / "per_patient.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    groups = []
    for group in zip(*pairs):
        gains = [row["dice"] - row["replay_before_dice"] for row in group]
        groups.append(dict(mri_noise_sd=group[0]["mri_noise_sd"], patients=len(group),
                           smoothing_width=group[0]["smoothing_width"], threshold=group[0]["threshold"],
                           mean_postprocessing_gain=mean(gains),
                           **{f"mean_{k}": mean(row[k] for row in group)
                              for k in ("before_dice", "replay_before_dice", "dice", "iou", "recall",
                                        "false_positive_voxels", "false_negative_voxels")},
                           max_replay_dice_deviation=max(abs(row["before_dice"]-row["replay_before_dice"])
                                                         for row in group)))
    deltas = np.array([noisy["dice"] - clean["dice"] for clean, noisy in pairs])
    bootstrap = np.random.default_rng(2020).choice(deltas, (10000, len(deltas))).mean(axis=1)
    summary = dict(groups=groups, paired_noisy_minus_clean=float(deltas.mean()),
                   paired_delta_ci95=np.quantile(bootstrap, [.025, .975]).tolist())
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("infer", "report"))
    p.add_argument("source", type=Path)
    p.add_argument("selection", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--level", type=float, default=.50)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    protocol = json.loads((args.source / "protocol.json").read_text())
    rule = json.loads(args.selection.read_text())
    if args.level <= 0 or args.level not in protocol["levels"] or not 0 <= args.shard < args.shards:
        p.error("Use a previously evaluated positive noise level and a valid shard")
    if args.stage == "infer":
        evaluate(args, protocol, rule)
    else:
        report(args, protocol)


if __name__ == "__main__":
    main()
