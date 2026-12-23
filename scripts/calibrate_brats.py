"""Calibrate a whole-tumor threshold and score a disjoint patient test set."""

import argparse
import csv
import json
import os
from pathlib import Path
import random
import statistics
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def write_json(path, value):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def prepare(run, volumes, checkpoint, unconditional=False, modality=None):
    manifest = json.loads((volumes / "split.json").read_text())
    holdout = set(manifest["holdout"])
    excluded = "BraTS20_Training_007"
    if len(holdout) != 74 or excluded not in holdout or holdout & set(manifest["train"]):
        raise ValueError("Expected the original 74 disjoint holdout patients, including case 007")
    patients = sorted(holdout - {excluded})
    random.Random(2021).shuffle(patients)
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / "protocol.json", {
        "checkpoint": str(checkpoint.resolve(strict=True)),
        "unconditional": unconditional,
        "modality": modality,
        "volumes": str(volumes.resolve(strict=True)),
        "excluded_patient": excluded,
        "split_seed": 2021,
        "inference_seed": 2020,
        "sampling": "25-step DDIM, five members, strict threshold then majority vote",
        "thresholds": [0.0, 0.5, 0.55, 0.6, 0.65, 0.7],
        "selection": "Maximum patient-mean 3D Dice, higher patient-mean recall on ties, then lower threshold",
        "calibration": sorted(patients[:24]),
        "test": sorted(patients[24:]),
    })


def patient_metrics(patient, score, truth, thresholds):
    if score.shape != truth.shape or not np.isfinite(score).all():
        raise ValueError(f"{patient}: invalid continuous score volume")
    rows = []
    labeled = int(truth.sum())
    for threshold in thresholds:
        pred = score > threshold
        tp = int((pred & truth).sum())
        predicted = int(pred.sum())
        total = predicted + labeled
        rows.append({
            "patient": patient,
            "threshold": threshold,
            "dice": 2 * tp / total if total else 1.0,
            "iou": tp / (total - tp) if total else 1.0,
            "recall": tp / labeled if labeled else 1.0,
            "false_positive_voxels": predicted - tp,
            "false_negative_voxels": labeled - tp,
        })
    return rows


def load_inference_model(protocol, device):
    import torch
    from guided_diffusion.script_util import create_model_and_diffusion, model_and_diffusion_defaults

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No CUDA device available")
    flags = model_and_diffusion_defaults()
    flags.update(image_size=256, num_channels=128, num_res_blocks=2, num_heads=1,
                 attention_resolutions="16", learn_sigma=True, use_scale_shift_norm=False,
                 diffusion_steps=1000, noise_schedule="linear", timestep_respacing="ddim25")
    model, diffusion = create_model_and_diffusion(**flags)
    model.load_state_dict(torch.load(protocol["checkpoint"], map_location="cpu", weights_only=True))
    return model.to(device).eval(), diffusion


def sample_batch(model, diffusion, images, height, width):
    import torch

    conditioned = torch.cat((images, torch.zeros_like(images[:, :1])), dim=1)
    top, left = (images.shape[-2] - height) // 2, (images.shape[-1] - width) // 2
    samples = []
    for _ in range(5):
        prediction, _, _ = diffusion.ddim_sample_loop_known(
            model, conditioned[:, -1:].shape, conditioned,
        )
        samples.append(prediction[:, 0, top:top + height, left:left + width])
    stack = torch.stack(samples)
    if not stack.isfinite().all():
        raise ValueError("Non-finite member prediction")
    return stack.median(dim=0).values.cpu().numpy()


def infer(protocol, run, split, shard, shards, device):
    import torch
    from guided_diffusion.brats_volumes import BraTSVolumeSlices

    if shards < 1 or not 0 <= shard < shards:
        raise ValueError("Invalid shard index")
    cases = protocol[split][shard::shards]
    thresholds = protocol["thresholds"]
    if split == "test":
        thresholds = [json.loads((run / "selection.json").read_text())["threshold"]]
    output = run / split
    output.mkdir(exist_ok=True)
    dataset = BraTSVolumeSlices(protocol["volumes"], "holdout", 256, protocol.get("modality"))
    offsets = {}
    offset = 0
    for patient, volume in dataset.volumes:
        offsets[patient] = offset, volume
        offset += len(volume)

    model = None
    for patient in cases:
        report = output / f"{patient}.json"
        if report.is_file():
            print(f"Already complete: {patient}", flush=True)
            continue
        offset, volume = offsets[patient]
        truth = volume[:, -1] > 0
        path = output / f"{patient}.npy"
        if not path.is_file():
            if model is None:
                model, diffusion = load_inference_model(protocol, device)
            torch.manual_seed(protocol["inference_seed"] + int(patient.rsplit("_", 1)[-1]))
            loader = torch.utils.data.DataLoader(
                torch.utils.data.Subset(dataset, range(offset, offset + len(volume))), batch_size=4,
            )
            h, w = truth.shape[-2:]
            batches = []
            print(f"Sampling {patient}: {len(volume)} slices", flush=True)
            with torch.inference_mode():
                for images, _, _ in loader:
                    if protocol.get("unconditional", False):
                        images.zero_()
                    batches.append(sample_batch(model, diffusion, images.to(device), h, w))
            # For an odd ensemble, thresholding its median exactly matches majority vote.
            score = np.concatenate(batches)
            temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
            with temporary.open("wb") as file:
                np.save(file, score, allow_pickle=False)
            temporary.replace(path)
        rows = patient_metrics(patient, np.load(path, mmap_mode="r", allow_pickle=False), truth, thresholds)
        write_json(report, rows)
        print(f"Saved {patient} scores and metrics", flush=True)


def summarize(protocol, run, split):
    rows = []
    thresholds = protocol["thresholds"]
    if split == "test":
        thresholds = [json.loads((run / "selection.json").read_text())["threshold"]]
    for case in protocol[split]:
        patient_rows = json.loads((run / split / f"{case}.json").read_text())
        if [row["threshold"] for row in patient_rows] != thresholds or any(
            row["patient"] != case for row in patient_rows
        ):
            raise ValueError(f"{case}: saved report does not match the protocol")
        rows.extend(patient_rows)
    summary = []
    for threshold in thresholds:
        members = [row for row in rows if row["threshold"] == threshold]
        summary.append({
            "threshold": threshold,
            "patients": len(members),
            "mean_dice": statistics.mean(row["dice"] for row in members),
            "median_dice": statistics.median(row["dice"] for row in members),
            "mean_iou": statistics.mean(row["iou"] for row in members),
            "mean_recall": statistics.mean(row["recall"] for row in members),
        })
    path = run / f"{split}_per_patient.csv"
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with temporary.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    write_json(run / f"{split}_summary.json", summary)
    if split == "calibration":
        best = max(summary, key=lambda row: (row["mean_dice"], row["mean_recall"], -row["threshold"]))
        write_json(run / "selection.json", best)
        print("Selected threshold:", best["threshold"])
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "calibration", "select", "test", "report"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--volumes", type=Path, default=Path("data/full/prepared-2020"))
    parser.add_argument("--checkpoint", type=Path, default=Path(
        "results/brats2020.Gn0VgQ/train-50000/emasavedmodel_0.9999_049999.pt"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    conditioning = parser.add_mutually_exclusive_group()
    conditioning.add_argument("--modality", choices=("t1", "t1ce", "t2", "flair"))
    conditioning.add_argument("--unconditional", action="store_true",
                        help="Prepare an evaluation with all MRI input channels set to zero.")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.run, args.volumes, args.checkpoint, args.unconditional, args.modality)
        return
    protocol = json.loads((args.run / "protocol.json").read_text())
    if args.stage in ("select", "report"):
        summarize(protocol, args.run, "calibration" if args.stage == "select" else "test")
    else:
        infer(protocol, args.run, args.stage, args.shard, args.shards, args.device)


if __name__ == "__main__":
    main()
