"""Compute patient-level whole-tumor Dice and IoU on reserved BraTS volumes."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guided_diffusion import dist_util
from guided_diffusion.brats_volumes import BraTSVolumeSlices
from guided_diffusion.script_util import (
    add_dict_to_argparser,
    args_to_dict,
    create_model_and_diffusion,
    model_and_diffusion_defaults,
)


def main():
    defaults = model_and_diffusion_defaults()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume_dir", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_ensemble", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2020)
    add_dict_to_argparser(parser, defaults)
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_ensemble < 1 or args.num_ensemble % 2 == 0:
        parser.error("Use a positive batch size and a positive odd ensemble size")

    torch.manual_seed(args.seed)
    device = dist_util.dev()
    dataset = BraTSVolumeSlices(args.volume_dir, "holdout", args.image_size)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size)
    model, diffusion = create_model_and_diffusion(**args_to_dict(args, defaults))
    model.load_state_dict(dist_util.load_state_dict(args.model_path, map_location="cpu"))
    model.to(device)
    if args.use_fp16:
        model.convert_to_fp16()
    model.eval()

    counts = defaultdict(lambda: [0, 0, 0])
    with torch.no_grad():
        for batch_index, (images, target, cases) in enumerate(loader):
            images, target = images.to(device), target.to(device)
            conditioned = torch.cat((images, torch.zeros_like(images[:, :1])), dim=1)
            votes = torch.zeros_like(target, dtype=torch.int32)
            height, width = target.shape[-2:]
            top, left = (args.image_size - height) // 2, (args.image_size - width) // 2
            for _ in range(args.num_ensemble):
                mask, _, _ = diffusion.ddim_sample_loop_known(
                    model, conditioned[:, -1:].shape, conditioned
                )
                if not mask.isfinite().all():
                    raise ValueError(f"Non-finite predictions at evaluation batch {batch_index}")
                votes += mask[..., top:top + height, left:left + width] > 0
            pred = votes > args.num_ensemble // 2
            dims = (1, 2, 3)
            batch_counts = torch.stack(((pred & target).sum(dims), pred.sum(dims), target.sum(dims)), dim=1)
            for case, values in zip(cases, batch_counts.tolist()):
                for index, value in enumerate(values):
                    counts[case][index] += value
            if batch_index % 100 == 0:
                print(f"Evaluated {batch_index + 1}/{len(loader)} batches", flush=True)

    rows = []
    for case, (intersection, predicted, labeled) in sorted(counts.items()):
        total = predicted + labeled
        rows.append({
            "patient": case,
            "dice": 2 * intersection / total if total else 1.0,
            "iou": intersection / (total - intersection) if total else 1.0,
            "predicted_voxels": predicted,
            "label_voxels": labeled,
        })
    summary = {
        "patients": len(rows),
        "slices": len(dataset),
        "mean_dice": statistics.mean(row["dice"] for row in rows),
        "median_dice": statistics.median(row["dice"] for row in rows),
        "mean_iou": statistics.mean(row["iou"] for row in rows),
        "checkpoint": args.model_path,
        "sampler": "DDIM",
        "sampling_steps": diffusion.num_timesteps,
        "ensemble": args.num_ensemble,
        "seed": args.seed,
    }
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "per_patient.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
