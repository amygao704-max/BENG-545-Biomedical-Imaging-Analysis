"""Compare both 50k EMA branches with paired seeds on seven prespecified slices per patient."""
import argparse
import csv
import json
from pathlib import Path
import statistics

import numpy as np
import torch

from calibrate_brats import load_inference_model, patient_metrics, sample_batch, write_json
from guided_diffusion.brats_volumes import BraTSVolumeSlices


@torch.inference_mode()
def score_branch(branch, protocol, patients, offsets, dataset, thresholds):
    model, diffusion = load_inference_model(protocol, "cuda")
    rows = []
    for patient in patients:
        offset, volume = offsets[patient]
        indices = list(range(7, len(volume), 24))
        if len(indices) != 7:
            raise ValueError(f"{patient}: unexpected depth")
        truth = volume[indices, -1] > 0
        images = torch.stack([dataset[offset + i][0] for i in indices]).cuda()
        if branch == "unconditional":
            images.zero_()
        torch.manual_seed(protocol["inference_seed"] + int(patient.rsplit("_", 1)[1]))
        scores = np.concatenate([sample_batch(model, diffusion, batch, *truth.shape[-2:])
                                 for batch in images.split(4)])
        for row in patient_metrics(patient, scores, truth, thresholds):
            rows.append(dict(branch=branch, **row))
    return rows


def save_rows(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def group_stats(rows, branch, threshold):
    group = sorted((r for r in rows if r["branch"] == branch and r["threshold"] == threshold),
                   key=lambda r: r["patient"])
    stats = {k: statistics.mean(r[k] for r in group)
             for k in ("dice", "recall", "false_positive_voxels", "false_negative_voxels")}
    return dict(branch=branch, threshold=threshold, patients=len(group), **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("conditioned", type=Path)
    parser.add_argument("unconditional", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    protocols = {branch: json.loads(getattr(args, branch).read_text())
                 for branch in ("conditioned", "unconditional")}
    reference = protocols["conditioned"]
    other = protocols["unconditional"]
    if (not other.get("unconditional") or reference.get("unconditional")
            or any(p.get("modality") for p in protocols.values())
            or any(reference[k] != other[k] for k in ("test", "calibration", "inference_seed", "volumes", "thresholds"))):
        raise ValueError("Expected matched full-MRI and zero-MRI protocols")
    cal, test = (set(reference[s]) for s in ("calibration", "test"))
    data = BraTSVolumeSlices(reference["volumes"], "holdout", 256)
    if len(cal) != 24 or len(test) != 49 or cal & test:
        raise ValueError("Unexpected cohort")
    offsets = {}
    offset = 0
    for case, volume in data.volumes:
        offsets[case] = (offset, volume)
        offset += len(volume)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json",
               dict(conditioned=str(args.conditioned.resolve()), unconditional=str(args.unconditional.resolve()),
                    reference_threshold=0.7, indices=list(range(7,155,24)), thresholds=reference["thresholds"],
                    selection="Max calibration mean patient Dice, then higher recall, then lower threshold",
                    gpu=torch.cuda.get_device_name(), calibration=reference["calibration"], test=reference["test"]))
    settings = {b: reference["thresholds"] for b in protocols}
    for split in ("calibration", "test"):
        rows = []
        for branch, protocol in protocols.items():
            rows.extend(score_branch(branch, protocol, reference[split], offsets, data, settings[branch]))
        save_rows(args.output / f"{split}_per_patient.csv", rows)
        summaries = [group_stats(rows, b, t) for b, grid in settings.items() for t in grid]
        write_json(args.output / f"{split}_summary.json", summaries)
        if split == "calibration":
            best = {b: max((s for s in summaries if s["branch"] == b),
                           key=lambda s: (s["dice"], s["recall"], -s["threshold"])) for b in protocols}
            write_json(args.output / "selection.json", best)
            settings = {b: sorted({0.7, best[b]["threshold"]}) for b in protocols}


if __name__ == "__main__":
    main()
