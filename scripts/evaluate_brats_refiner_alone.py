"""Measure the four-MRI refiner alone, using its frozen fusion checkpoint and hole rule."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from brats_holes import axial_hole_areas, holes_to_fill
from brats_mri_refiner import load_refiner, predict_mri
from calibrate_brats import write_json


def evaluate(model, protocol, split, thresholds, hole_cap, device):
    rows = []
    for patient in protocol[split]:
        volume = np.load(Path(protocol["volumes"]) / f"{patient}.npy", mmap_mode="r")
        truth = volume[:, -1] > 0
        probabilities = predict_mri(model, volume, device).cpu().numpy()
        for threshold in thresholds:
            mask = probabilities > threshold
            if hole_cap:
                mask |= holes_to_fill(axial_hole_areas(mask), hole_cap)
            tp = int(np.count_nonzero(mask & truth))
            fp, fn = int(mask.sum()) - tp, int(truth.sum()) - tp
            rows.append(dict(patient=patient, threshold=threshold, dice=2*tp/(2*tp+fp+fn),
                             recall=tp/(tp+fn), fp=fp, fn=fn))
    return rows


def save_rows(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, threshold):
    group = [r for r in rows if r["threshold"] == threshold]
    return dict(threshold=threshold, patients=len(group),
                **{k: mean(r[k] for r in group) for k in ("dice", "recall", "fp", "fn")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    source = json.loads(args.selection.read_text())
    protocol = json.loads(Path(source["source_protocol"]).read_text())
    train = set(json.loads((Path(protocol["volumes"]) / "split.json").read_text())["train"])
    cal, test = (set(protocol[k]) for k in ("calibration", "test"))
    if (len(cal), len(test)) != (24, 49) or cal & test or (cal | test) & train:
        raise ValueError("Expected disjoint original patient splits")
    args.output.mkdir(parents=True, exist_ok=False)
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
    fixed = 0.5
    write_json(args.output / "protocol.json",
               dict(source=str(args.selection.resolve()), checkpoint=source["refiner_checkpoint"],
                    max_hole_area=source["max_hole_area"], thresholds=thresholds, fixed=fixed,
                    selection="Max calibration patient mean Dice, then closest to 0.5, then lower threshold",
                    device=args.device, calibration=protocol["calibration"], test=protocol["test"]))
    model = load_refiner(source["refiner_checkpoint"], args.device)
    cal_rows = evaluate(model, protocol, "calibration", thresholds, source["max_hole_area"], args.device)
    save_rows(args.output / "calibration_per_patient.csv", cal_rows)
    summaries = [summarize(cal_rows, t) for t in thresholds]
    best = max(summaries, key=lambda r: (r["dice"], -abs(r["threshold"]-fixed), -r["threshold"]))
    write_json(args.output / "selection.json", dict(selected=best, candidates=summaries))
    tested = sorted({fixed, best["threshold"]})
    rows = evaluate(model, protocol, "test", tested, source["max_hole_area"], args.device)
    save_rows(args.output / "test_per_patient.csv", rows)
    write_json(args.output / "test_summary.json", [summarize(rows, t) for t in tested])


if __name__ == "__main__":
    main()
