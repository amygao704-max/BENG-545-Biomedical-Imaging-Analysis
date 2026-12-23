"""Tune the conditional BraTS mask readout on saved patient score volumes."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from brats_holes import axial_hole_areas, holes_to_fill
from calibrate_brats import write_json
from refine_brats_scores import smooth

BASE = (7, 0.25, 0)
METRICS = ("dice", "recall", "fp", "fn", "enclosed_fn", "baseline_hole_fn_remaining")


def parameters(key):
    return dict(zip(("width", "threshold", "max_hole_area"), key))


def grid_rows(patient, truth, pred, areas, baseline_holes, width, threshold, caps):
    # A cap either fills a whole enclosed component or leaves it intact. Count
    # voxels once, then score all caps without relabelling or sampling again.
    inside = areas > 0
    sizes = areas[inside]
    targets = truth[inside]
    reference = baseline_holes[inside]
    missed_reference = np.count_nonzero(baseline_holes & ~pred)
    labeled = np.count_nonzero(truth)
    predicted = np.count_nonzero(pred)
    common = np.count_nonzero(pred & truth)
    for cap in caps:
        add = holes_to_fill(sizes, cap)
        hits = np.count_nonzero(targets & add)
        tp = common + hits
        n = predicted + np.count_nonzero(add)
        yield dict(patient=patient, **parameters((width, threshold, cap)),
                   dice=2 * tp / (n + labeled) if n + labeled else 1.,
                   recall=tp / labeled if labeled else 1., fp=n - tp, fn=labeled - tp,
                   enclosed_fn=np.count_nonzero(targets) - hits,
                   baseline_hole_fn_remaining=missed_reference - np.count_nonzero(reference & add))


def case_example(out, volume, truth, raw, baseline, selected):
    from scipy import ndimage
    import matplotlib.pyplot as plt

    z = 90
    actual = truth[z]
    labels, count = ndimage.label(actual)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:]
    region = labels == (1 + np.argsort(sizes)[-2]) if count >= 2 else np.zeros_like(actual)
    panels = [("Reference", actual), ("Original", raw[z]), ("Previous", baseline[z]),
              ("Selected", selected[z])]
    details = {}
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.5), constrained_layout=True)
    for ax, (name, mask) in zip(axes, panels):
        holes = axial_hole_areas(mask[None])[0] > 0
        details[name] = dict(enclosed_fn=int(np.count_nonzero(holes & actual)),
                             second_region_detected=int(np.count_nonzero(region & mask)),
                             second_region_size=int(region.sum()))
        ax.imshow(volume[z, 3].T, cmap="gray", origin="lower", vmin=-1.5, vmax=3)
        ax.contour(actual.T, levels=[0.5], colors="lime", linewidths=0.65)
        if name != "Reference" and mask.any():
            ax.contour(mask.T, levels=[0.5], colors="#ff931f", linewidths=0.8)
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle("BraTS 038, axial slice 90   |   green: reference   orange: prediction")
    fig.savefig(out / "case-038.png", dpi=160)
    plt.close(fig)
    write_json(out / "case-038.json", details)


def save_table(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def evaluate(args, protocol, split, grid, selected=None):
    from apply_brats_readout import export_mask

    rows = []
    masks = args.output / "masks"
    if selected is not None and args.references:
        masks.mkdir()
    for case in protocol[split]:
        score_path = args.scores / split / f"{case}.npy"
        scores = torch.from_numpy(np.load(score_path, allow_pickle=False)).cuda()
        volume = np.load(Path(protocol["volumes"]) / score_path.name, mmap_mode="r")
        truth = volume[:, -1] > 0
        if tuple(scores.shape) != truth.shape or not torch.isfinite(scores).all():
            raise ValueError(f"Invalid score volume for {case}")
        base_scores = smooth(scores, BASE[0])
        base_mask = (base_scores > BASE[1]).cpu().numpy()
        base_areas = axial_hole_areas(base_mask)
        baseline_holes = (base_areas > 0) & truth
        for width in sorted({k[0] for k in grid}):
            filtered = base_scores if width == BASE[0] else smooth(scores, width)
            for threshold in sorted({t for w, t, cap in grid if w == width}):
                if (width, threshold) == BASE[:2]:
                    pred, areas = base_mask, base_areas
                else:
                    pred = (filtered > threshold).cpu().numpy()
                    areas = axial_hole_areas(pred)
                caps = sorted(a for w, t, a in grid if (w, t) == (width, threshold))
                rows.extend(grid_rows(case, truth, pred, areas, baseline_holes, width, threshold, caps))
                if selected and selected[:2] == (width, threshold) and case == "BraTS20_Training_038":
                    case_example(args.output, volume, truth, (scores > 0.70).cpu().numpy(), base_mask,
                                 pred | holes_to_fill(areas, selected[2]))
        if selected is not None and args.references:
            ref, = args.references.glob(f"**/{case}_flair.nii*")
            export_mask(score_path, ref, parameters(selected), masks / f"{case}_whole_tumor.nii.gz", "cuda")
        print(split, case, flush=True)
    save_table(args.output / f"{split}_per_patient.csv", rows)
    summary = {}
    for key in sorted(grid):
        group = [r for r in rows if (r["width"], r["threshold"], r["max_hole_area"]) == key]
        summary[key] = dict(**parameters(key), patients=len(group),
                            **{m: mean(r[m] for r in group) for m in METRICS})
    write_json(args.output / f"{split}_summary.json", list(summary.values()))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, help="Existing threshold-calibration directory")
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--widths", nargs="+", type=int, default=[7, 9])
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.225, 0.25, 0.275])
    parser.add_argument("--max-hole-areas", nargs="+", type=int, default=[0, 32, 128, 512, -1])
    parser.add_argument("--references", type=Path, help="Raw MRI root for exporting native-space test masks")
    args = parser.parse_args()
    if (any(w < 1 or w % 2 == 0 for w in args.widths)
            or not np.isfinite(args.thresholds).all() or min(args.max_hole_areas) < -1):
        parser.error("Use positive odd widths, finite thresholds and caps >= -1")
    protocol = json.loads((args.scores / "protocol.json").read_text())
    manifest = json.loads((Path(protocol["volumes"]) / "split.json").read_text())
    cal, test = (set(protocol[s]) for s in ("calibration", "test"))
    if (protocol.get("unconditional") or not cal or not test or cal & test
            or len(cal) != len(protocol["calibration"]) or len(test) != len(protocol["test"])
            or not (cal | test) <= set(manifest["holdout"]) or (cal | test) & set(manifest["train"])):
        raise ValueError("Expected disjoint held-out patients for the conditioned model")
    print(torch.cuda.get_device_name(), flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    grid = {(w, t, a) for w in args.widths for t in args.thresholds for a in args.max_hole_areas} | {BASE}
    cal_scores = evaluate(args, protocol, "calibration", grid)
    base = cal_scores[BASE]
    eligible = [k for k, r in cal_scores.items() if r["dice"] >= base["dice"]
                and r["enclosed_fn"] < base["enclosed_fn"]
                and r["baseline_hole_fn_remaining"] < base["enclosed_fn"]]
    best = max(eligible, key=lambda k: (cal_scores[k]["dice"], -cal_scores[k]["enclosed_fn"],
                                        -cal_scores[k]["fp"])) if eligible else BASE
    write_json(args.output / "selection.json", dict(**cal_scores[best], checkpoint=protocol["checkpoint"],
               source_protocol=str((args.scores / "protocol.json").resolve())))
    print("Selected", cal_scores[best], flush=True)
    evaluate(args, protocol, "test", {BASE, best}, selected=best)


if __name__ == "__main__":
    main()
