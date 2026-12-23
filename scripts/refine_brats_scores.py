"""Calibrate spatial averaging of diffusion scores and evaluate the locked rule."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from calibrate_brats import write_json


def smooth(scores, width):
    """Replicated-edge cubic box mean, evaluated as three separable 1D filters."""
    if width == 1:
        return scores
    data = scores[None, None]
    radius = width // 2
    for axis in range(3):
        pad = [0] * 6
        pad[axis * 2:axis * 2 + 2] = [radius, radius]
        kernel = [1] * 3
        kernel[2 - axis] = width
        data = F.avg_pool3d(F.pad(data, pad, mode="replicate"), kernel, stride=1)
    return data[0, 0]


def metrics(scores, truth, thresholds):
    n = truth.sum().item()
    rows = []
    for threshold in thresholds:
        mask = scores > threshold
        predicted = mask.sum().item()
        tp = (mask & truth).sum().item()
        total = predicted + n
        rows.append(dict(threshold=threshold, dice=2 * tp / total if total else 1.,
                         iou=tp / (total - tp) if total else 1., recall=tp / n if n else 1.,
                         fp=predicted - tp, fn=n - tp))
    return rows


def summarize(rows, width, threshold):
    group = [r for r in rows if (r["width"], r["threshold"]) == (width, threshold)]
    return dict(width=width, threshold=threshold, patients=len(group),
                **{k: np.mean([r[k] for r in group]).item() for k in ("dice", "iou", "recall", "fp", "fn")})


def save_rows(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def preview(path, volume, truth, baseline, refined, patient):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = int(truth.sum((1, 2)).argmax())
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.4))
    for ax, title, mask in zip(axes, ["FLAIR", "Ground truth", "Original", "Refined"],
                               [None, truth[z], baseline[z], refined[z]]):
        ax.imshow(volume[z, 3].T, cmap="gray", origin="lower", vmin=-1.5, vmax=3)
        if mask is not None and mask.any():
            ax.contour(mask.cpu().numpy().T, levels=[0.5], colors=["#f29f24"], linewidths=0.8)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"{patient}   |   axial slice {z}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.inference_mode()
def run(baseline, out):
    protocol = json.loads((baseline / "protocol.json").read_text())
    original = json.loads((baseline / "selection.json").read_text())["threshold"]
    print(torch.cuda.get_device_name(), flush=True)
    grid = {w: [t / 100 for t in range(10, 86, 5)] for w in (1, 3, 7, 11)}
    for split in ("calibration", "test"):
        rows = []
        for patient in protocol[split]:
            path = baseline / split / f"{patient}.npy"
            scores = torch.from_numpy(np.load(path)).cuda()
            volume = np.load(Path(protocol["volumes"]) / path.name, mmap_mode="r")
            truth = torch.from_numpy(volume[:, -1] > 0).cuda()
            if scores.shape != truth.shape or not torch.isfinite(scores).all():
                raise ValueError(f"Invalid scores for {patient}")
            for width, thresholds in grid.items():
                filtered = smooth(scores, width)
                rows.extend(dict(patient=patient, width=width, **r) for r in metrics(filtered, truth, thresholds))
            if split == "test" and patient == protocol[split][0]:
                preview(out / "test_example.png", volume, truth, scores > original,
                        smooth(scores, best["width"]) > best["threshold"], patient)
        save_rows(out / f"{split}_rows.csv", rows)
        summary = [summarize(rows, w, t) for w, ts in grid.items() for t in ts]
        if split == "calibration":
            best = max(summary, key=lambda r: (r["dice"], -r["width"], -r["threshold"]))
            write_json(out / "calibration_grid.json", summary)
            write_json(out / "selection.json", best)
            grid = {1: [original]}
            grid.setdefault(best["width"], [])
            if best["threshold"] not in grid[best["width"]]:
                grid[best["width"]].append(best["threshold"])
            print("Locked", best, flush=True)
        else:
            def series(w, t):
                return np.array([r["dice"] for r in rows if (r["width"], r["threshold"]) == (w, t)])
            delta = series(best["width"], best["threshold"]) - series(1, original)
            indices = np.random.default_rng(2020).integers(len(delta), size=(10000, len(delta)))
            result = dict(gpu=torch.cuda.get_device_name(), rules=summary, mean_delta=delta.mean().item(),
                          paired_ci95=np.quantile(delta[indices].mean(1), [.025, .975]).tolist(),
                          improved=int((delta > 0).sum()), worsened=int((delta < 0).sum()))
            write_json(out / "test_summary.json", result)
            print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.baseline, args.output)
