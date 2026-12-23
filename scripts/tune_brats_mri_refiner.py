"""Train small MRI refiners on training patients and tune their diffusion fusion on calibration patients."""
import argparse
import json
from pathlib import Path
from statistics import mean

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from apply_brats_readout import write_native_mask
from brats_mri_refiner import MRIRefiner, fused_mask, predict_mri
from calibrate_brats import write_json
from refine_brats_scores import smooth
from tune_brats_holes import case_example, save_table


def train(args, cases, volumes):
    rates = args.learning_rates
    networks, optimizers = [], []
    for lr in rates:
        torch.manual_seed(args.seed)
        model = MRIRefiner().cuda()
        networks.append(model)
        optimizers.append(torch.optim.AdamW(model.parameters(), lr=lr))
    rng = np.random.default_rng(args.seed)
    arrays = [np.load(volumes / f"{case}.npy", mmap_mode="r") for case in cases]
    for step in range(args.steps):
        # Same two patients, axial slices and augmentation for every learning rate.
        slices = []
        for index in rng.choice(len(arrays), 2, replace=False):
            volume = arrays[index]
            depth = len(volume)
            indices = [rng.integers(depth), *rng.integers(depth // 5, depth - depth // 5, 3)]
            slices.append(volume[indices])
        batch = torch.from_numpy(np.concatenate(slices)).cuda()
        if rng.random() < 0.5:
            batch = batch.flip(-2)
        images, target = batch[:, :4], batch[:, 4:5]
        for model, opt in zip(networks, optimizers):
            opt.zero_grad(set_to_none=True)
            logits = model(images)
            p = logits.sigmoid()
            dice = (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)
            loss = F.binary_cross_entropy_with_logits(logits, target) + 1 - dice
            if not loss.isfinite():
                raise ValueError("Non-finite training loss")
            loss.backward()
            opt.step()
        if (step + 1) % 100 == 0:
            print("Training step", step + 1, flush=True)
    for i, model in enumerate(networks):
        model.eval()
        torch.save(model.state_dict(), args.output / f"refiner-{i}.pt")
    return networks


@torch.inference_mode()
def evaluate(args, protocol, rule, split, grid, networks, winner=None):
    rows = []
    if winner is not None:
        (args.output / "masks").mkdir()
    for case in protocol[split]:
        volume = np.load(Path(protocol["volumes"]) / f"{case}.npy", mmap_mode="r")
        scores = torch.from_numpy(np.load(args.scores / split / f"{case}.npy")).cuda()
        truth = volume[:, -1] > 0
        if tuple(scores.shape) != truth.shape or not scores.isfinite().all():
            raise ValueError(f"Invalid scores for {case}")
        filtered = smooth(scores, rule["width"])
        previous = fused_mask(filtered, None, rule)
        for index in sorted({i for i, w in grid}):
            probs = predict_mri(networks[index], volume, "cuda") if index >= 0 else None
            for i, weight in grid:
                if i != index:
                    continue
                mask = fused_mask(filtered, probs, dict(rule, mri_weight=weight)) if weight else previous
                tp = int(np.count_nonzero(mask & truth))
                n, labeled = int(mask.sum()), int(truth.sum())
                rows.append(dict(patient=case, index=index, mri_weight=weight,
                                 dice=2 * tp / (n + labeled) if n + labeled else 1.,
                                 recall=tp / labeled if labeled else 1., fp=n - tp, fn=labeled - tp))
                if winner == (index, weight):
                    ref, = args.references.glob(f"**/{case}_flair.nii*")
                    write_native_mask(mask, nib.load(ref), args.output / "masks" / f"{case}_whole_tumor.nii.gz")
                    if case == "BraTS20_Training_038":
                        case_example(args.output, volume, truth, (scores > .70).cpu().numpy(), previous, mask)
        print(split, case, flush=True)
    save_table(args.output / f"{split}_per_patient.csv", rows)
    summary = {}
    for index, weight in grid:
        group = [r for r in rows if (r["index"], r["mri_weight"]) == (index, weight)]
        summary[index, weight] = dict(index=index, mri_weight=weight, patients=len(group),
                                      learning_rate=args.learning_rates[index] if index >= 0 else None,
                                      **{m: mean(r[m] for r in group) for m in ("dice", "recall", "fp", "fn")})
    write_json(args.output / f"{split}_summary.json", list(summary.values()))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("readout", type=Path, help="Calibration-selected hole rule with source_protocol")
    p.add_argument("output", type=Path)
    p.add_argument("--references", type=Path, default=Path("data/full/raw-original"))
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--learning-rates", nargs="+", type=float, default=[0.001, 0.0003])
    p.add_argument("--mri-weights", nargs="+", type=float, default=[0.25, 0.5, 0.75])
    p.add_argument("--seed", type=int, default=202012)
    args = p.parse_args()
    if (args.steps < 1 or not all(np.isfinite(v) and v > 0 for v in args.learning_rates)
            or not all(0 < w < 1 for w in args.mri_weights)):
        p.error("Use positive finite learning rates, positive steps and MRI weights strictly between 0 and 1")
    print(torch.cuda.get_device_name(), flush=True)
    torch.backends.cudnn.allow_tf32 = True
    rule = json.loads(args.readout.read_text())
    source = Path(rule["source_protocol"])
    args.scores = source.parent
    protocol = json.loads(source.read_text())
    volumes = Path(protocol["volumes"])
    manifest = json.loads((volumes / "split.json").read_text())
    cal, test = (set(protocol[s]) for s in ("calibration", "test"))
    if (not cal or not test or cal & test or (cal | test) & set(manifest["train"])
            or not (cal | test) <= set(manifest["holdout"]) or protocol.get("unconditional")
            or rule.get("mri_weight", 0) or rule["checkpoint"] != protocol["checkpoint"]
            or len(cal) != len(protocol["calibration"]) or len(test) != len(protocol["test"])):
        raise ValueError("Expected a matching conditional readout and disjoint patient splits")
    args.output.mkdir(parents=True, exist_ok=False)
    networks = train(args, manifest["train"], volumes)
    baseline = (-1, 0.)
    grid = [baseline] + [(i, w) for i in range(len(networks)) for w in sorted(set(args.mri_weights))]
    cal = evaluate(args, protocol, rule, "calibration", grid, networks)
    eligible = [k for k in grid if cal[k]["recall"] >= cal[baseline]["recall"]]
    winner = max(eligible, key=lambda k: (cal[k]["dice"], -k[1]))
    index, weight = winner
    selection = {k: rule[k] for k in ("width", "threshold", "max_hole_area", "checkpoint", "source_protocol")}
    selection.update(cal[winner], refiner_checkpoint=str((args.output / f"refiner-{index}.pt").resolve())
                     if weight else None, steps=args.steps, seed=args.seed)
    write_json(args.output / "selection.json", selection)
    print("Selected", selection, flush=True)
    evaluate(args, protocol, rule, "test", list(dict.fromkeys([baseline, winner])), networks, winner)


if __name__ == "__main__":
    main()
