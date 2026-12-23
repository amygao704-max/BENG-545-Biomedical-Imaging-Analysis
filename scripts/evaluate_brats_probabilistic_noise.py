"""Evaluate both frozen BraTS U-Nets at specified MRI noise levels."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from brats_mri_refiner import load_refiner
from calibrate_brats import write_json
from train_brats_probabilistic_unet import ProbabilisticUNet, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("levels", type=float, nargs="+")
    args = parser.parse_args()
    if len(set(args.levels)) != len(args.levels) or any(
        not np.isfinite(level) or level < 0 for level in args.levels
    ):
        parser.error("Provide distinct, finite, nonnegative noise levels")

    config = json.loads((args.run / "protocol.json").read_text())
    protocol = json.loads(Path(config["source_protocol"]).read_text())
    cases = protocol["test"]
    if cases != config["test"]:
        raise ValueError("Expected the original test patient order")
    volumes = Path(protocol["volumes"])
    args.samples = config["samples"]
    args.seed = config["seed"]
    torch.backends.cudnn.allow_tf32 = True

    baseline = load_refiner(config["baseline_checkpoint"], "cuda")
    checkpoint = args.run / "probabilistic_unet.pt"
    model = ProbabilisticUNet().cuda()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", dict(
        reference_run=str(args.run.resolve()), reference_protocol=config,
        noise_levels=args.levels, checkpoint=str(checkpoint.resolve()),
        gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
    ))
    print(torch.cuda.get_device_name(), flush=True)

    summaries = []
    for level in args.levels:
        args.noise_sd = level
        print(f"Evaluating MRI noise SD {level:g}", flush=True)
        rows = []
        with (args.output / f"test_sd_{level:g}.csv").open("x", newline="") as stream:
            for case in cases:
                volume = np.load(volumes / f"{case}.npy", mmap_mode="r")
                row = evaluate(model, baseline, volume, case, args)
                if not rows:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                rows.append(row)
                if len(rows) % 10 == 0:
                    print(f"SD {level:g}: {len(rows)}/{len(cases)} patients", flush=True)
        summary = {key: mean(row[key] for row in rows) for key in rows[0] if key != "patient"}
        summaries.append(dict(noise_sd=level, patients=len(rows), **summary))
        write_json(args.output / "test_summary.json", summaries)
        print(summaries[-1], flush=True)


if __name__ == "__main__":
    main()
