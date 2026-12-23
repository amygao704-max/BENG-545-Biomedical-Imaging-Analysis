"""Train and evaluate a conditional probabilistic U-Net on noisy BraTS MRI."""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from brats_mri_refiner import MRIRefiner, add_mri_noise, load_refiner
from calibrate_brats import write_json


class ProbabilisticUNet(MRIRefiner):
    latent_dim = 6

    def __init__(self):
        super().__init__()
        self.prior = nn.Sequential(nn.Linear(96, 32), nn.SiLU(), nn.Linear(32, 2 * self.latent_dim))
        self.posterior = nn.Sequential(nn.Linear(96 + 64, 64), nn.SiLU(), nn.Linear(64, 2 * self.latent_dim))
        self.condition = nn.Linear(self.latent_dim, 96, bias=False)

    def distributions(self, center, target=None):
        features = center.float().mean((-2, -1))
        prior = self.normal(self.prior(features))
        if target is None:
            return prior
        mask = F.adaptive_avg_pool2d(target, (8, 8)).flatten(1)
        return prior, self.normal(self.posterior(torch.cat((features, mask), dim=1)))

    @staticmethod
    def normal(params):
        mean, log_scale = params.float().chunk(2, dim=1)
        return torch.distributions.Normal(mean, log_scale.clamp(-5, 2).exp())

    def sample_mask(self, center, skips, size, latent):
        condition = self.condition(latent)[:, :, None, None]
        return self.decode(center + condition, skips, size)


def train(model, cases, volumes, args):
    model.train()
    data = [np.load(volumes / f"{case}.npy", mmap_mode="r") for case in cases]
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sampler = np.random.default_rng(args.seed)
    noise = torch.Generator(device="cuda").manual_seed(args.seed)
    running = np.zeros(3)
    for step in range(1, args.steps + 1):
        slices = []
        for index in sampler.choice(len(data), 2, replace=False):
            volume = data[index]
            depth = len(volume)
            indices = [sampler.integers(depth), *sampler.integers(depth // 5, depth - depth // 5, 3)]
            slices.append(volume[indices])
        batch = torch.from_numpy(np.concatenate(slices)).cuda()
        if sampler.random() < 0.5:
            batch = batch.flip(-2)
        images, target = batch[:, :4], batch[:, 4:5]
        images = add_mri_noise(images, args.noise_sd, noise)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            center, skips = model.encode(images)
            prior, posterior = model.distributions(center, target)
            logits = model.sample_mask(center, skips, images.shape[-2:], posterior.rsample()).float()
        probability = logits.sigmoid()
        dice = (2 * (probability * target).sum() + 1) / (probability.sum() + target.sum() + 1)
        kl = torch.distributions.kl_divergence(posterior, prior).sum(1).mean()
        reconstruction = F.binary_cross_entropy_with_logits(logits, target) + 1 - dice
        loss = reconstruction + 0.005 * min(1, step / 200) * kl
        loss.backward()
        optimizer.step()
        running += torch.stack((loss.detach(), dice.detach(), kl.detach())).cpu().numpy()
        if step % 100 == 0 or step == args.steps:
            if not np.isfinite(running).all():
                raise ValueError("Non-finite training metrics")
            loss_avg, dice_avg, kl_avg = running / ((step - 1) % 100 + 1)
            print(f"Step {step}/{args.steps}: loss={loss_avg:.4f} soft_dice={dice_avg:.4f} KL={kl_avg:.4f}", flush=True)
            running.fill(0)


def dice_from_counts(intersection, size):
    return torch.where(size > 0, 2 * intersection / size, 1.0)


@torch.inference_mode()
@torch.autocast("cuda", dtype=torch.bfloat16)
def evaluate(model, baseline, volume, case, args, example=False):
    noise_seed = 17021 + int(case.rsplit("_", 1)[-1])
    noise_generator = torch.Generator().manual_seed(noise_seed)
    latent_generator = torch.Generator(device="cuda").manual_seed(args.seed + noise_seed)
    # A sampled latent offset stays fixed through a patient's axial stack.
    offsets = torch.randn(args.samples, model.latent_dim, device="cuda", generator=latent_generator)
    pairs = torch.tensor(list(combinations(range(args.samples), 2)), device="cuda")
    intersections = torch.zeros(args.samples + 1, dtype=torch.long, device="cuda")
    predicted = torch.zeros_like(intersections)
    pair_intersections = torch.zeros(len(pairs), dtype=torch.long, device="cuda")
    truth_total = torch.zeros((), dtype=torch.long, device="cuda")
    disputed = torch.zeros_like(truth_total)
    union = torch.zeros_like(truth_total)
    plot_slice = int(np.argmax(np.count_nonzero(volume[:, -1], axis=(1, 2)))) if example else -1
    for start in range(0, len(volume), 8):
        batch = torch.from_numpy(volume[start:start + 8].copy())
        images = add_mri_noise(batch[:, :4], args.noise_sd, noise_generator).cuda()
        truth = batch[:, 4].cuda() > 0
        center, skips = model.encode(images)
        prior = model.distributions(center)
        masks = []
        for offset in offsets:
            latent = prior.loc + prior.scale * offset
            masks.append(model.sample_mask(center, skips, images.shape[-2:], latent)[:, 0] > 0)
        baseline_mask = baseline(images)[:, 0] > 0
        stack = torch.stack(masks + [baseline_mask])
        intersections += (stack & truth).sum((1, 2, 3))
        predicted += stack.sum((1, 2, 3))
        pair_intersections += (stack[pairs[:, 0]] & stack[pairs[:, 1]]).sum((1, 2, 3))
        votes = stack[:-1].sum(0)
        disputed += ((votes > 0) & (votes < args.samples)).sum()
        union += (votes > 0).sum()
        truth_total += truth.sum()
        if start <= plot_slice < start + len(batch):
            index = plot_slice - start
            repeated = baseline(images)[:, 0] > 0
            assert torch.equal(repeated, baseline_mask), "Repeated baseline output changed"
            save_example(args.output, case, plot_slice, images[index, 3].cpu().numpy(),
                         truth[index].cpu().numpy(), stack[:, index].cpu().numpy())
    values = dice_from_counts(intersections, predicted + truth_total)
    pairwise = dice_from_counts(pair_intersections, predicted[pairs].sum(1))
    return dict(patient=case, baseline_dice=values[-1].item(),
                mean_sample_dice=values[:-1].mean().item(),
                best_of_samples_dice=values[:-1].max().item(),
                worst_sample_dice=values[:-1].min().item(),
                mean_pairwise_dice=pairwise.mean().item(),
                disputed_union_fraction=(disputed / union.clamp_min(1)).item())


def save_example(output, case, slice_index, flair, truth, masks):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(10, 7), layout="constrained")
    # Include the most different pair, then fill the other panels by sample index.
    samples = masks[:-1]
    distances = np.count_nonzero(samples[:, None] ^ samples[None, :], axis=(2, 3))
    first, second = np.unravel_index(distances.argmax(), distances.shape)
    indices = list(dict.fromkeys([int(first), int(second), *range(len(samples))]))[:4]
    panels = [("Reference", truth), ("Deterministic U-Net", masks[-1])]
    panels += [(f"Sample {i + 1}", samples[i]) for i in indices]
    for axis, (title, mask) in zip(axes.flat, panels):
        axis.imshow(flair, cmap="gray", vmin=-1, vmax=3)
        if mask.any():
            axis.contour(mask.astype(float), levels=[0.5], colors=["#ff934f"], linewidths=0.9)
        axis.set_title(title)
        axis.axis("off")
    fig.suptitle(f"{case} · axial slice {slice_index} · same noisy FLAIR")
    fig.savefig(output / "same_input_samples.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--noise-sd", type=float, default=0.25)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=202012)
    args = parser.parse_args()
    if args.steps < 1 or args.samples < 4 or not np.isfinite(args.noise_sd) or args.noise_sd <= 0:
        parser.error("Use positive training steps and finite noise SD, and at least four samples")
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    selection = json.loads(args.selection.read_text())
    protocol = json.loads(Path(selection["source_protocol"]).read_text())
    volumes = Path(protocol["volumes"])
    manifest = json.loads((volumes / "split.json").read_text())
    cases = protocol["test"]
    test = set(cases)
    if len(cases) != 49 or len(test) != len(cases) or test & set(manifest["train"]) or not test <= set(manifest["holdout"]):
        raise ValueError("Expected the original held-out test split")
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = selection["refiner_checkpoint"]
    write_json(args.output / "protocol.json", dict(
        baseline_checkpoint=checkpoint, source_protocol=selection["source_protocol"],
        noise_sd=args.noise_sd, noise_seed_base=17021, seed=args.seed, steps=args.steps,
        lr=args.lr, samples=args.samples, latent_dim=ProbabilisticUNet.latent_dim,
        threshold=0.5, train_patients=len(manifest["train"]), test=cases,
        noise_support="Nonzero voxels in each standardized MRI channel",
        latent_sampling="Independent prior offsets per sample, shared through slices of each patient",
        postprocessing="None", precision="CUDA bfloat16 autocast",
    ))
    baseline = load_refiner(checkpoint, "cuda")
    model = ProbabilisticUNet().cuda()
    missing, unexpected = model.load_state_dict(baseline.state_dict(), strict=False)
    if unexpected or any(key.split(".")[0] not in {"prior", "posterior", "condition"} for key in missing):
        raise ValueError("Unexpected U-Net checkpoint mismatch")
    train(model, manifest["train"], volumes, args)
    model.eval()
    torch.save(model.state_dict(), args.output / "probabilistic_unet.pt")

    example_case = "BraTS20_Training_038"
    ordered = sorted(cases, key=lambda case: case != example_case)
    rows = []
    with (args.output / "test_per_patient.csv").open("x", newline="") as stream:
        for case in ordered:
            volume = np.load(volumes / f"{case}.npy", mmap_mode="r")
            row = evaluate(model, baseline, volume, case, args, example=case == example_case)
            if not rows:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            rows.append(row)
            print(case, {key: round(value, 4) for key, value in row.items() if key != "patient"}, flush=True)
    summary = {key: float(np.mean([row[key] for row in rows])) for key in rows[0] if key != "patient"}
    write_json(args.output / "test_summary.json", dict(patients=len(rows), **summary))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
