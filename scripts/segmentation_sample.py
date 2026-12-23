"""Sample an ensemble of segmentation masks for each BraTS slice."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

import torch as th

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guided_diffusion import dist_util, logger
from guided_diffusion.bratsloader import BRATSDataset
from guided_diffusion.script_util import (
    add_dict_to_argparser,
    args_to_dict,
    create_model_and_diffusion,
    model_and_diffusion_defaults,
)


def main():
    parser = create_argparser()
    args = parser.parse_args()
    if min(args.num_samples, args.num_ensemble, args.batch_size) < 1:
        parser.error("num_samples, num_ensemble and batch_size must be positive")
    if not args.model_path:
        parser.error("--model_path is required")
    dataset = BRATSDataset(args.data_dir, image_size=args.image_size)
    if args.num_samples > len(dataset):
        parser.error(f"requested {args.num_samples} slices, but found {len(dataset)}")

    th.manual_seed(10)
    device = dist_util.dev()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.configure(dir=str(output_dir))
    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )
    model.load_state_dict(dist_util.load_state_dict(args.model_path, map_location="cpu"))
    model.to(device)
    if args.use_fp16:
        model.convert_to_fp16()
    model.eval()

    subset = th.utils.data.Subset(dataset, range(args.num_samples))
    loader = th.utils.data.DataLoader(subset, batch_size=args.batch_size)
    sample_fn = diffusion.ddim_sample_loop_known if args.use_ddim else diffusion.p_sample_loop_known
    for images, slice_ids in loader:
        images = images.to(device)
        conditioned = th.cat((images, th.zeros_like(images[:, :1])), dim=1)
        for member in range(args.num_ensemble):
            start = perf_counter()
            sample, _, _ = sample_fn(
                model, conditioned[:, -1:].shape, conditioned,
                clip_denoised=args.clip_denoised,
            )
            for mask, slice_id in zip(sample.cpu(), slice_ids):
                slice_dir = output_dir / slice_id
                slice_dir.mkdir(parents=True, exist_ok=True)
                th.save(mask, slice_dir / f"mask_{member:03d}.pt")
            logger.log(f"Saved {len(slice_ids)} masks in {perf_counter() - start:.2f} s")


def create_argparser():
    defaults = model_and_diffusion_defaults()
    defaults.update(
        data_dir="./data/testing",
        output_dir="./results",
        clip_denoised=True,
        num_samples=1,
        batch_size=1,
        use_ddim=False,
        model_path="",
        num_ensemble=5,
    )
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main()
