"""
Train a diffusion model on images.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guided_diffusion import dist_util, logger
from guided_diffusion.resample import create_named_schedule_sampler
from guided_diffusion.bratsloader import BRATSDataset
from guided_diffusion.brats_volumes import BraTSVolumeSlices, MODALITIES
from guided_diffusion.script_util import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    args_to_dict,
    add_dict_to_argparser,
)
import numpy as np
import torch as th
from torch.utils.data import default_collate
from guided_diffusion.train_util import TrainLoop


def collate_without_mri(samples):
    images, labels = default_collate(samples)
    return images.zero_(), labels


def main():
    parser = create_argparser()
    args = parser.parse_args()
    if min(args.batch_size, args.log_interval, args.save_interval) < 1:
        parser.error("batch_size, log_interval and save_interval must be positive")
    if min(args.lr_anneal_steps, args.max_steps) < 0:
        parser.error("lr_anneal_steps and max_steps cannot be negative")

    if args.modality and not args.volume_dir:
        parser.error("--modality requires --volume_dir")

    th.manual_seed(args.seed)
    np.random.seed(args.seed)
    logger.configure(dir=args.output_dir)

    logger.log("creating model and diffusion...")
    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )
    model.to(dist_util.dev())
    schedule_sampler = create_named_schedule_sampler(args.schedule_sampler, diffusion)

    logger.log("creating data loader...")
    if args.volume_dir:
        ds = BraTSVolumeSlices(args.volume_dir, "train", args.image_size, args.modality)
    else:
        ds = BRATSDataset(args.data_dir, test_flag=False, image_size=args.image_size)
    logger.log(f"Training slices: {len(ds)}; batch size: {args.batch_size}; "
               f"microbatch: {args.microbatch}; unconditional: {args.unconditional}; modality: {args.modality or 'all'}")
    datal = th.utils.data.DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_without_mri if args.unconditional else None,
    )

    logger.log("training...")
    TrainLoop(
        model=model,
        diffusion=diffusion,
        classifier=None,
        dataloader=datal,
        batch_size=args.batch_size,
        microbatch=args.microbatch,
        lr=args.lr,
        ema_rate=args.ema_rate,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        resume_checkpoint=args.resume_checkpoint,
        use_fp16=args.use_fp16,
        fp16_scale_growth=args.fp16_scale_growth,
        schedule_sampler=schedule_sampler,
        weight_decay=args.weight_decay,
        lr_anneal_steps=args.lr_anneal_steps,
        max_steps=args.max_steps,
    ).run_loop()


def create_argparser():
    defaults = dict(
        data_dir="./data/training",
        volume_dir="",
        output_dir="./results",
        schedule_sampler="uniform",
        lr=1e-4,
        weight_decay=0.0,
        lr_anneal_steps=0,
        max_steps=0,
        batch_size=1,
        seed=2020,
        microbatch=-1,  # -1 disables microbatches
        ema_rate="0.9999",  # comma-separated list of EMA values
        log_interval=100,
        save_interval=5000,
        resume_checkpoint='',#'"./results/pretrainedmodel.pt",
        use_fp16=False,
        fp16_scale_growth=1e-3,
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    conditioning = parser.add_mutually_exclusive_group()
    conditioning.add_argument("--modality", choices=MODALITIES[:-1])
    conditioning.add_argument("--unconditional", action="store_true",
                        help="Train on masks with all MRI input channels set to zero.")
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main()
