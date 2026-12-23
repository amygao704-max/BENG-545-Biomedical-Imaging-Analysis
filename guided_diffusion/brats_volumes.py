"""Prepare and load patient-level BraTS data for the 2D segmentation model."""

import json
from pathlib import Path
import random
import re

import nibabel as nib
import numpy as np
import torch
from torch.nn.functional import pad

MODALITIES = ("t1", "t1ce", "t2", "flair", "seg")
PATTERN = re.compile(r"(BraTS20_Training_\d+)_(t1|t1ce|t2|flair|seg)\.nii(?:\.gz)?$")


def prepare(source, output, expected_patients, seed):
    cases = {}
    for path in Path(source).rglob("*.nii*"):
        match = PATTERN.fullmatch(path.name)
        if match:
            case, modality = match.groups()
        elif path.parent.name == "BraTS20_Training_355" and path.name in (
            "W39_1998.09.19_Segm.nii", "W39_1998.09.19_Segm.nii.gz",
        ):
            case, modality = path.parent.name, "seg"
        else:
            continue
        if modality in cases.setdefault(case, {}):
            raise ValueError(f"Duplicate {case}/{modality}")
        cases[case][modality] = path
    if expected_patients < 2 or len(cases) != expected_patients:
        raise ValueError(f"Expected {expected_patients} patients, found {len(cases)}")
    for case, files in cases.items():
        missing = set(MODALITIES) - files.keys()
        if missing:
            raise ValueError(f"{case}: missing {sorted(missing)}")
    ids = sorted(cases)
    random.Random(seed).shuffle(ids)
    count = max(1, round(len(ids) * 0.2))
    splits = {"train": sorted(ids[count:]), "holdout": sorted(ids[:count]), "seed": seed}

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for index, case in enumerate(sorted(cases), start=1):
        images = [nib.load(cases[case][key]) for key in MODALITIES]
        reference = images[0]
        if len(reference.shape) != 3 or any(
            image.shape != reference.shape or not np.allclose(image.affine, reference.affine)
            for image in images
        ):
            raise ValueError(f"{case}: mismatched modality grids")
        volume = np.stack([image.get_fdata(dtype=np.float32).transpose(2, 0, 1)
                           for image in images], axis=1)
        if not np.isfinite(volume).all():
            raise ValueError(f"{case}: non-finite values")
        for channel in range(len(MODALITIES) - 1):
            mri = volume[:, channel]
            foreground = mri != 0
            values = mri[foreground]
            if values.size:
                mri[foreground] = (values - values.mean()) / max(values.std(), 1e-6)
        volume[:, -1] = volume[:, -1] > 0
        np.save(output / f"{case}.npy", volume, allow_pickle=False)
        if index % 25 == 0 or index == len(cases):
            print(f"Prepared {index}/{len(cases)} patients", flush=True)
    (output / "split.json").write_text(json.dumps(splits, indent=2) + "\n")


class BraTSVolumeSlices(torch.utils.data.Dataset):
    def __init__(self, directory, split, image_size, modality=None):
        self.channel = MODALITIES[:-1].index(modality) if modality is not None else None
        directory = Path(directory)
        manifest = json.loads((directory / "split.json").read_text())
        if set(manifest["train"]) & set(manifest["holdout"]):
            raise ValueError("Training and holdout patient lists overlap")
        self.volumes = []
        self.slices = []
        self.image_size = image_size
        self.split = split
        for case in manifest[split]:
            volume = np.load(directory / f"{case}.npy", mmap_mode="r", allow_pickle=False)
            if volume.ndim != 4 or volume.shape[1] != len(MODALITIES):
                raise ValueError(f"{case}: expected [Z, 5, H, W]")
            if max(volume.shape[-2:]) > image_size:
                raise ValueError(f"{case}: --image_size must cover the original slice")
            self.slices.extend((len(self.volumes), z) for z in range(len(volume)))
            self.volumes.append((case, volume))
        if not self.slices:
            raise ValueError(f"Empty patient split: {split}")

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, index):
        volume_index, z = self.slices[index]
        case, volume = self.volumes[volume_index]
        if self.channel is None:
            data = torch.from_numpy(volume[z].copy())
        else:
            data = torch.zeros(volume.shape[1:], dtype=torch.float32)
            data[self.channel] = torch.from_numpy(volume[z, self.channel].copy())
            data[-1] = torch.from_numpy(volume[z, -1].copy())
        h, w = data.shape[-2:]
        dh, dw = self.image_size - h, self.image_size - w
        images = pad(data[:-1], (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2))
        if self.split == "train":
            return images, pad(data[-1:], (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2))
        return images, data[-1:].bool(), case
