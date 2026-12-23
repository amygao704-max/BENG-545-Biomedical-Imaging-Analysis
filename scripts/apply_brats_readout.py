"""Convert a median diffusion score volume [Z, X, Y] to a native-grid BraTS mask."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from refine_brats_scores import smooth
from brats_mri_refiner import fused_mask, load_refiner, predict_mri


@torch.inference_mode()
def export_mask(scores_path, reference_path, selection, output, device="cpu", mri_volume=None):
    if output.exists():
        raise FileExistsError(output)
    reference = nib.load(reference_path)
    scores = torch.from_numpy(np.load(scores_path, allow_pickle=False)).to(device)
    width, threshold = selection["width"], selection["threshold"]
    if not isinstance(width, int) or width < 1 or width % 2 == 0 or not np.isfinite(threshold):
        raise ValueError("Expected an odd positive width and a finite threshold")
    if scores.ndim != 3 or tuple(scores.shape[1:]) + (scores.shape[0],) != reference.shape:
        raise ValueError("Scores must match the native MRI grid after the Z, X, Y to X, Y, Z transpose")
    if not torch.isfinite(scores).all():
        raise ValueError("Score volume contains non-finite values")
    probabilities = None
    if selection.get("mri_weight", 0):
        if mri_volume is None:
            raise ValueError("The selected MRI branch requires --mri-volume")
        model = load_refiner(selection["refiner_checkpoint"], device)
        probabilities = predict_mri(model, np.load(mri_volume, mmap_mode="r"), device)
    mask = fused_mask(smooth(scores, width), probabilities, selection)
    write_native_mask(mask, reference, output)


def write_native_mask(mask, reference, output):
    if output.exists():
        raise FileExistsError(output)
    if tuple(mask.shape[1:]) + (mask.shape[0],) != reference.shape:
        raise ValueError("Mask and MRI reference grids differ")
    mask = mask.astype(np.uint8).transpose(1, 2, 0)
    result = nib.Nifti1Image(mask, reference.affine, reference.header.copy())
    result.set_data_dtype(np.uint8)
    result.header.set_slope_inter(1., 0.)
    result.header["cal_min"], result.header["cal_max"] = 0, 1
    nib.save(result, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("reference", type=Path, help="Corresponding native MRI NIfTI")
    parser.add_argument("selection", type=Path)
    parser.add_argument("output", type=Path, help="New .nii or .nii.gz mask")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--mri-volume", type=Path, help="Normalized MRI array for the selected MRI branch")
    args = parser.parse_args()
    export_mask(args.scores, args.reference, json.loads(args.selection.read_text()), args.output,
                args.device, args.mri_volume)
