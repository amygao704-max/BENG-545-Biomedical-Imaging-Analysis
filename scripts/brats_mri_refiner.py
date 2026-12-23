"""Small MRI-only branch for refining a frozen diffusion score volume."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from brats_holes import axial_hole_areas, holes_to_fill


def block(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
                         nn.GroupNorm(4, outputs), nn.SiLU(),
                         nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
                         nn.GroupNorm(4, outputs), nn.SiLU())


class MRIRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = block(4, 16)
        self.enc2 = block(16, 32)
        self.enc3 = block(32, 64)
        self.center = block(64, 96)
        self.dec3 = block(96 + 64, 48)
        self.dec2 = block(48 + 32, 32)
        self.dec1 = block(32 + 16, 16)
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, images):
        return self.decode(*self.encode(images), images.shape[-2:])

    def encode(self, images):
        low = self.enc1(F.avg_pool2d(images, 2))
        mid = self.enc2(F.max_pool2d(low, 2))
        high = self.enc3(F.max_pool2d(mid, 2))
        x = self.center(F.max_pool2d(high, 2))
        return x, (high, mid, low)

    def decode(self, x, skips, size):
        for decoder, skip in zip((self.dec3, self.dec2, self.dec1), skips):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = decoder(torch.cat((x, skip), dim=1))
        return F.interpolate(self.out(x), size=size, mode="bilinear", align_corners=False)


def add_mri_noise(images, sd, generator):
    noise = torch.randn(images.shape, dtype=images.dtype, device=images.device, generator=generator)
    return images + sd * noise.masked_fill_(images == 0, 0)


@torch.inference_mode()
def predict_mri(model, volume, device):
    if volume.ndim != 4 or volume.shape[1] not in (4, 5):
        raise ValueError("Expected normalized MRI [Z, 4 or 5, H, W] with T1, T1ce, T2, FLAIR first")
    predictions = []
    for start in range(0, len(volume), 8):
        images = torch.from_numpy(volume[start:start + 8, :4].copy()).to(device)
        predictions.append(model(images)[:, 0].sigmoid())
    probs = torch.cat(predictions)
    if not probs.isfinite().all():
        raise ValueError("Non-finite MRI probabilities")
    return probs


def fused_mask(filtered, probabilities, rule):
    w = rule.get("mri_weight", 0.)
    if not 0 <= w <= 1:
        raise ValueError("mri_weight must be in [0, 1]")
    margin = filtered - rule["threshold"]
    if w:
        if probabilities is None or probabilities.shape != filtered.shape:
            raise ValueError("MRI probabilities must match the diffusion score grid")
        margin = (1 - w) * margin + w * (probabilities - 0.5)
    mask = (margin > 0).cpu().numpy()
    cap = rule.get("max_hole_area", 0)
    if cap:
        mask |= holes_to_fill(axial_hole_areas(mask), cap)
    return mask


def load_refiner(path, device):
    model = MRIRefiner().to(device)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()
