"""Training augmentation on GPU/CPU tensors."""
import math

import torch
import torch.nn.functional as F


def augment(x01, aug):
    """x01: float [B,3,H,W] in [0,1]. Random affine (border padding), brightness, contrast, clamp."""
    b, _, h, _ = x01.shape
    dev = x01.device
    ang = (torch.rand(b, device=dev) * 2 - 1) * math.radians(aug["rotate_deg"])
    shift = (torch.rand(b, 2, device=dev) * 2 - 1) * aug["translate_px"] * 2.0 / h
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([
        torch.stack([cos, -sin, shift[:, 0]], dim=1),
        torch.stack([sin, cos, shift[:, 1]], dim=1),
    ], dim=1)
    grid = F.affine_grid(theta, list(x01.shape), align_corners=False)
    x = F.grid_sample(x01, grid, mode="bilinear", padding_mode="border", align_corners=False)

    def uni(lo_hi):
        return torch.empty(b, 1, 1, 1, device=dev).uniform_(*lo_hi)

    x = x * uni(aug["brightness"])
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - m) * uni(aug["contrast"]) + m
    return x.clamp(0, 1)
