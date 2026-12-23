"""Training augmentation on GPU/CPU tensors."""
import math

import paddle
import paddle.nn.functional as F


def augment(x01, aug):
    """x01: float [B,3,H,W] in [0,1]. Random affine (border padding), brightness, contrast, clamp."""
    b, _, h, _ = x01.shape
    ang = (paddle.rand([b]) * 2 - 1) * math.radians(aug["rotate_deg"])
    shift = (paddle.rand([b, 2]) * 2 - 1) * aug["translate_px"] * 2.0 / h
    cos, sin = paddle.cos(ang), paddle.sin(ang)
    theta = paddle.stack([
        paddle.stack([cos, -sin, shift[:, 0]], axis=1),
        paddle.stack([sin, cos, shift[:, 1]], axis=1),
    ], axis=1)
    grid = F.affine_grid(theta, list(x01.shape), align_corners=False)
    x = F.grid_sample(x01, grid, mode="bilinear", padding_mode="border", align_corners=False)

    def uni(lo_hi):
        return paddle.uniform([b, 1, 1, 1], min=lo_hi[0], max=lo_hi[1])

    x = x * uni(aug["brightness"])
    m = x.mean(axis=[1, 2, 3], keepdim=True)
    x = (x - m) * uni(aug["contrast"]) + m
    return paddle.clip(x, 0, 1)
