"""Shared helpers for train.py and evaluate.py: paths, data loading, augmentation, metrics."""
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = Path.home() / "ai-traffic-cache"
CKPT_DIR = CACHE_DIR / "ckpt"
PROTOCOL = ROOT / "experiments" / "protocol.json"
SPLIT_CSV = ROOT / "experiments" / "split.csv"
NUM_CLASSES = 43


def load_protocol(path=PROTOCOL):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def load_data(device, cache_dir=CACHE_DIR):
    """Return uint8 NCHW tensors on `device` for train / val / test."""
    z = np.load(Path(cache_dir) / "gtsrb32.npz")
    split = pd.read_csv(SPLIT_CSV)
    assert (split.Path.to_numpy() == z["path_trainval"]).all(), "split.csv does not match the cache"
    is_val = (split.split == "val").to_numpy()

    def t(a):
        return torch.from_numpy(np.ascontiguousarray(a)).to(device)

    def img(a):
        return t(a).permute(0, 3, 1, 2).contiguous()

    x, y = z["x_trainval"], z["y_trainval"]
    return {
        "x_train": img(x[~is_val]), "y_train": t(y[~is_val]),
        "x_val": img(x[is_val]), "y_val": t(y[is_val]),
        "x_test": img(z["x_test"]), "y_test": t(z["y_test"]),
    }


def normalizer(proto, device):
    mean = torch.tensor(proto["normalize"]["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(proto["normalize"]["std"], device=device).view(1, 3, 1, 1)
    return lambda x01: (x01 - mean) / std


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


def compute_metrics(y_true, y_pred):
    out = {"accuracy": float(accuracy_score(y_true, y_pred))}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average=avg, zero_division=0)
        out[f"precision_{avg}"], out[f"recall_{avg}"], out[f"f1_{avg}"] = float(p), float(r), float(f)
    return out
