"""Shared helpers for train.py and evaluate.py: paths, data loading, augmentation, metrics."""
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from traffic.config import CACHE_DIR, CKPT_DIR, ROOT  # noqa: E402
from traffic.data.augment import augment  # noqa: E402,F401
from traffic.data.dataset import SPLITS, load_split, normalizer  # noqa: E402,F401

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
    out = {}
    for split in SPLITS:
        out[f"x_{split}"], out[f"y_{split}"] = load_split(split, device, cache_dir)
    return out




def compute_metrics(y_true, y_pred):
    out = {"accuracy": float(accuracy_score(y_true, y_pred))}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average=avg, zero_division=0)
        out[f"precision_{avg}"], out[f"recall_{avg}"], out[f"f1_{avg}"] = float(p), float(r), float(f)
    return out
