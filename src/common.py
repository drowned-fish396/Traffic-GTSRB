"""Shared helpers for train.py and evaluate.py: paths, data loading, augmentation, metrics."""
import json
import random
from pathlib import Path

import numpy as np
import torch

from traffic.config import CACHE_DIR, CKPT_DIR, ROOT  # noqa: E402
from traffic.data.augment import augment  # noqa: E402,F401
from traffic.data.dataset import SPLITS, load_split, normalizer  # noqa: E402,F401
from traffic.training.metrics import compute_metrics  # noqa: E402,F401
from traffic.training.protocol import PROTOCOL, load_protocol  # noqa: E402,F401
from traffic.training.train import set_seed  # noqa: E402,F401

SPLIT_CSV = ROOT / "experiments" / "split.csv"
NUM_CLASSES = 43


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_data(device, cache_dir=CACHE_DIR):
    """Return uint8 NCHW tensors on `device` for train / val / test."""
    out = {}
    for split in SPLITS:
        out[f"x_{split}"], out[f"y_{split}"] = load_split(split, device, cache_dir)
    return out
