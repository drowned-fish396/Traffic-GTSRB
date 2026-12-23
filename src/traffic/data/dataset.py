"""Load the 32x32 uint8 cache as NCHW tensors, one split at a time."""
from pathlib import Path

import numpy as np
import paddle
import pandas as pd

from traffic.config import CACHE_DIR, SPLIT_CSV

SPLITS = ("train", "val")  # the test set is only reachable through traffic.evaluation.test_guard


def _to_tensor(a, device):
    return paddle.to_tensor(np.ascontiguousarray(a), place=device)


def _images(a, device):
    return _to_tensor(a, device).transpose([0, 3, 1, 2])


def load_split(split, device, cache_dir=None):
    """Return (x_uint8_NCHW, y) on `device` for 'train' or 'val'."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}, expected one of {SPLITS}")
    z = np.load(Path(cache_dir or CACHE_DIR) / "gtsrb32.npz")
    split_df = pd.read_csv(SPLIT_CSV)
    assert (split_df.Path.to_numpy() == z["path_trainval"]).all(), "split.csv does not match the cache"
    keep = (split_df.split == "val").to_numpy()
    if split == "train":
        keep = ~keep
    return _images(z["x_trainval"][keep], device), _to_tensor(z["y_trainval"][keep], device)


def load_test_unguarded(device, cache_dir=None):
    """The test set. Call only from traffic.evaluation.test_guard (tests/unit/test_guard.py enforces this)."""
    z = np.load(Path(cache_dir or CACHE_DIR) / "gtsrb32.npz")
    return _images(z["x_test"], device), _to_tensor(z["y_test"], device)


def load_test_labels(cache_dir=None):
    """Test labels only (numpy), for dataset statistics such as per-class counts. No images, so no evaluation."""
    return np.load(Path(cache_dir or CACHE_DIR) / "gtsrb32.npz")["y_test"]


def load_test_samples_for_display(indices, cache_dir=None):
    """A few test images (uint8 HWC), labels and paths for qualitative side-by-side displays only.

    Not for evaluation: nothing computed from these samples may be stored as a test result.
    """
    with np.load(Path(cache_dir or CACHE_DIR) / "gtsrb32.npz") as z:
        return z['x_test'][indices], z['y_test'][indices].tolist(), z['path_test'][indices].tolist()


def normalizer(proto, device):
    mean = paddle.to_tensor(proto["normalize"]["mean"], dtype="float32", place=device).reshape([1, 3, 1, 1])
    std = paddle.to_tensor(proto["normalize"]["std"], dtype="float32", place=device).reshape([1, 3, 1, 1])
    return lambda x01: (x01 - mean) / std
