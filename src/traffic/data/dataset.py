"""Load the 32x32 uint8 cache as NCHW tensors, one split at a time."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from traffic.config import CACHE_DIR, SPLIT_CSV

SPLITS = ("train", "val")  # the test set is only reachable through traffic.evaluation.test_guard


def _to_tensor(a, device):
    return torch.from_numpy(np.ascontiguousarray(a)).to(device)


def _images(a, device):
    return _to_tensor(a, device).permute(0, 3, 1, 2).contiguous()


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
    """The test set. Call only from traffic.evaluation.test_guard (tests/test_test_guard.py enforces this)."""
    z = np.load(Path(cache_dir or CACHE_DIR) / "gtsrb32.npz")
    return _images(z["x_test"], device), _to_tensor(z["y_test"], device)


def load_test_labels(cache_dir=None):
    """Test labels only (numpy), for dataset statistics such as per-class counts. No images, so no evaluation."""
    return np.load(Path(cache_dir or CACHE_DIR) / "gtsrb32.npz")["y_test"]


def load_test_samples_for_display(indices, cache_dir=None):
    """A few test images (uint8 HWC), labels and paths for qualitative side-by-side displays only.

    Not for evaluation: nothing computed from these samples may be stored as a test result.
    """
    z = np.load(Path(cache_dir or CACHE_DIR) / "gtsrb32.npz")
    return ([z["x_test"][i] for i in indices], [int(z["y_test"][i]) for i in indices],
            [str(z["path_test"][i]) for i in indices], len(z["y_test"]))


def normalizer(proto, device):
    mean = torch.tensor(proto["normalize"]["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(proto["normalize"]["std"], device=device).view(1, 3, 1, 1)
    return lambda x01: (x01 - mean) / std
