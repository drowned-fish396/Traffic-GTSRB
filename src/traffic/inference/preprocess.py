"""Crop and resize shared by prepare_data.py (training cache) and predict.py (deployment).

Only numpy and pillow are imported here, so the ONNX deployment environment does not need torch or pandas.
Normalization (mean/std from protocol.yaml) is applied by the caller.
"""
import numpy as np
from PIL import Image

from traffic.gtsrb import IMAGE_SIZE


def crop_resize(img, roi=None):
    """img: PIL image. roi: (x1, y1, x2, y2) with an inclusive bottom-right corner, or None for the whole image.

    Returns a uint8 array [32, 32, 3]: ROI crop clamped to the image, direct resize to 32x32 (no aspect ratio,
    no padding), PIL bilinear.
    """
    img = img.convert("RGB")
    w, h = img.size
    if roi is None:
        box = (0, 0, w, h)
    else:
        x1, y1, x2, y2 = roi
        box = (max(0, x1), max(0, y1), min(w, x2 + 1), min(h, y2 + 1))
    assert box[0] < box[2] and box[1] < box[3], f"empty ROI {roi} for image size {(w, h)}"
    return np.asarray(img.crop(box).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR), dtype=np.uint8)


def dataset_roi(path, dataset_dir):
    """ROI of an image inside dataset/GTSRB (from Train.csv or Test.csv), or None for other images."""
    import csv
    from pathlib import Path

    try:
        rel = Path(path).resolve().relative_to(Path(dataset_dir).resolve()).as_posix()
    except ValueError:
        return None
    for name in ("Train.csv", "Test.csv"):
        with open(Path(dataset_dir) / name, newline="") as fh:
            for row in csv.DictReader(fh):
                if row["Path"] == rel:
                    return tuple(int(row[k]) for k in ("Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2"))
    return None


def load_image(path, dataset_dir, roi_arg=None):
    roi = tuple(roi_arg) if roi_arg else dataset_roi(path, dataset_dir)
    return crop_resize(Image.open(path), roi), roi


def to_input(u8, meta):
    """uint8 [32, 32, 3] -> normalized float32 [1, 3, 32, 32] using mean/std stored in the model metadata."""
    mean = np.array(meta["normalize"]["mean"], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array(meta["normalize"]["std"], dtype=np.float32).reshape(1, 3, 1, 1)
    x = u8.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    return ((x - mean) / std).astype(np.float32)
