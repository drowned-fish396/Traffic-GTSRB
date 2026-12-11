"""Crop and resize shared by prepare_data.py (training cache) and predict.py (deployment).

Only numpy and pillow are imported here, so the ONNX deployment environment does not need torch or pandas.
Normalization (mean/std from protocol.json) is applied by the caller.
"""
import numpy as np
from PIL import Image

IMG_SIZE = 32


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
    return np.asarray(img.crop(box).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.uint8)
