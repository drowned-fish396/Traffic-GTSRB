"""Predict GTSRB classes for images with the delivered models.

    python src/predict.py IMG [IMG ...] [--model simplecnn|resnet18|vgg11bn|all] [--backend torch|onnx]
                          [--roi X1 Y1 X2 Y2] [--topk 3]

Without --model the default from models/manifest.json is used. Images that are part of dataset/GTSRB (listed in
Train.csv or Test.csv) are cropped to their annotated ROI exactly like in training. Other images use the whole
image unless --roi is given; crop external photos around the sign first.
The onnx backend imports neither torch nor pandas (numpy, pillow and onnxruntime only).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import crop_resize  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
DATASET = ROOT / "dataset" / "GTSRB"
NAMES = ("simplecnn", "resnet18", "vgg11bn")


def dataset_roi(path):
    """ROI of an image inside dataset/GTSRB (from Train.csv or Test.csv), or None for other images."""
    try:
        rel = Path(path).resolve().relative_to(DATASET.resolve()).as_posix()
    except ValueError:
        return None
    for name in ("Train.csv", "Test.csv"):
        with open(DATASET / name, newline="") as fh:
            for row in csv.DictReader(fh):
                if row["Path"] == rel:
                    return tuple(int(row[k]) for k in ("Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2"))
    return None


def load_image(path, roi_arg=None):
    roi = tuple(roi_arg) if roi_arg else dataset_roi(path)
    return crop_resize(Image.open(path), roi), roi


def to_input(u8, meta):
    mean = np.array(meta["normalize"]["mean"], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array(meta["normalize"]["std"], dtype=np.float32).reshape(1, 3, 1, 1)
    x = u8.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    return ((x - mean) / std).astype(np.float32)


def make_runner(name, backend):
    meta = json.loads((MODELS / f"{name}.json").read_text())
    if backend == "onnx":
        import onnxruntime as ort
        sess = ort.InferenceSession(str(MODELS / f"{name}.onnx"), providers=["CPUExecutionProvider"])
        return meta, lambda x: sess.run(None, {"input": x})[0]
    import torch
    from models import build_model
    model = build_model(name, **meta["constructor_args"])
    model.load_state_dict(torch.load(MODELS / f"{name}.pt", map_location="cpu"))
    model.eval()

    def run(x):
        with torch.no_grad():
            return model(torch.from_numpy(x)).numpy()
    return meta, run


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def predict(runner_meta, u8, topk):
    meta, run = runner_meta
    p = softmax(run(to_input(u8, meta)))[0]
    top = np.argsort(-p)[:topk]
    return [(int(c), meta["classes"][c]["zh"], meta["classes"][c]["en"], float(p[c])) for c in top]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default=None, choices=list(NAMES) + ["all"])
    ap.add_argument("--backend", default="torch", choices=["torch", "onnx"])
    ap.add_argument("--roi", nargs=4, type=int, metavar=("X1", "Y1", "X2", "Y2"))
    ap.add_argument("--topk", type=int, default=3)
    args = ap.parse_args()
    if args.model is None:
        args.model = json.loads((MODELS / "manifest.json").read_text())["default_model"]
    names = NAMES if args.model == "all" else (args.model,)
    runners = {n: make_runner(n, args.backend) for n in names}
    for path in args.images:
        u8, roi = load_image(path, args.roi)
        print(f"{path}  (ROI: {'whole image' if roi is None else roi})")
        for n in names:
            for rank, (c, zh, en, p) in enumerate(predict(runners[n], u8, args.topk), 1):
                print(f"  {n:9} #{rank} class {c:2d} {zh}（{en}）  {100 * p:.1f}%")


if __name__ == "__main__":
    main()
