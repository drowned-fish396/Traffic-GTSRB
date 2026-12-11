"""Predict GTSRB classes for images with the delivered models.

    python src/predict.py IMG [IMG ...] [--model simplecnn|resnet18|vgg11bn|all] [--backend torch|onnx]
                          [--roi X1 Y1 X2 Y2] [--topk 3]

Without --model the default from models/manifest.json is used. Images that are part of dataset/GTSRB (listed in
Train.csv or Test.csv) are cropped to their annotated ROI exactly like in training. Other images use the whole
image unless --roi is given; crop external photos around the sign first.
The onnx backend imports neither torch nor pandas (numpy, pillow and onnxruntime only).
"""
import argparse
import json

from traffic.inference.preprocess import load_image as _load_image
from traffic.inference.runtime import (DATASET_DIR as DATASET, MODELS_DIR as MODELS, default_model, load_meta,  # noqa: F401
                                       make_onnx_runner, model_names, predict, softmax)  # noqa: F401
from traffic.config import ROOT  # noqa: F401

NAMES = model_names()


def load_image(path, roi_arg=None):
    return _load_image(path, DATASET, roi_arg)


def make_runner(name, backend):
    if backend == "onnx":
        return make_onnx_runner(name)
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    import torch
    from models import build_model
    meta = load_meta(name)
    model = build_model(name, **meta["constructor_args"])
    model.load_state_dict(torch.load(MODELS / f"{name}.pt", map_location="cpu"))
    model.eval()

    def run(x):
        with torch.no_grad():
            return model(torch.from_numpy(x)).numpy()
    return meta, run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default=None, choices=list(NAMES) + ["all"])
    ap.add_argument("--backend", default="torch", choices=["torch", "onnx"])
    ap.add_argument("--roi", nargs=4, type=int, metavar=("X1", "Y1", "X2", "Y2"))
    ap.add_argument("--topk", type=int, default=3)
    args = ap.parse_args()
    if args.model is None:
        args.model = default_model()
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
