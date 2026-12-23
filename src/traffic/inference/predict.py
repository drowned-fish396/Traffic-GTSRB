"""Predict GTSRB classes for images with the delivered models.

    traffic predict IMG [IMG ...] [--model <name>|all] [--backend paddle|onnx]
                          [--roi X1 Y1 X2 Y2] [--topk 3]

Without --model the default from models/manifest.json is used. Images that are part of dataset/GTSRB (listed in
Train.csv or Test.csv) are cropped to their annotated ROI exactly like in training. Other images use the whole
image unless --roi is given; crop external photos around the sign first.
The onnx backend imports only numpy, pillow and onnxruntime.
"""

import argparse

from traffic.inference.preprocess import load_image as _load_image
from traffic.inference.runtime import DATASET_DIR as DATASET  # noqa: F401
from traffic.inference.runtime import MODELS_DIR as MODELS
from traffic.inference.runtime import (
    default_model,
    load_meta,
    make_onnx_runner,  # noqa: F401
    model_names,
    predict,
)


def load_image(path, roi_arg=None):
    return _load_image(path, DATASET, roi_arg)


def make_runner(name, backend):
    if backend == "onnx":
        return make_onnx_runner(name)
    weights = MODELS / f"{name}.pdparams"
    if not weights.is_file():
        raise FileNotFoundError(f"missing PaddlePaddle weights: {weights}")
    import paddle

    from traffic.models import build_model

    meta = load_meta(name)
    paddle.set_device("cpu")
    model = build_model(name, **meta["constructor_args"])
    model.set_state_dict(paddle.load(str(weights)))
    model.eval()

    def run(x):
        with paddle.no_grad():
            return model(paddle.to_tensor(x, dtype="float32")).numpy()

    return meta, run


def main(argv=None):
    ap = argparse.ArgumentParser(prog="traffic predict")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default=None, choices=list(model_names()) + ["all"])
    ap.add_argument("--backend", default="onnx", choices=["paddle", "onnx"])
    ap.add_argument("--roi", nargs=4, type=int, metavar=("X1", "Y1", "X2", "Y2"))
    ap.add_argument("--topk", type=int, default=3)
    args = ap.parse_args(argv)
    if args.model is None:
        args.model = default_model()
    names = model_names() if args.model == "all" else (args.model,)
    runners = {n: make_runner(n, args.backend) for n in names}
    for path in args.images:
        u8, roi = load_image(path, args.roi)
        print(f"{path}  (ROI: {'whole image' if roi is None else roi})")
        for n in names:
            for rank, (c, zh, en, p) in enumerate(predict(runners[n], u8, args.topk), 1):
                print(f"  {n:9} #{rank} class {c:2d} {zh}（{en}）  {100 * p:.1f}%")
