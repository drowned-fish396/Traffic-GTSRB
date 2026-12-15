"""Load delivered models from models/ and run ONNX predictions (numpy and onnxruntime only)."""

import json

import numpy as np

from traffic.config import ROOT

MODELS_DIR = ROOT / "models"
DATASET_DIR = ROOT / "dataset" / "GTSRB"


def model_names(models_dir=MODELS_DIR):
    """Delivered model names, in manifest order."""
    return tuple(json.loads((models_dir / "manifest.json").read_text())["models"])


def default_model(models_dir=MODELS_DIR):
    return json.loads((models_dir / "manifest.json").read_text())["default_model"]


def load_meta(name, models_dir=MODELS_DIR):
    return json.loads((models_dir / f"{name}.json").read_text())


def make_onnx_runner(name, models_dir=MODELS_DIR):
    check = models_dir / "onnx_check.json"
    if not check.exists() or not json.loads(check.read_text())["models"].get(name, {}).get("passed"):
        raise ValueError(f"{name}: no valid ONNX check, run traffic export")
    import onnxruntime as ort

    meta = load_meta(name, models_dir)
    sess = ort.InferenceSession(str(models_dir / f"{name}.onnx"), providers=["CPUExecutionProvider"])
    return meta, lambda x: sess.run(None, {"input": x})[0]


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def predict(runner_meta, u8, topk):
    from traffic.inference.preprocess import to_input

    meta, run = runner_meta
    p = softmax(run(to_input(u8, meta)))[0]
    top = np.argsort(-p)[:topk]
    return [(int(c), meta["classes"][c]["zh"], meta["classes"][c]["en"], float(p[c])) for c in top]
