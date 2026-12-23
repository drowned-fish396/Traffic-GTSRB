"""Copy the delivered weights to models/<name>.pdparams (state_dict only), write models/<name>.json
and models/manifest.json, then check each model on the full validation set in fp32 on CPU.

    traffic package
Reads experiments/selection.json. Never touches the test set.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import paddle

from traffic.config import ROOT
from traffic.data.dataset import load_split, normalizer
from traffic.experiments.protocol import frozen_protocol
from traffic.experiments.selection import checkpoint, summarize
from traffic.gtsrb import CLASSES, IMAGE_SIZE
from traffic.models import build_model, count_params, get_spec

MODELS = ROOT / "models"
TOL_PP = (
    0.3  # allowed gap to the recorded validation accuracy, in percentage points (bf16 training vs fp32 here)
)


def ctor_args(model, train_json):
    """Constructor arguments are exactly the hyperparameters the model declares."""
    return {p.name: train_json["config"][p.name] for p in get_spec(model).params}


def main():
    sel = json.loads((ROOT / "experiments" / "selection.json").read_text())
    proto = frozen_protocol()
    MODELS.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=MODELS) as tmp:
        output = Path(tmp)
        package(sel, proto, output)
        # Invalidate old ONNX checks before publishing new PaddlePaddle weights.
        (MODELS / "onnx_check.json").unlink(missing_ok=True)
        for path in output.iterdir():
            path.replace(MODELS / path.name)


def package(sel, proto, output):
    cpu = "cpu"
    paddle.set_device(cpu)
    x_val, y_val = load_split("val", cpu)
    norm = normalizer(proto, cpu)
    manifest = {"default_model": sel["default_model"], "models": {}}
    for name, info in sel["models"].items():
        exp_id = info["delivered_exp_id"]
        if summarize(name, proto)["delivered_exp_id"] != exp_id:
            raise ValueError("outdated selection: run traffic compare first")
        tj = json.loads((ROOT / "experiments" / name / f"{exp_id}.json").read_text())
        state = paddle.load(str(checkpoint(name, exp_id, info["delivered_ckpt"])))
        assert isinstance(state, dict) and all(isinstance(v, paddle.Tensor) for v in state.values())
        paddle.save(state, str(output / f"{name}.pdparams"))
        # reload from the copy and check on the full validation set (fp32, CPU)
        args = ctor_args(name, tj)
        model = build_model(name, **args)
        model.set_state_dict(paddle.load(str(output / f"{name}.pdparams")))
        model.eval()
        correct = 0
        with paddle.no_grad():
            for i in range(0, len(x_val), 512):
                x = norm(x_val[i : i + 512].astype("float32") / 255.0)
                correct += (model(x).argmax(axis=1) == y_val[i : i + 512]).astype("int64").sum().item()
        acc = correct / len(x_val)
        diff_pp = 100 * abs(acc - tj["val_metrics"]["accuracy"])
        assert diff_pp <= TOL_PP, (
            f"{name}: fp32 CPU validation accuracy {acc:.4f} differs from recorded {tj['val_metrics']['accuracy']:.4f} by {diff_pp:.3f} pp"
        )
        meta = {
            "model": name,
            "framework": "paddlepaddle",
            "display_name": get_spec(name).display_name,
            "constructor_args": args,
            "experiment_id": exp_id,
            "seed": tj["seed"],
            "best_config": info["best_config"],
            "val_accuracy_recorded": tj["val_metrics"]["accuracy"],
            "val_accuracy_fp32_cpu": acc,
            "val_accuracy_mean": info["val_acc_mean"],
            "val_accuracy_std": info["val_acc_std"],
            "params": count_params(model),
            "input_size": IMAGE_SIZE,
            "normalize": proto["normalize"],
            "classes": [{"id": i, "zh": zh, "en": en} for i, (zh, en) in enumerate(CLASSES)],
            "preprocessing": "crop to ROI if given (inclusive bottom-right corner), else whole image; direct resize to 32x32, PIL bilinear, no aspect ratio, no padding; scale to [0,1]; subtract mean, divide by std per channel (src/traffic/inference/preprocess.py)",
            "weights": f"{name}.pdparams (state_dict only)",
        }
        (output / f"{name}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        manifest["models"][name] = {
            "files": [f"{name}.pdparams", f"{name}.onnx", f"{name}.json"],
            "experiment_id": exp_id,
            "seed": tj["seed"],
            "val_accuracy_mean": info["val_acc_mean"],
            "params": meta["params"],
        }
        print(
            f"{name:9} delivered {exp_id:7} recorded val {tj['val_metrics']['accuracy']:.4f}  fp32-cpu val {acc:.4f}  diff {diff_pp:.3f} pp  params {meta['params']:,}"
        )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("default model:", manifest["default_model"], "| wrote models/{manifest.json,<name>.pdparams,<name>.json}")
