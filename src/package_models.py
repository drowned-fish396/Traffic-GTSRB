"""Step 3 of spec 04: copy the delivered weights to models/<name>.pt (state_dict only), write models/<name>.json
and models/manifest.json, then check each model on the full validation set in fp32 on CPU.

    python src/package_models.py
Reads experiments/summary/selection.json. Never touches the test set.
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classes import CLASSES  # noqa: E402
from common import load_data, load_protocol, normalizer  # noqa: E402
from models import build_model, count_params  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
TOL_PP = 0.3  # allowed gap to the recorded validation accuracy, in percentage points (bf16 training vs fp32 here)


def ctor_args(model, train_json):
    keys = {"simplecnn": ("width_mult", "blocks", "activation"), "resnet18": ("stem",)}.get(model, ())
    return {k: train_json["config"][k] for k in keys}


def main():
    sel = json.loads((ROOT / "experiments" / "summary" / "selection.json").read_text())
    proto = load_protocol()
    MODELS.mkdir(exist_ok=True)
    data = load_data(torch.device("cpu"))
    norm = normalizer(proto, torch.device("cpu"))
    manifest = {"default_model": sel["default_model"], "models": {}}
    for name, info in sel["models"].items():
        exp_id = info["delivered_exp_id"]
        tj = json.loads((ROOT / "experiments" / name / f"{exp_id}.json").read_text())
        state = torch.load(info["delivered_ckpt"], map_location="cpu")
        assert isinstance(state, dict) and all(isinstance(v, torch.Tensor) for v in state.values())
        torch.save({k: v.clone() for k, v in state.items()}, MODELS / f"{name}.pt")
        # reload from the copy and check on the full validation set (fp32, CPU)
        args = ctor_args(name, tj)
        model = build_model(name, **args)
        model.load_state_dict(torch.load(MODELS / f"{name}.pt", map_location="cpu"))
        model.eval()
        correct = 0
        with torch.no_grad():
            for i in range(0, len(data["x_val"]), 512):
                x = norm(data["x_val"][i:i + 512].float() / 255.0)
                correct += (model(x).argmax(1) == data["y_val"][i:i + 512]).sum().item()
        acc = correct / len(data["x_val"])
        diff_pp = 100 * abs(acc - tj["val_metrics"]["accuracy"])
        assert diff_pp <= TOL_PP, f"{name}: fp32 CPU validation accuracy {acc:.4f} differs from recorded {tj['val_metrics']['accuracy']:.4f} by {diff_pp:.3f} pp"
        meta = {
            "model": name, "constructor_args": args, "experiment_id": exp_id, "seed": tj["seed"],
            "best_config": info["best_config"], "val_accuracy_recorded": tj["val_metrics"]["accuracy"],
            "val_accuracy_fp32_cpu": acc, "val_accuracy_mean_3_seeds": info["val_acc_mean"], "val_accuracy_std_3_seeds": info["val_acc_std"],
            "params": count_params(model), "input_size": 32,
            "normalize": proto["normalize"],
            "classes": [{"id": i, "zh": zh, "en": en} for i, (zh, en) in enumerate(CLASSES)],
            "preprocessing": "crop to ROI if given (inclusive bottom-right corner), else whole image; direct resize to 32x32, PIL bilinear, no aspect ratio, no padding; scale to [0,1]; subtract mean, divide by std per channel (src/preprocess.py)",
            "weights": f"{name}.pt (state_dict only)",
        }
        (MODELS / f"{name}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        manifest["models"][name] = {"files": [f"{name}.pt", f"{name}.onnx", f"{name}.json"], "experiment_id": exp_id, "seed": tj["seed"],
                                    "val_accuracy_mean_3_seeds": info["val_acc_mean"], "params": meta["params"]}
        print(f"{name:9} delivered {exp_id:7} recorded val {tj['val_metrics']['accuracy']:.4f}  fp32-cpu val {acc:.4f}  diff {diff_pp:.3f} pp  params {meta['params']:,}")
    (MODELS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("default model:", manifest["default_model"], "| wrote models/{manifest.json,<name>.pt,<name>.json}")


if __name__ == "__main__":
    main()
