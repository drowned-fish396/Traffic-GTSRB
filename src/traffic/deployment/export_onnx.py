"""Export the delivered models to ONNX and check them against PyTorch on the full validation set.

    traffic export
Writes models/<name>.onnx and models/onnx_check.json. Uses the validation set only.
"""

import json
import statistics as st
import sys
import time
import warnings

import numpy as np
import onnx
import onnxruntime as ort
import torch

from traffic.config import ROOT
from traffic.data.dataset import load_split, normalizer
from traffic.experiments.protocol import frozen_protocol
from traffic.gtsrb import IMAGE_CHANNELS, IMAGE_SIZE
from traffic.inference.runtime import model_names
from traffic.models import build_model

MODELS = ROOT / "models"
OPSET = 17
MAX_LOGIT_DIFF = 1e-3
MIN_TOP1_AGREE = 0.999
MAX_ACC_GAP_PP = 0.3
WARMUP, RUNS = 20, 200


def main():
    warnings.filterwarnings("ignore")
    proto = frozen_protocol()
    cpu = torch.device("cpu")
    x_val, y_val = load_split("val", cpu)
    norm = normalizer(proto, cpu)
    x = norm(x_val.float() / 255.0).numpy()
    y = y_val.numpy()
    (MODELS / "onnx_check.json").unlink(missing_ok=True)
    result, failed = {}, []
    for name in model_names():
        meta = json.loads((MODELS / f"{name}.json").read_text())
        model = build_model(name, **meta["constructor_args"])
        model.load_state_dict(torch.load(MODELS / f"{name}.pt", map_location="cpu"))
        model.eval()
        path = MODELS / f"{name}.onnx"
        torch.onnx.export(
            model,
            torch.zeros(1, IMAGE_CHANNELS, IMAGE_SIZE, IMAGE_SIZE),
            str(path),
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=OPSET,
            dynamo=False,
        )
        onnx.checker.check_model(onnx.load(str(path)))
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        t_logits, o_logits = [], []
        with torch.no_grad():
            for i in range(0, len(x), 256):
                xb = x[i : i + 256]
                t_logits.append(model(torch.from_numpy(xb)).numpy())
                o_logits.append(sess.run(None, {"input": xb})[0])
        t_logits, o_logits = np.concatenate(t_logits), np.concatenate(o_logits)
        max_diff = float(np.abs(t_logits - o_logits).max())
        agree = float((t_logits.argmax(1) == o_logits.argmax(1)).mean())
        acc_t, acc_o = float((t_logits.argmax(1) == y).mean()), float((o_logits.argmax(1) == y).mean())
        rec = meta["val_accuracy_recorded"]
        gap_t, gap_o = 100 * abs(acc_t - rec), 100 * abs(acc_o - rec)
        one = x[:1]
        for _ in range(WARMUP):
            sess.run(None, {"input": one})
        times = []
        for _ in range(RUNS):
            t0 = time.perf_counter()
            sess.run(None, {"input": one})
            times.append(time.perf_counter() - t0)
        ok = (
            max_diff < MAX_LOGIT_DIFF
            and agree >= MIN_TOP1_AGREE
            and gap_t <= MAX_ACC_GAP_PP
            and gap_o <= MAX_ACC_GAP_PP
        )
        result[name] = {
            "onnx_file": f"models/{name}.onnx",
            "onnx_bytes": path.stat().st_size,
            "opset": OPSET,
            "n_val": int(len(y)),
            "max_abs_logit_diff": max_diff,
            "top1_agreement": agree,
            "val_accuracy_recorded": rec,
            "val_accuracy_torch_fp32_cpu": acc_t,
            "val_accuracy_onnxruntime": acc_o,
            "gap_torch_pp": gap_t,
            "gap_onnx_pp": gap_o,
            "passed": ok,
            "cpu_single_image_median_ms": 1000 * st.median(times),
            "timing": f"{WARMUP} warm-up runs, {RUNS} timed runs, batch 1, onnxruntime CPU; machine-dependent, indicative only",
        }
        if not ok:
            failed.append(name)
        print(
            f"{name:9} {path.stat().st_size / 1e6:6.1f} MB  max|dlogit| {max_diff:.2e}  top1 agree {agree:.5f}  "
            f"val torch {acc_t:.4f} onnx {acc_o:.4f} (recorded {rec:.4f})  median {1000 * st.median(times):.2f} ms  {'PASS' if ok else 'FAIL'}"
        )
    out = {
        "thresholds": {
            "max_abs_logit_diff": MAX_LOGIT_DIFF,
            "min_top1_agreement": MIN_TOP1_AGREE,
            "max_val_accuracy_gap_pp": MAX_ACC_GAP_PP,
        },
        "models": result,
        "all_passed": not failed,
    }
    (ROOT / "models" / "onnx_check.json").write_text(json.dumps(out, indent=2) + "\n")
    if failed:
        sys.exit(f"ONNX check FAILED for {failed}; thresholds are not relaxed")
    print("all models passed; wrote models/onnx_check.json")
