"""Evaluate one trained experiment on the test set, at most once per (exp-id, seed).

Example:
    python src/evaluate.py --model simplecnn --exp-id S05
Writes experiments/<model>/test_<exp-id>.json and appends to experiments/test_log.jsonl.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (NUM_CLASSES, PROTOCOL, ROOT, compute_metrics, load_data, load_protocol,  # noqa: E402
                    normalizer, read_jsonl)
from models import build_model  # noqa: E402
from train import evaluate_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="simplecnn")
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--protocol", type=Path, default=PROTOCOL)
    ap.add_argument("--exp-dir", type=Path, default=None, help="default: experiments/<model>")
    ap.add_argument("--test-log", type=Path, default=ROOT / "experiments" / "test_log.jsonl")
    args = ap.parse_args()

    proto = load_protocol(args.protocol)
    if not proto["frozen"]:
        sys.exit("protocol.yaml is not frozen; test evaluation is not allowed yet")
    exp_dir = args.exp_dir or ROOT / "experiments" / args.model
    train_json = json.loads((exp_dir / f"{args.exp_id}.json").read_text())
    seed = train_json["seed"]
    if args.model != "simplecnn" and not (exp_dir / "selection.json").exists():
        sys.exit(f"{exp_dir / 'selection.json'} is missing; the best configuration must be selected before any test evaluation")
    if train_json["diverged"] or not train_json["ckpt"]:
        sys.exit("this experiment has no usable checkpoint")
    for rec in read_jsonl(args.test_log):
        if rec["exp_id"] == args.exp_id and rec["seed"] == seed and rec["model"] == args.model:
            sys.exit(f"test set was already evaluated for ({args.exp_id}, seed {seed}); refusing")

    dev = torch.device(args.device)
    cfg_keys = {"simplecnn": ("width_mult", "blocks", "activation"), "resnet18": ("stem",)}.get(args.model, ())
    cfg = {k: train_json["config"][k] for k in cfg_keys}
    model = build_model(args.model, **cfg).to(dev)
    model.load_state_dict(torch.load(train_json["ckpt"], map_location=dev))
    data = load_data(dev)
    norm = normalizer(proto, dev)
    _, pred = evaluate_split(model, data["x_test"], data["y_test"], norm, torch.bfloat16)
    y_true, y_pred = data["y_test"].cpu().numpy(), pred.cpu().numpy()

    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=list(range(NUM_CLASSES)), zero_division=0)
    result = {
        "exp_id": args.exp_id, "model": args.model, "seed": seed, "config": train_json["config"],
        "metrics": compute_metrics(y_true, y_pred),
        "per_class": {"precision": p.tolist(), "recall": r.tolist(), "f1": f.tolist(), "support": s.tolist()},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES))).tolist(),
    }
    out = exp_dir / f"test_{args.exp_id}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    with open(args.test_log, "a") as fh:
        fh.write(json.dumps({"model": args.model, "exp_id": args.exp_id, "seed": seed,
                             "accuracy": result["metrics"]["accuracy"],
                             "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
    print(f"wrote {out}; test accuracy {result['metrics']['accuracy']:.4f}")


if __name__ == "__main__":
    main()
