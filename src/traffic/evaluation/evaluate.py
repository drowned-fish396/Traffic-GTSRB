"""Evaluate one trained experiment on the test set, at most once per (exp-id, seed).

Example:
    python -m traffic.evaluation.evaluate --model simplecnn --exp-id S05
Writes experiments/<model>/test_<exp-id>.json and appends to experiments/test_log.jsonl.
"""
import argparse
import sys
from pathlib import Path

import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from traffic.config import EXPERIMENTS_DIR
from traffic.data.dataset import normalizer
from traffic.evaluation.test_guard import TEST_LOG, TestSetGuard, TestSetRefused
from traffic.inference.classes import NUM_CLASSES
from traffic.models import build_model, get_spec, model_names
from traffic.training.metrics import compute_metrics, evaluate_split
from traffic.training.protocol import PROTOCOL, load_protocol


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="simplecnn", choices=model_names())
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--protocol", type=Path, default=PROTOCOL)
    ap.add_argument("--exp-dir", type=Path, default=None, help="default: experiments/<model>")
    ap.add_argument("--test-log", type=Path, default=TEST_LOG)
    args = ap.parse_args(argv)

    guard = TestSetGuard(args.model, args.exp_id, load_protocol(args.protocol), args.exp_dir, args.test_log)
    try:
        train_json = guard.check()
    except TestSetRefused as e:
        sys.exit(str(e))

    dev = torch.device(args.device)
    cfg = {p.name: train_json["config"][p.name] for p in get_spec(args.model).params}
    model = build_model(args.model, **cfg).to(dev)
    model.load_state_dict(torch.load(train_json["ckpt"], map_location=dev))
    x_test, y_test = guard.load(dev)
    norm = normalizer(guard.proto, dev)
    _, pred = evaluate_split(model, x_test, y_test, norm, torch.bfloat16)
    y_true, y_pred = y_test.cpu().numpy(), pred.cpu().numpy()

    labels = list(range(NUM_CLASSES))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    result = {
        "exp_id": args.exp_id, "model": args.model, "seed": train_json["seed"], "config": train_json["config"],
        "metrics": compute_metrics(y_true, y_pred),
        "per_class": {"precision": p.tolist(), "recall": r.tolist(), "f1": f.tolist(), "support": s.tolist()},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    out = guard.record(result)
    print(f"wrote {out}; test accuracy {result['metrics']['accuracy']:.4f}")


if __name__ == "__main__":
    main()
