"""Evaluate only the validation winner, once per seed."""

import argparse

import paddle
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from traffic.data.dataset import normalizer
from traffic.evaluation.metrics import compute_metrics, evaluate_split
from traffic.evaluation.test_guard import TestSetGuard
from traffic.experiments.protocol import frozen_protocol
from traffic.experiments.selection import checkpoint, selected_runs
from traffic.gtsrb import NUM_CLASSES
from traffic.models import build_model, get_spec, model_names


def main(argv=None):
    ap = argparse.ArgumentParser(prog="traffic evaluate", description=__doc__)
    ap.add_argument("--model", required=True, choices=model_names())
    ap.add_argument("--device", default="gpu" if paddle.device.cuda.device_count() else "cpu")
    args = ap.parse_args(argv)
    proto = frozen_protocol()
    for run in selected_runs(args.model, proto):
        guard = TestSetGuard(run.model, run.exp_id, proto)
        if guard.already_evaluated(run.seed):
            print("already evaluated:", run.exp_id)
            continue
        evaluate(run, guard, args.device.replace("cuda", "gpu", 1))


def evaluate(run, guard, dev):
    train_json = guard.check()
    paddle.set_device(dev)
    cfg = {p.name: train_json["config"][p.name] for p in get_spec(run.model).params}
    model = build_model(run.model, **cfg)
    model.set_state_dict(paddle.load(str(checkpoint(run.model, run.exp_id, train_json["ckpt"]))))
    x_test, y_test = guard.load(dev)
    norm = normalizer(guard.proto, dev)
    amp_dtype = "bfloat16" if dev.startswith("gpu") and paddle.amp.is_bfloat16_supported() else None
    _, pred = evaluate_split(model, x_test, y_test, norm, amp_dtype)
    y_true, y_pred = y_test.cpu().numpy(), pred.cpu().numpy()

    labels = list(range(NUM_CLASSES))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    result = {
        "exp_id": run.exp_id,
        "model": run.model,
        "framework": "paddlepaddle",
        "seed": train_json["seed"],
        "config": train_json["config"],
        "metrics": compute_metrics(y_true, y_pred),
        "per_class": {"precision": p.tolist(), "recall": r.tolist(), "f1": f.tolist(), "support": s.tolist()},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    out = guard.record(result)
    print(f"wrote {out}; test accuracy {result['metrics']['accuracy']:.4f}")
