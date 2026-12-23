"""Validation-only selection; no test metrics are used here."""

import argparse
import json
import statistics as st
from pathlib import Path

from traffic.config import CACHE_DIR, EXPERIMENTS_DIR, ROOT
from traffic.experiments.config import available_models, load_matrix
from traffic.experiments.protocol import frozen_protocol

TOLERANCE = 0.001


def checkpoint(model, eid, stored):
    path = Path(stored)
    if path.suffix != ".pdparams":
        raise ValueError(f"{model}/{eid}: requires a PaddlePaddle .pdparams checkpoint; found {path.suffix}")
    relocated = CACHE_DIR / "ckpt" / model / f"{eid}{path.suffix}" if path.is_absolute() else CACHE_DIR / path
    if relocated.is_file():
        return relocated
    if path.is_absolute() and path.is_file():
        return path
    # A fresh checkout includes only the selected seed of each delivered model.
    meta = ROOT / "models" / f"{model}.json"
    if meta.exists() and json.loads(meta.read_text())["experiment_id"] == eid:
        delivered = meta.with_suffix(".pdparams")
        if delivered.is_file():
            return delivered
    raise FileNotFoundError(f"missing checkpoint: {relocated}")


def rank(runs, proto):
    groups = {}
    for run in runs.values():
        record = run.recorded(proto)
        if record is None:
            raise ValueError(f"missing run: {run.exp_id}")
        groups.setdefault(run.config_id, []).append((run, record))
    ranking = []
    for cid, entries in groups.items():
        if any(r["diverged"] for _, r in entries):
            continue
        # Historical repeats were performed after selection, not during tuning.
        tuning = [r["val_metrics"]["accuracy"] for run, r in entries if not run.repeat]
        ranking.append(
            {
                "config": cid,
                "params": entries[0][1]["params"],
                "val_acc_mean": st.mean(tuning),
                "seeds": [run.seed for run, _ in entries if not run.repeat],
            }
        )
    if not ranking:
        raise ValueError("no non-diverged configuration")
    ranking.sort(key=lambda r: (-r["val_acc_mean"], r["params"], r["config"]))
    cid = ranking[0]["config"]
    return {
        "model": next(iter(runs.values())).model,
        "selected_config": cid,
        "ranking": ranking,
        "exp_ids": [run.exp_id for run, _ in groups[cid]],
    }


def select(model):
    runs, _ = load_matrix(model)
    result = rank(runs, frozen_protocol())
    path = EXPERIMENTS_DIR / model / "selection.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(model, "selected:", result["selected_config"])
    return result


def selected_runs(model, proto):
    runs, _ = load_matrix(model)
    current = rank(runs, proto)
    path = EXPERIMENTS_DIR / model / "selection.json"
    if path.exists():
        stored = json.loads(path.read_text())
        if (
            stored["model"] != model
            or stored["selected_config"] != current["selected_config"]
            or stored.get("exp_ids", current["exp_ids"]) != current["exp_ids"]
        ):
            raise ValueError(f"stale selection: traffic select --model {model}")
    elif not any(r.repeat for r in runs.values()):
        raise ValueError(f"missing selection: traffic select --model {model}")
    return [runs[eid] for eid in current["exp_ids"]]


def summarize(model, proto):
    runs = selected_runs(model, proto)
    records = [r.recorded(proto) for r in runs]
    best = min(records, key=lambda r: (-r["val_metrics"]["accuracy"], r["seed"]))
    scores = [r["val_metrics"]["accuracy"] for r in records]
    eid = best["exp_id"]
    return {
        "best_config": runs[0].config_id,
        "params": best["params"],
        "seeds": [r.seed for r in runs],
        "exp_ids": [r.exp_id for r in runs],
        "val_accuracy": scores,
        "val_acc_mean": st.mean(scores),
        "val_acc_std": st.stdev(scores) if len(scores) > 1 else None,
        "delivered_exp_id": eid,
        "delivered_seed": best["seed"],
        "delivered_val_accuracy": max(scores),
        "delivered_ckpt": f"ckpt/{model}/{eid}{Path(best['ckpt']).suffix}",
        "train_seconds_mean": st.mean(r["total_train_seconds"] for r in records),
    }


def choose_default(models):
    top = max(models, key=lambda m: models[m]["val_acc_mean"])
    candidates = [
        m
        for m in models
        if m == top
        or (
            models[m]["val_acc_mean"] >= models[top]["val_acc_mean"] - TOLERANCE
            and models[m]["params"] < models[top]["params"]
        )
    ]
    return min(candidates, key=lambda m: (models[m]["params"], m)), top, candidates


def select_default():
    proto = frozen_protocol()
    models = {}
    for model in available_models():
        runs, _ = load_matrix(model)
        if not all(run.path.exists() for run in runs.values()):
            print(f"skip incomplete matrix: {model}")
            continue
        models[model] = summarize(model, proto)
    if not models:
        raise ValueError("no completed models")
    default, top, candidates = choose_default(models)
    summary = {
        "default_model": default,
        "highest_mean_model": top,
        "default_candidates": candidates,
        "models": models,
    }
    (EXPERIMENTS_DIR / "selection.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(prog="traffic select")
    parser.add_argument("--model", required=True, choices=available_models())
    select(parser.parse_args(argv).model)
