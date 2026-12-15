"""Experiment matrix loaded from configs/<model>.yaml (no model names are hard-coded here).

Two layouts are supported:
  * single-seed list:  `defaults` + `experiments: {id: overrides}` (+ optional `default_run` id list)
  * multi-seed grid:   `seeds: [...]` + `experiments: {config: settings}`; run ids are <config>_s<seed>
"""
import sys
from pathlib import Path

import yaml

from traffic.config import ROOT
from traffic.models import get_spec, model_names
from traffic.training.optimizers import OPTIMIZERS

CONFIGS_DIR = ROOT / "configs" / "models"
TRAIN_MODULE = "traffic.training.train"


def config_path(model, configs_dir=CONFIGS_DIR):
    return Path(configs_dir) / f"{model}.yaml"


def load_matrix(model, configs_dir=CONFIGS_DIR):
    """Return (runs, default_ids): runs maps experiment id -> full settings dict."""
    raw = yaml.safe_load(config_path(model, configs_dir).read_text())
    if raw.get("model") != model:
        raise ValueError(f"{config_path(model, configs_dir)}: 'model' is {raw.get('model')!r}, expected {model!r}")
    experiments = raw.get("experiments")
    if not experiments:
        raise ValueError(f"{model}: no experiments defined")
    if "seeds" in raw:
        runs = {f"{cid}_s{seed}": {**cfg, "seed": seed} for cid, cfg in experiments.items() for seed in raw["seeds"]}
        default_ids = list(runs)
    else:
        defaults = raw.get("defaults", {})
        runs = {eid: {**defaults, **cfg} for eid, cfg in experiments.items()}
        default_ids = list(raw.get("default_run", runs))
    for eid, cfg in runs.items():
        validate(model, eid, cfg)
    return runs, default_ids


def validate(model, exp_id, cfg):
    spec = get_spec(model)
    for key in ("optimizer", "lr", "seed"):
        if key not in cfg:
            raise ValueError(f"{model}/{exp_id}: missing {key!r}")
    if cfg["optimizer"] not in OPTIMIZERS:
        raise ValueError(f"{model}/{exp_id}: unknown optimizer {cfg['optimizer']!r}, available: {OPTIMIZERS.names()}")
    spec.check({k: v for k, v in cfg.items() if k in {p.name for p in spec.params}})
    unknown = set(cfg) - {"optimizer", "lr", "seed"} - {p.name for p in spec.params}
    if unknown:
        raise ValueError(f"{model}/{exp_id}: settings {sorted(unknown)} are not hyperparameters of {model}")
    for p in spec.params:
        if p.required and p.name not in cfg:
            raise ValueError(f"{model}/{exp_id}: missing required hyperparameter {p.name!r}")


def build_cmd(model, exp_id, cfg, python=None):
    cmd = [python or sys.executable, "-m", TRAIN_MODULE, "--model", model, "--exp-id", exp_id,
           "--optimizer", cfg["optimizer"], "--lr", str(cfg["lr"]), "--seed", str(cfg["seed"])]
    for p in get_spec(model).params:
        if p.name in cfg:
            cmd += ["--" + p.name.replace("_", "-"), str(cfg[p.name])]
    return cmd


def available_models(configs_dir=CONFIGS_DIR):
    return [m for m in model_names() if config_path(m, configs_dir).exists()]


def selection_required(model, configs_dir=CONFIGS_DIR):
    """Must the best configuration be selected (experiments/<model>/selection.json) before test evaluation?"""
    return bool(yaml.safe_load(config_path(model, configs_dir).read_text()).get("selection_required", True))


def report_info(model, configs_dir=CONFIGS_DIR):
    """Settings used only for reports: order, color, and which experiments repeat another with a new seed."""
    raw = yaml.safe_load(config_path(model, configs_dir).read_text())
    info = dict(raw.get("report", {}))
    info.setdefault("order", 99)
    info.setdefault("color", "#7f7f7f")
    info.setdefault("seed_repeats", {})
    info["multi_seed"] = "seeds" in raw
    info["seeds"] = list(raw.get("seeds", []))
    info["config_ids"] = [k for k in raw["experiments"] if k not in info["seed_repeats"]]
    info["repeat_ids"] = {}
    for rep, base in info["seed_repeats"].items():
        info["repeat_ids"].setdefault(base, []).append(rep)
    return info


def report_models(configs_dir=CONFIGS_DIR):
    """Models that have a config, in report order."""
    return sorted(available_models(configs_dir), key=lambda m: (report_info(m, configs_dir)["order"], m))
