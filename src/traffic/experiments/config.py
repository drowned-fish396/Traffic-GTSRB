"""Expand a model YAML into validated, fully specified runs."""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from traffic.config import EXPERIMENTS_DIR, ROOT
from traffic.models import get_spec, model_names
from traffic.training.optimizers import OPTIMIZERS

CONFIGS_DIR = ROOT / "configs" / "models"


class UniqueKeys(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value):
            raise ValueError(f"duplicate YAML key near line {node.start_mark.line + 1}")
        return result


def available_models():
    return [name for name in model_names() if (CONFIGS_DIR / f"{name}.yaml").is_file()]


@dataclass(frozen=True)
class ExperimentConfig:
    model: str
    exp_id: str
    config_id: str
    seed: int
    optimizer: str
    lr: float
    model_params: dict
    repeat: bool = False

    @property
    def path(self):
        return EXPERIMENTS_DIR / self.model / f"{self.exp_id}.json"

    def settings(self, proto):
        wd = proto["weight_decay"]
        return dict(
            optimizer=self.optimizer,
            lr=self.lr,
            weight_decay=wd[self.optimizer],
            momentum=wd["sgd_momentum"] if self.optimizer == "sgd" else None,
            epochs=proto["epochs"],
            batch_size=proto["batch_size"],
            **self.model_params,
        )

    def recorded(self, proto):
        if not self.path.exists():
            return None
        result = json.loads(self.path.read_text())
        expected = dict(
            model=self.model,
            exp_id=self.exp_id,
            seed=self.seed,
            subset=0,
            protocol_frozen=True,
        )
        mismatch = [k for k, v in expected.items() if result.get(k) != v]
        saved = result["config"]
        requested = self.settings(proto)
        mismatch.extend(
            f"{k}: {saved.get(k)} -> {requested.get(k)}"
            for k in saved.keys() | requested.keys()
            if saved.get(k) != requested.get(k) or k not in saved or k not in requested
        )
        if mismatch:
            raise ValueError(f"{self.model}/{self.exp_id}: configuration conflict: {mismatch}; use a new ID")
        return result


def make_run(model, eid, cid, seed, settings, repeat=False):
    if (
        not isinstance(eid, str)
        or not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]*", eid)
        or eid == "selection"
        or eid.startswith("test_")
    ):
        raise ValueError(f"invalid experiment ID: {eid}")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError(f"{eid}: invalid seed")
    cfg = settings.copy()
    opt = cfg.pop("optimizer", None)
    lr = cfg.pop("lr", None)
    if not isinstance(opt, str) or opt not in OPTIMIZERS:
        raise ValueError(f"{eid}: unknown optimizer {opt}")
    if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
        raise ValueError(f"{eid}: invalid lr")
    spec = get_spec(model)
    for p in spec.params:
        if p.required and p.name not in cfg:
            raise ValueError(f"{eid}: missing {p.name}")
        cfg.setdefault(p.name, p.default)
    spec.check(cfg)
    return ExperimentConfig(model, eid, cid, seed, opt, lr, cfg, repeat)


def read_config(model, configs_dir=CONFIGS_DIR):
    path = Path(configs_dir) / f"{model}.yaml"
    try:
        raw = yaml.load(path.read_text(), Loader=UniqueKeys)
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    allowed = {
        "model",
        "seeds",
        "defaults",
        "experiments",
        "default_run",
        "seed_repeats",
    }
    if not isinstance(raw, dict) or raw.get("model") != model or set(raw) - allowed:
        raise ValueError(f"{model}: invalid model or unknown YAML fields")
    configs = raw.get("experiments")
    defaults = raw.get("defaults", {})
    if not isinstance(configs, dict) or not configs or not isinstance(defaults, dict):
        raise ValueError(f"{model}: invalid experiments/defaults")
    return raw


def load_matrix(model, configs_dir=CONFIGS_DIR):
    raw = read_config(model, configs_dir)
    configs = raw["experiments"]
    defaults = raw.get("defaults", {})
    # Explicit seed per run preserves legacy IDs (S00, F1, F2).
    legacy = "seed" in defaults and "seeds" not in raw
    seeds = raw.get("seeds", [0, 1, 2])
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(s) is not int for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError(f"{model}: invalid or duplicate seeds")
    repeats = raw.get("seed_repeats", {})
    if not isinstance(repeats, dict) or (repeats and not legacy) or not set(repeats) <= configs.keys():
        raise ValueError(f"{model}: invalid seed_repeats")
    runs = {}
    for key, overrides in configs.items():
        if not isinstance(key, str) or not isinstance(overrides, dict):
            raise ValueError(f"{model}: expected named experiment with settings")
        cfg = {**defaults, **overrides}
        for seed in [cfg.pop("seed")] if legacy else seeds:
            eid = key if legacy else f"{key}_s{seed}"
            runs[eid] = make_run(model, eid, repeats.get(key, key), seed, cfg, key in repeats)
    for key, base in repeats.items():
        if base not in runs or base in repeats or configs[key].keys() - {"seed"} or configs[base]:
            raise ValueError(f"invalid historical repeat {key}")
    ids = raw.get("default_run", list(runs))
    if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids) or not set(ids) <= runs.keys():
        raise ValueError(f"{model}: invalid default_run")
    return runs, ids
