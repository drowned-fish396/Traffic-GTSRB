"""Paths shared by all subpackages.

The data cache location is resolved in this order:
1. environment variable AI_TRAFFIC_CACHE
2. `cache_dir` in configs/paths.yaml (optional file)
3. ~/ai-traffic-cache
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATHS_CONFIG = ROOT / "configs" / "paths.yaml"
DEFAULT_CACHE_DIR = Path.home() / "ai-traffic-cache"

EXPERIMENTS_DIR = ROOT / "experiments"
SPLIT_CSV = EXPERIMENTS_DIR / "split.csv"
DATASET_DIR = ROOT / "dataset"


def resolve_cache_dir():
    env = os.environ.get("AI_TRAFFIC_CACHE")
    if env:
        return Path(env).expanduser()
    if PATHS_CONFIG.exists():
        import yaml

        cfg = yaml.safe_load(PATHS_CONFIG.read_text()) or {}
        if cfg.get("cache_dir"):
            return Path(cfg["cache_dir"]).expanduser()
    return DEFAULT_CACHE_DIR


CACHE_DIR = resolve_cache_dir()
CKPT_DIR = CACHE_DIR / "ckpt"
