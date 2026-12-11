"""Frozen training protocol (experiments/protocol.yaml) and its sha256 check."""
import hashlib
from pathlib import Path

import yaml

from traffic.config import EXPERIMENTS_DIR, SPLIT_CSV

PROTOCOL = EXPERIMENTS_DIR / "protocol.yaml"
FROZEN_HASHES = EXPERIMENTS_DIR / "frozen_hashes.txt"
REQUIRED = ("frozen", "input", "normalize", "split", "augmentation", "loss", "batch_size", "lr_schedule",
            "precision", "weight_decay", "epochs", "model_selection", "seeds", "reproducibility")


def load_protocol(path=PROTOCOL):
    proto = yaml.safe_load(Path(path).read_text())
    missing = [k for k in REQUIRED if k not in proto]
    if missing:
        raise ValueError(f"{path}: missing fields {missing}")
    return proto


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_files():
    return {PROTOCOL.name: PROTOCOL, SPLIT_CSV.name: SPLIT_CSV}


def write_frozen_hashes(path=FROZEN_HASHES):
    Path(path).write_text("".join(f"{sha256(p)}  {name}\n" for name, p in frozen_files().items()))


def verify_frozen_hashes(path=FROZEN_HASHES):
    """Return the names of frozen files whose sha256 no longer matches the recorded value."""
    recorded = dict(reversed(line.split(None, 1)) for line in Path(path).read_text().splitlines() if line.strip())
    recorded = {name.strip(): digest for name, digest in recorded.items()}
    return [name for name, p in frozen_files().items() if recorded.get(name) != sha256(p)]
