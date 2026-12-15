"""Avoid repeated formal evaluation; the CLI resolves the winning configuration first."""

import json
import time
from pathlib import Path

from traffic.config import EXPERIMENTS_DIR
from traffic.data.dataset import load_test_unguarded

TEST_LOG = EXPERIMENTS_DIR / "test_log.jsonl"


class TestSetRefused(ValueError):
    """The guard does not allow this test evaluation."""

    __test__ = False  # not a pytest class


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class TestSetGuard:
    __test__ = False  # not a pytest class

    def __init__(self, model, exp_id, proto, exp_dir=None, test_log=TEST_LOG):
        self.model, self.exp_id, self.proto = model, exp_id, proto
        self.exp_dir = Path(exp_dir) if exp_dir else EXPERIMENTS_DIR / model
        self.test_log = Path(test_log)
        self.train_json = None

    def check(self):
        """Raise TestSetRefused unless the evaluation is allowed. Returns the training result JSON."""
        self.train_json = None
        if not self.proto["frozen"]:
            raise TestSetRefused("protocol is not frozen")
        record = json.loads((self.exp_dir / f"{self.exp_id}.json").read_text())
        if record.get("subset") or record["diverged"] or not record["ckpt"]:
            raise TestSetRefused("no usable formal checkpoint")
        if self.already_evaluated(record["seed"]):
            raise TestSetRefused(f"{self.exp_id}: already evaluated")
        self.train_json = record
        return self.train_json

    def already_evaluated(self, seed):
        return any(
            (r["model"], r["exp_id"], r["seed"]) == (self.model, self.exp_id, seed)
            for r in read_jsonl(self.test_log)
        )

    def load(self, device):
        """Return (x_uint8_NCHW, y) of the test set. Only after check() passed."""
        if self.train_json is None:
            raise TestSetRefused("check() must pass before the test set is loaded")
        return load_test_unguarded(device)

    def record(self, result):
        """Write test_<exp_id>.json and append to the test log."""
        if self.train_json is None:
            raise TestSetRefused("check() must pass before recording")
        out = self.exp_dir / f"test_{self.exp_id}.json"
        out.write_text(json.dumps(result, indent=2) + "\n")
        with open(self.test_log, "a") as fh:
            fh.write(
                json.dumps(
                    {
                        "model": self.model,
                        "exp_id": self.exp_id,
                        "seed": self.train_json["seed"],
                        "accuracy": result["metrics"]["accuracy"],
                        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )
                + "\n"
            )
        self.train_json = None
        return out
