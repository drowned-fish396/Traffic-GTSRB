"""The only way to read the test set.

A test evaluation is allowed when all of these hold:
  * the protocol is frozen
  * the model's best configuration was selected first (configs/<model>.yaml: `selection_required`, default true;
    selection is recorded in experiments/<model>/selection.json)
  * the experiment has a usable checkpoint
  * (model, exp_id, seed) has not been evaluated before (experiments/test_log.jsonl)
Every evaluation is appended to the log, so each (experiment, seed) is evaluated at most once.
"""
import json
import time
from pathlib import Path

from traffic.config import EXPERIMENTS_DIR
from traffic.data.dataset import load_test_unguarded
from traffic.training.experiments import selection_required

TEST_LOG = EXPERIMENTS_DIR / "test_log.jsonl"


class TestSetRefused(Exception):
    """The guard does not allow this test evaluation."""

    __test__ = False  # not a pytest class


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class TestSetGuard:
    __test__ = False  # not a pytest class

    def __init__(self, model, exp_id, proto, exp_dir=None, test_log=TEST_LOG, configs_dir=None):
        self.model, self.exp_id, self.proto = model, exp_id, proto
        self.exp_dir = Path(exp_dir) if exp_dir else EXPERIMENTS_DIR / model
        self.test_log = Path(test_log)
        self.configs_dir = configs_dir
        self.train_json = None

    def check(self):
        """Raise TestSetRefused unless the evaluation is allowed. Returns the training result JSON."""
        if not self.proto["frozen"]:
            raise TestSetRefused("protocol.yaml is not frozen; test evaluation is not allowed yet")
        self.train_json = json.loads((self.exp_dir / f"{self.exp_id}.json").read_text())
        kwargs = {"configs_dir": self.configs_dir} if self.configs_dir else {}
        if selection_required(self.model, **kwargs) and not (self.exp_dir / "selection.json").exists():
            raise TestSetRefused(f"{self.exp_dir / 'selection.json'} is missing; the best configuration must be "
                                 "selected before any test evaluation")
        if self.train_json["diverged"] or not self.train_json["ckpt"]:
            raise TestSetRefused("this experiment has no usable checkpoint")
        seed = self.train_json["seed"]
        for rec in read_jsonl(self.test_log):
            if rec["exp_id"] == self.exp_id and rec["seed"] == seed and rec["model"] == self.model:
                raise TestSetRefused(f"test set was already evaluated for ({self.exp_id}, seed {seed}); refusing")
        return self.train_json

    def load(self, device):
        """Return (x_uint8_NCHW, y) of the test set. Only after check() passed."""
        if self.train_json is None:
            raise TestSetRefused("check() must pass before the test set is loaded")
        return load_test_unguarded(device)

    def record(self, result):
        """Write test_<exp_id>.json and append to the test log."""
        out = self.exp_dir / f"test_{self.exp_id}.json"
        out.write_text(json.dumps(result, indent=2) + "\n")
        with open(self.test_log, "a") as fh:
            fh.write(json.dumps({"model": self.model, "exp_id": self.exp_id, "seed": self.train_json["seed"],
                                 "accuracy": result["metrics"]["accuracy"],
                                 "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
        return out
