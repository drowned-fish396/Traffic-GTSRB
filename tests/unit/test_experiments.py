import json
import subprocess
import sys

import pytest

from traffic.config import ROOT
from traffic.training.experiments import available_models, build_cmd, load_matrix

def as_options(cmd):
    """['--a', '1', '--b', '2'] -> {'--a': '1', '--b': '2'} (order-insensitive comparison)."""
    i = cmd.index("--model")
    rest = cmd[i:]
    return {rest[j]: rest[j + 1] for j in range(0, len(rest), 2)}


@pytest.mark.parametrize("model,count", [("simplecnn", 14), ("resnet18", 21), ("vgg11bn", 18)])
def test_matrix_matches_recorded_runs(model, count):
    runs, _ = load_matrix(model)
    assert len(runs) == count
    for eid, cfg in runs.items():
        result = json.loads((ROOT / "experiments" / model / f"{eid}.json").read_text())
        assert result["seed"] == cfg["seed"]
        assert all(result["config"][k] == v for k, v in cfg.items() if k != "seed")


def test_all_delivered_models_have_a_config():
    assert {"simplecnn", "resnet18", "vgg11bn"} <= set(available_models())


def test_unknown_setting_rejected(tmp_path):
    (tmp_path / "simplecnn.yaml").write_text(
        "model: simplecnn\ndefaults: {optimizer: adam, lr: 0.001, seed: 0}\nexperiments:\n  X: {depth: 3}\n")
    with pytest.raises(ValueError, match="not hyperparameters"):
        load_matrix("simplecnn", tmp_path)


def test_unknown_optimizer_rejected(tmp_path):
    (tmp_path / "simplecnn.yaml").write_text(
        "model: simplecnn\ndefaults: {optimizer: lion, lr: 0.001, seed: 0}\nexperiments:\n  X: {}\n")
    with pytest.raises(ValueError, match="unknown optimizer"):
        load_matrix("simplecnn", tmp_path)


def test_build_cmd_contains_declared_hyperparameters():
    runs, _ = load_matrix("resnet18")
    cmd = build_cmd("resnet18", "R05_s2", runs["R05_s2"], python="python")
    assert cmd[:3] == ["python", "-m", "traffic.training.train"]
    opts = as_options(cmd)
    assert opts["--optimizer"] == "sgd" and opts["--lr"] == "0.05" and opts["--seed"] == "2"
    assert opts["--stem"] == "cifar"


def test_existing_results_are_skipped():
    out = subprocess.run([sys.executable, "-m", "traffic.training.run_experiments", "--model", "vgg11bn", "--dry-run",
                          "--only", "V04_s2"], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "skip V04_s2: result exists" in out.stdout
