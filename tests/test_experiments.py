import subprocess
import sys

import pytest

from traffic.config import ROOT
from traffic.training.experiments import available_models, build_cmd, load_matrix

BASELINE = "e880b02"


def baseline_commands():
    """Commands the baseline src/run_experiments.py would build, as {exp_id: {option: value}}."""
    try:
        src = subprocess.check_output(["git", "show", f"{BASELINE}:src/run_experiments.py"], cwd=ROOT, text=True,
                                      stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("baseline commit not available")
    ns = {"__name__": "baseline", "__file__": str(ROOT / "src" / "run_experiments.py")}
    exec(compile(src.split("\ndef main")[0], "baseline", "exec"), ns)
    out = {}
    for stage, runs in ns["MATRIX"].items():
        for exp_id, over in runs.items():
            cfg = {**(ns["BASE"] if stage == "simplecnn" else {}), **over}
            out[(stage, exp_id)] = ns["build_cmd"](stage, exp_id, cfg)
    return out, ns["DEFAULT_STAGE_IDS"]


def as_options(cmd):
    """['--a', '1', '--b', '2'] -> {'--a': '1', '--b': '2'} (order-insensitive comparison)."""
    i = cmd.index("--model")
    rest = cmd[i:]
    return {rest[j]: rest[j + 1] for j in range(0, len(rest), 2)}


def test_yaml_matrix_builds_the_same_commands_as_baseline():
    old, old_default = baseline_commands()
    new = {}
    for model in ("simplecnn", "resnet18", "vgg11bn"):
        runs, default_ids = load_matrix(model)
        assert default_ids == old_default[model], model
        for exp_id, cfg in runs.items():
            new[(model, exp_id)] = build_cmd(model, exp_id, cfg)
    assert set(new) == set(old)
    for key in old:
        assert as_options(new[key]) == as_options(old[key]), key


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
