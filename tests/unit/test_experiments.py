import json

import pytest

from traffic.config import ROOT
from traffic.experiments.config import available_models, load_matrix
from traffic.experiments.protocol import frozen_protocol


@pytest.mark.parametrize("model,count", [("simplecnn", 14), ("resnet18", 21), ("vgg11bn", 18)])
def test_matrix_matches_recorded_runs(model, count):
    runs, _ = load_matrix(model)
    assert len(runs) == count
    proto = frozen_protocol()
    for eid, cfg in runs.items():
        result = json.loads((ROOT / "experiments" / model / f"{eid}.json").read_text())
        assert result["seed"] == cfg.seed
        assert cfg.recorded(proto) == result


def test_all_delivered_models_have_a_config():
    assert {"simplecnn", "resnet18", "vgg11bn"} <= set(available_models())


def test_unknown_setting_rejected(tmp_path):
    (tmp_path / "simplecnn.yaml").write_text(
        "model: simplecnn\ndefaults: {optimizer: adam, lr: 0.001, seed: 0}\nexperiments:\n  X: {depth: 3}\n"
    )
    with pytest.raises(ValueError, match="unknown hyperparameters"):
        load_matrix("simplecnn", tmp_path)


def test_unknown_optimizer_rejected(tmp_path):
    (tmp_path / "simplecnn.yaml").write_text(
        "model: simplecnn\ndefaults: {optimizer: lion, lr: 0.001, seed: 0}\nexperiments:\n  X: {}\n"
    )
    with pytest.raises(ValueError, match="unknown optimizer"):
        load_matrix("simplecnn", tmp_path)


def test_changed_configuration_rejected():
    from dataclasses import replace

    runs, _ = load_matrix("resnet18")
    with pytest.raises(ValueError, match="configuration conflict"):
        replace(runs["R01_s0"], lr=0.07).recorded(frozen_protocol())


@pytest.mark.parametrize("field", ["seeds: [1, 1]", "model: simplecnn"])
def test_duplicate_settings(tmp_path, field):
    (tmp_path / "simplecnn.yaml").write_text(
        f"model: simplecnn\n{field}\nexperiments: {{X: {{optimizer: adam, lr: 0.01}}}}"
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_matrix("simplecnn", tmp_path)


def test_existing_results_are_skipped(capsys):
    from traffic.experiments.runner import main

    main(["--model", "vgg11bn", "--dry-run", "--only", "V04_s2"])
    assert "skip V04_s2: result exists" in capsys.readouterr().out


def test_defaults_expand_three_seeds(tmp_path):
    (tmp_path / "resnet18.yaml").write_text(
        "model: resnet18\ndefaults: {optimizer: adam, lr: 0.001, stem: cifar}\nexperiments: {A: {}, B: {stem: orig}}"
    )
    runs, ids = load_matrix("resnet18", tmp_path)
    assert ids == ["A_s0", "A_s1", "A_s2", "B_s0", "B_s1", "B_s2"]
    assert runs["B_s1"].model_params == {"stem": "orig"}
