import pytest

from traffic.experiments.config import load_matrix
from traffic.experiments.protocol import frozen_protocol
from traffic.experiments.selection import choose_default, rank, summarize


def test_historical_selection():
    proto = frozen_protocol()
    choices = {m: summarize(m, proto) for m in ("simplecnn", "resnet18", "vgg11bn")}
    assert [v["best_config"] for v in choices.values()] == ["S00", "R01", "V04"]
    assert [v["delivered_exp_id"] for v in choices.values()] == ["S00", "R01_s1", "V04_s2"]
    assert choose_default(choices)[0] == "resnet18"


def test_tolerance():
    models = {
        "a": {"val_acc_mean": 0.99, "params": 20},
        "b": {"val_acc_mean": 0.989, "params": 10},
        "c": {"val_acc_mean": 0.987, "params": 5},
    }
    assert choose_default(models)[0] == "b"


def test_missing_seed_and_divergence(monkeypatch):
    runs, _ = load_matrix("vgg11bn")
    cls = type(next(iter(runs.values())))
    original = cls.recorded
    proto = frozen_protocol()
    monkeypatch.setattr(cls, "recorded", lambda r, p: None if r.exp_id == "V04_s1" else original(r, p))
    with pytest.raises(ValueError, match="missing run"):
        rank(runs, proto)
    monkeypatch.setattr(
        cls, "recorded", lambda r, p: {"diverged": True} if r.exp_id == "V04_s1" else original(r, p)
    )
    assert rank(runs, proto)["selected_config"] != "V04"
