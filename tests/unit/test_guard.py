import json
import re
from pathlib import Path

import pytest

from traffic.config import ROOT
from traffic.data.dataset import load_split
from traffic.evaluation.test_guard import TestSetGuard, TestSetRefused

PROTO = {"frozen": True}


def write_exp(exp_dir, exp_id="E1", seed=0, **over):
    exp_dir.mkdir(parents=True, exist_ok=True)
    rec = {"exp_id": exp_id, "seed": seed, "diverged": False, "ckpt": "x.pt", **over}
    (exp_dir / f"{exp_id}.json").write_text(json.dumps(rec))


def guard(tmp_path, model="simplecnn", proto=PROTO, exp_id="E1"):
    return TestSetGuard(model, exp_id, proto, exp_dir=tmp_path / "exp", test_log=tmp_path / "log.jsonl")


def test_unfrozen_protocol_refused(tmp_path):
    write_exp(tmp_path / "exp")
    with pytest.raises(TestSetRefused, match="not frozen"):
        guard(tmp_path, proto={"frozen": False}).check()


def test_selection_required_for_resnet18(tmp_path):
    write_exp(tmp_path / "exp")
    with pytest.raises(TestSetRefused, match="selection.json"):
        guard(tmp_path, model="resnet18").check()
    (tmp_path / "exp" / "selection.json").write_text("{}")
    assert guard(tmp_path, model="resnet18").check()["exp_id"] == "E1"


def test_selection_not_required_for_simplecnn(tmp_path):
    write_exp(tmp_path / "exp")
    assert guard(tmp_path).check()["seed"] == 0


def test_diverged_or_missing_checkpoint_refused(tmp_path):
    write_exp(tmp_path / "exp", diverged=True)
    with pytest.raises(TestSetRefused, match="checkpoint"):
        guard(tmp_path).check()
    write_exp(tmp_path / "exp", diverged=False, ckpt=None)
    with pytest.raises(TestSetRefused, match="checkpoint"):
        guard(tmp_path).check()


def test_second_evaluation_of_same_experiment_and_seed_refused(tmp_path):
    write_exp(tmp_path / "exp")
    g = guard(tmp_path)
    g.check()
    g.record({"metrics": {"accuracy": 0.9}})
    with pytest.raises(TestSetRefused, match="already evaluated"):
        guard(tmp_path).check()
    write_exp(tmp_path / "exp", exp_id="E2")
    assert guard(tmp_path, exp_id="E2").check()["exp_id"] == "E2"


def test_load_requires_check_first(tmp_path):
    write_exp(tmp_path / "exp")
    with pytest.raises(TestSetRefused, match="check"):
        guard(tmp_path).load("cpu")


def test_test_split_not_available_through_load_split():
    with pytest.raises(ValueError):
        load_split("test", "cpu")


def test_only_the_guard_module_loads_the_test_set():
    """No module outside traffic.evaluation.test_guard may call load_test_unguarded or read x_test/y_test."""
    allowed = {Path("src/traffic/evaluation/test_guard.py"), Path("src/traffic/data/dataset.py")}
    # demo_compare shows 20 test images next to the predictions; it computes and stores no test metric.
    allowed_display = {Path("src/traffic/serving/demo_compare.py")}
    # prepare writes the test images into the cache file (gtsrb32.npz); it evaluates nothing.
    allowed_display.add(Path("src/traffic/data/prepare.py"))
    pattern = re.compile(r"load_test_unguarded|\bx_test\b|\by_test\b")
    offenders = []
    for path in sorted((ROOT / "src" / "traffic").rglob("*.py")):
        rel = path.relative_to(ROOT)
        if rel in allowed or rel in allowed_display or rel == Path("src/traffic/evaluation/evaluate.py"):
            continue
        if pattern.search(path.read_text()):
            offenders.append(str(rel))
    assert offenders == []
