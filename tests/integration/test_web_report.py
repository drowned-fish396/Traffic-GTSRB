"""The classroom report must work without a local GTSRB installation."""

import json
from statistics import mean, stdev

import pytest
from PIL import Image

from traffic import ROOT
from traffic.demo.web_demo import ASSETS, CLASS_CATALOG, DISPLAY_NAMES, META_IMAGES, WEB

REPORT = json.loads((WEB / "report.json").read_text())


def test_offline_assets_and_split():
    for path in ("/", "/dataset", "/experiments", "/training", "/comparison"):
        assert ASSETS[path][1].startswith("text/html")
    for filename, _ in ASSETS.values():
        assert (WEB / filename).is_file()
    assert len(REPORT["counts"]) == len(CLASS_CATALOG) == 43
    assert [sum(group) for group in zip(*REPORT["counts"])] == [31380, 7829, 12630]
    for item in CLASS_CATALOG:
        path = META_IMAGES[item["image"]]
        assert path.is_relative_to(WEB)
        with Image.open(path) as image:
            image.verify()
    for name in ["original", "crop", "resize", "augment", *(f"example{i}" for i in range(4))]:
        assert f"/images/{name}.png" in ASSETS


@pytest.mark.parametrize("index,name", list(enumerate(DISPLAY_NAMES)))
def test_report_matches_selected_runs(index, name):
    experiments = ROOT / "experiments"
    selection = json.loads((experiments / "selection.json").read_text())["models"][name]
    model = REPORT["models"][index]
    assert model["name"] == DISPLAY_NAMES[name]
    assert model["best"] == selection["best_config"]
    assert len(model["trials"]) == (12, 7, 6)[index]
    assert model["seconds"] == selection["train_seconds_mean"]
    if name == "simplecnn":
        assert model["trials"][0][2] == selection["val_accuracy"][0]
    runs = selection["exp_ids"]
    assert len(runs) == 3
    history = [json.loads((experiments / name / f"{run}.json").read_text())["history"] for run in runs]
    for split in ("train", "val"):
        expected = [mean(run[i][f"{split}_loss"] for run in history) for i in range(20)]
        assert model["loss"][split] == pytest.approx(expected)
    tests = [json.loads((experiments / name / f"test_{run}.json").read_text())["metrics"] for run in runs]
    metrics = [selection["val_accuracy"]]
    for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
        metrics.append([test[key] for test in tests])
    for values, pair in zip(metrics, model["metrics"], strict=True):
        assert pair == pytest.approx([mean(values), stdev(values)])
