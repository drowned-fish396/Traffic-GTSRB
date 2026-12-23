"""Rebuild the offline classroom exhibit from the frozen experiment and dataset."""

import csv
import json
from collections import Counter
from shutil import copyfile
from statistics import mean

from PIL import Image

from traffic import ROOT
from traffic.demo.web_demo import DISPLAY_NAMES, WEB
from traffic.gtsrb import CLASSES
from traffic.inference.preprocess import crop_resize, dataset_roi
from traffic.inference.runtime import DATASET_DIR

EXPERIMENTS = ROOT / "experiments"
IMAGES = WEB / "images"


def rows(path):
    with path.open(newline="", encoding="utf8") as f:
        yield from csv.DictReader(f)


def model_report(name, selection):
    runs = [json.loads((EXPERIMENTS / name / f"{key}.json").read_text()) for key in selection["exp_ids"]]
    config = selection["best_config"]
    configs = list(rows(ROOT / "docs" / "model" / name / "results.csv"))
    best = next(row for row in configs if row["config"] == config)
    metrics = ["val_accuracy", "test_accuracy", "test_precision_macro", "test_recall_macro", "test_f1_macro"]
    parameters = ["optimizer", "lr", "weight_decay", "momentum", "activation", "blocks", "width_mult", "stem"]
    baseline = next(row for row in configs if row["config"] in ("S00", "R01", "V00"))
    trials = []
    for row in configs:
        changes = {k: row[k] for k in parameters if row.get(k) != baseline.get(k)}
        # Only the first seed participated in the original SimpleCNN sweep.
        accuracy = float(row["val_accuracy"])
        if name == "simplecnn" and row == best:
            accuracy = selection["val_accuracy"][selection["seeds"].index(0)]
        trials.append([row["config"], changes, accuracy])
    epochs = list(zip(*(r["history"] for r in runs), strict=True))
    return {
        "name": DISPLAY_NAMES[name],
        "best": config,
        "params": selection["params"],
        "baseline": baseline["config"],
        "config": runs[0]["config"],
        "trials": trials,
        "seconds": selection["train_seconds_mean"],
        "metrics": [[float(best[k]), float(best[k + "_std"])] for k in metrics],
        "loss": {
            key: [mean(e[key + "_loss"] for e in epoch) for epoch in epochs] for key in ("train", "val")
        },
    }


def dataset_assets(protocol):
    import paddle

    from traffic.data.augment import augment

    split = list(rows(EXPERIMENTS / "split.csv"))
    counts = Counter((int(row["ClassId"]), row["split"]) for row in split)
    counts.update((int(row["ClassId"]), "test") for row in rows(DATASET_DIR / "Test.csv"))
    for i in range(len(CLASSES)):
        copyfile(DATASET_DIR / "Meta" / f"{i}.png", IMAGES / f"{i}.png")
    for i, sample in enumerate((1, 6, 9, 12)):
        copyfile(DATASET_DIR / "Test" / f"{sample:05}.png", IMAGES / f"example{i}.png")

    source = next(
        r["Path"]
        for r in split
        if r["split"] == "train" and r["ClassId"] == "14" and r["Path"].endswith("_00029.png")
    )
    path = DATASET_DIR / source
    roi = dataset_roi(path, DATASET_DIR)
    x, y, right, bottom = roi
    with Image.open(path) as image:
        image.save(IMAGES / "original.png")
        image.crop((x, y, right + 1, bottom + 1)).save(IMAGES / "crop.png")
        pixels = crop_resize(image, roi)
    Image.fromarray(pixels).save(IMAGES / "resize.png")
    paddle.seed(42)
    tensor = paddle.to_tensor(pixels, dtype="float32").transpose([2, 0, 1])[None] / 255
    augmented = augment(tensor, protocol["augmentation"])[0].transpose([1, 2, 0])
    Image.fromarray((augmented * 255).round().astype("uint8").numpy()).save(IMAGES / "augment.png")
    return [[counts[i, s] for s in ("train", "val", "test")] for i in range(len(CLASSES))]


if __name__ == "__main__":
    import yaml

    IMAGES.mkdir(exist_ok=True)
    protocol = yaml.safe_load((ROOT / "configs/protocol.yaml").read_text())
    selected = json.loads((EXPERIMENTS / "selection.json").read_text())["models"]
    data = {
        "models": [model_report(name, selected[name]) for name in DISPLAY_NAMES],
        "counts": dataset_assets(protocol),
        "protocol": protocol,
    }
    (WEB / "report.json").write_text(json.dumps(data, indent=2) + "\n")
