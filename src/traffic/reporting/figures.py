"""Figures for arbitrary configuration IDs and seed counts."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from traffic.config import ROOT

FIG = ROOT / "docs" / "figures"


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=120)
    plt.close(fig)


def plot(model, summary, items):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key in zip(axes, ["loss", "acc"]):
        for r, _ in items:
            for split, style in [("train", "-"), ("val", "--")]:
                h = r["history"]
                ax.plot(
                    [e["epoch"] for e in h],
                    [e[f"{split}_{key}"] for e in h],
                    style,
                    label=f"{split} {r['seed']}",
                )
        ax.set(title=key, xlabel="epoch")
        ax.legend(fontsize=8)
    save(fig, model + "_history")
    fig, ax = plt.subplots(figsize=(max(8, len(summary) * 0.75), 4))
    x = np.arange(len(summary))
    for i, key in enumerate(["accuracy", "precision_macro", "recall_macro"]):
        ax.bar(x + (i - 1) * 0.25, [r.get("val_" + key, np.nan) for r in summary], 0.25, label=key)
    ax.set_xticks(x, [r["config"] for r in summary], rotation=30)
    ax.set(title=f"{model}: validation", ylim=(0, 1.2))
    ax.legend(ncol=3)
    save(fig, model + "_validation")
    figures = ["history", "validation"]
    tests = [t for _, t in items if t]
    if tests:
        fig, ax = plt.subplots(figsize=(8, 6))
        matrix = np.sum([t["confusion_matrix"] for t in tests], axis=0)
        fig.colorbar(ax.imshow(matrix, cmap="Blues"), ax=ax)
        ax.set(title="Test confusion (sum over evaluated seeds)", xlabel="prediction", ylabel="label")
        save(fig, model + "_test_confusion")
        fig, ax = plt.subplots(figsize=(11, 4))
        recall = np.array([t["per_class"]["recall"] for t in tests])
        ax.bar(np.arange(recall.shape[1]), recall.mean(0))
        ax.set(title="Mean test recall", xlabel="class")
        save(fig, model + "_test_recall")
        figures += ["test_confusion", "test_recall"]
    return figures


def compare_cost(models):
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, row in models.items():
        ax.scatter(row["params"], row["val_acc_mean"], label=name)
    ax.set(xlabel="Parameters (log scale)", xscale="log", ylabel="Mean validation accuracy")
    ax.legend()
    save(fig, "validation_cost")
