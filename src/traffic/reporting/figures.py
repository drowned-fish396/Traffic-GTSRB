"""Figures for one model, saved to docs/figures/<model>_*.png (English text only).

    python -m traffic.reporting.figures --model simplecnn
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from traffic.config import ROOT  # noqa: E402
from traffic.inference.classes import CLASSES  # noqa: E402
from traffic.models import get_spec  # noqa: E402
from traffic.training.experiments import report_info, report_models  # noqa: E402

FIG = ROOT / "docs" / "figures"
N_VAL = 7829


def load(model, exp_id, prefix=""):
    return json.loads((ROOT / "experiments" / model / f"{prefix}{exp_id}.json").read_text())


def val_correct(model, exp_id):
    return round(load(model, exp_id)["val_metrics"]["accuracy"] * N_VAL)


def plot_factors(model):
    # each panel: factor level -> val accuracy (seed 0); S00 is the baseline level in every panel
    panels = [
        ("Learning rate (Adam)", [("1e-4", "S02"), ("1e-3", "S00"), ("1e-2", "S01")]),
        ("Optimizer", [("Adam\n1e-3", "S00"), ("AdamW\n1e-3", "S04"), ("SGD\n0.05", "S03")]),
        ("Activation", [("ReLU", "S00"), ("LeakyReLU", "S05"), ("GELU", "S06")]),
        ("Width multiplier", [("0.5x", "S07"), ("1x", "S00"), ("2x", "S08")]),
        ("Conv blocks", [("2", "S09"), ("3", "S00"), ("4", "S10")]),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.8), sharey=True)
    for ax, (title, levels) in zip(axes, panels):
        accs = [load(model, e)["val_metrics"]["accuracy"] * 100 for _, e in levels]
        bars = ax.bar([l for l, _ in levels], accs, color=["#4c78a8" if e != "S00" else "#f58518" for _, e in levels])
        for b, (_, e), a in zip(bars, levels, accs):
            ax.text(b.get_x() + b.get_width() / 2, a + 0.15, f"{e}\n{a:.2f}", ha="center", va="bottom", fontsize=7)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(89, 100.8)
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_ylabel("Validation accuracy (%)")
    fig.suptitle("SimpleCNN: effect of each factor on validation accuracy (seed 0, orange = baseline S00)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / f"{model}_factors.png", dpi=150)
    plt.close(fig)


def plot_curves(model):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    runs = [("S00", "Baseline = best config, seed 0 (S00)", "#f58518", "-"),
            ("F1", "Best config, seed 1 (F1)", "#4c78a8", "--"),
            ("F2", "Best config, seed 2 (F2)", "#54a24b", ":")]
    for exp_id, label, color, ls in runs:
        h = load(model, exp_id)["history"]
        ep = [e["epoch"] for e in h]
        axes[0].plot(ep, [e["train_loss"] for e in h], color=color, ls=ls, label=f"{label} train")
        axes[0].plot(ep, [e["val_loss"] for e in h], color=color, ls=ls, alpha=0.5, label=f"{label} val")
        axes[1].plot(ep, [e["train_acc"] * 100 for e in h], color=color, ls=ls, label=f"{label} train")
        axes[1].plot(ep, [e["val_acc"] * 100 for e in h], color=color, ls=ls, alpha=0.5, label=f"{label} val")
    axes[0].set_yscale("log"); axes[0].set_ylabel("Loss (log scale)")
    axes[1].set_ylim(85, 100.2); axes[1].set_ylabel("Accuracy (%)")
    for ax in axes:
        ax.set_xlabel("Epoch"); ax.grid(alpha=0.3)
    axes[1].legend(fontsize=6, loc="lower right")
    fig.suptitle("SimpleCNN training curves (the best configuration is the baseline, so its curves are the baseline's)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / f"{model}_curves.png", dpi=150)
    plt.close(fig)


def plot_confusion(model):
    t = load(model, "S00", "test_")
    cm = np.array(t["confusion_matrix"], dtype=float)
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xlabel("Predicted class id"); ax.set_ylabel("True class id")
    ax.set_xticks(range(0, 43, 3)); ax.set_yticks(range(0, 43, 3))
    fig.colorbar(im, ax=ax, label="Row-normalized rate (recall on the diagonal)")
    ax.set_title("SimpleCNN S00 (seed 0) confusion matrix on the test set")
    off = [(norm[i, j], i, j, int(cm[i, j])) for i in range(43) for j in range(43) if i != j and cm[i, j] >= 5]
    for _, i, j, n in sorted(off, reverse=True)[:6]:
        ax.annotate(str(n), (j, i), color="red", fontsize=7, ha="center", va="center")
    fig.tight_layout()
    fig.savefig(FIG / f"{model}_confusion.png", dpi=150)
    plt.close(fig)


def plot_per_class_recall(model):
    T = [load(model, e, "test_") for e in ("S00", "F1", "F2")]
    rec = np.array([t["per_class"]["recall"] for t in T]) * 100
    mean, sd = rec.mean(0), rec.std(0, ddof=1)
    fig, ax = plt.subplots(figsize=(13, 5))
    colors = ["#e45756" if m < 97 else "#4c78a8" for m in mean]
    upper = np.minimum(sd, 100 - mean)  # recall cannot exceed 100%, clip the upper error bar
    ax.bar(range(43), mean, yerr=np.vstack([sd, upper]), color=colors, capsize=2, error_kw={"lw": 0.8})
    ax.set_xticks(range(43)); ax.set_xticklabels([str(c) for c in range(43)], fontsize=7)
    ax.set_ylim(75, 101); ax.set_xlabel("Class id"); ax.set_ylabel("Test recall (%)")
    ax.grid(axis="y", alpha=0.3)
    low = np.argsort(mean)[:3]
    note = "Lowest mean recall: " + "; ".join(f"{c} {CLASSES[c][1]} ({mean[c]:.1f}%)" for c in low)
    ax.set_title("SimpleCNN per-class test recall (mean and std over seeds 0, 1, 2; red = mean below 97%; upper error bar clipped at 100%)", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.text(0.5, 0.012, note, ha="center", fontsize=8)
    fig.savefig(FIG / f"{model}_per_class_recall.png", dpi=150)
    plt.close(fig)


# ---------------- multi-seed models (resnet18): ids are <config>_s<seed> ----------------
_INFO = {m: report_info(m) for m in report_models()}
MULTI_CFGS = {m: i["config_ids"] for m, i in _INFO.items() if i["multi_seed"]}
SEEDS = next((tuple(i["seeds"]) for i in _INFO.values() if i["multi_seed"]), ())
NAMES = {m: get_spec(m).display_name for m in _INFO}
OPT_COLOR = {"adam": "#4c78a8", "adamw": "#54a24b", "sgd": "#e45756"}


def seed_vals(model, cfg, key="val_acc_pct"):
    out = []
    for s in SEEDS:
        r = load(model, f"{cfg}_s{s}")
        out.append(r["val_metrics"]["accuracy"] * 100)
    return np.array(out)


def selection(model):
    return json.loads((ROOT / "experiments" / model / "selection.json").read_text())["selected_config"]


def bar_with_points(ax, x, vals, color, width=0.7):
    ax.bar(x, vals.mean(), width, yerr=vals.std(ddof=1), color=color, capsize=3, error_kw={"lw": 1})
    ax.scatter([x] * len(vals), vals, color="k", s=10, zorder=3)


def plot_stem(model):
    fig, ax = plt.subplots(figsize=(4.8, 4))
    for i, (cfg, lab) in enumerate([("R00", "orig stem\n7x7 s2 + maxpool\n(R00)"), ("R01", "cifar stem\n3x3 s1, no pool\n(R01)")]):
        v = seed_vals(model, cfg)
        bar_with_points(ax, i, v, "#9d9d9d" if cfg == "R00" else "#4c78a8")
        ax.text(i, v.max() + 0.12, f"{v.mean():.2f}", ha="center", fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["orig stem\n7x7 s2 + maxpool\n(R00)", "cifar stem\n3x3 s1, no pool\n(R01)"], fontsize=8)
    ax.set_ylim(97, 100.4); ax.set_ylabel("Validation accuracy (%)")
    ax.set_title("ResNet18 first-layer change (Adam 1e-3)\nmean, sample std (n-1), dots = seeds 0/1/2", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / f"{model}_stem.png", dpi=150); plt.close(fig)


def plot_optim(model):
    skip = _INFO[model].get("exclude_from_optimizer_plots", [])  # e.g. R00, the original-stem variant, is not an optimizer config
    cfgs = [c for c in MULTI_CFGS[model] if c not in skip]
    infos = {c: load(model, f"{c}_s0")["config"] for c in cfgs}
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, c in enumerate(cfgs):
        v = seed_vals(model, c)
        bar_with_points(ax, i, v, OPT_COLOR[infos[c]["optimizer"]])
        ax.text(i, v.max() + 0.12, f"{v.mean():.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(cfgs)))
    ax.set_xticklabels([f"{c}\n{infos[c]['optimizer']}\nlr {infos[c]['lr']:g}" for c in cfgs], fontsize=8)
    ax.set_ylim(*_INFO[model]["ylim"]); ax.set_ylabel("Validation accuracy (%)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=OPT_COLOR[o]) for o in ("adam", "adamw", "sgd")]
    ax.legend(handles, ["Adam (wd 0)", "AdamW (wd 1e-2)", "SGD m0.9 (wd 5e-4)"], fontsize=8, loc="lower left")
    name = _INFO[model]["title"]
    ax.set_title(f"{name}: optimizer and learning rate; mean, sample std (n-1), dots = seeds 0/1/2\n"
                 "weight decay changes together with the optimizer", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / f"{model}_optim.png", dpi=150); plt.close(fig)


def plot_curves_multi(model):
    best = selection(model)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for s, color, ls in zip(SEEDS, ("#f58518", "#4c78a8", "#54a24b"), ("-", "--", ":")):
        h = load(model, f"{best}_s{s}")["history"]
        ep = [e["epoch"] for e in h]
        axes[0].plot(ep, [e["train_loss"] for e in h], color=color, ls=ls, label=f"seed {s} train")
        axes[0].plot(ep, [e["val_loss"] for e in h], color=color, ls=ls, alpha=0.5, label=f"seed {s} val")
        axes[1].plot(ep, [e["train_acc"] * 100 for e in h], color=color, ls=ls, label=f"seed {s} train")
        axes[1].plot(ep, [e["val_acc"] * 100 for e in h], color=color, ls=ls, alpha=0.5, label=f"seed {s} val")
    axes[0].set_yscale("log"); axes[0].set_ylabel("Loss (log scale)")
    axes[1].set_ylim(92, 100.2); axes[1].set_ylabel("Accuracy (%)")
    for ax in axes:
        ax.set_xlabel("Epoch"); ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7, loc="lower right")
    fig.suptitle(f"{NAMES[model]} best configuration {best}: training curves, seeds 0, 1, 2", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / f"{model}_curves.png", dpi=150); plt.close(fig)


def plot_confusion_multi(model):
    best = selection(model)
    t = load(model, f"{best}_s0", "test_")
    cm = np.array(t["confusion_matrix"], dtype=float)
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xlabel("Predicted class id"); ax.set_ylabel("True class id")
    ax.set_xticks(range(0, 43, 3)); ax.set_yticks(range(0, 43, 3))
    fig.colorbar(im, ax=ax, label="Row-normalized rate (recall on the diagonal)")
    ax.set_title(f"{NAMES[model]} {best} (seed 0) confusion matrix on the test set")
    off = [(cm[i, j], i, j) for i in range(43) for j in range(43) if i != j and cm[i, j] >= 5]
    for n, i, j in sorted(off, reverse=True)[:6]:
        ax.annotate(str(int(n)), (j, i), color="red", fontsize=7, ha="center", va="center")
    fig.tight_layout(); fig.savefig(FIG / f"{model}_confusion.png", dpi=150); plt.close(fig)


def plot_per_class_multi(model):
    best = selection(model)
    T = [load(model, f"{best}_s{s}", "test_") for s in SEEDS]
    rec = np.array([t["per_class"]["recall"] for t in T]) * 100
    mean, sd = rec.mean(0), rec.std(0, ddof=1)
    fig, ax = plt.subplots(figsize=(13, 5))
    colors = ["#e45756" if m < 97 else "#4c78a8" for m in mean]
    upper = np.minimum(sd, 100 - mean)
    ax.bar(range(43), mean, yerr=np.vstack([sd, upper]), color=colors, capsize=2, error_kw={"lw": 0.8})
    ax.set_xticks(range(43)); ax.set_xticklabels([str(c) for c in range(43)], fontsize=7)
    ax.set_ylim(min(75, np.floor((mean - sd).min() / 5) * 5), 101)  # keep the axis low enough to show every bar and error bar
    ax.set_xlabel("Class id"); ax.set_ylabel("Test recall (%)"); ax.grid(axis="y", alpha=0.3)
    low = np.argsort(mean)[:3]
    note = "Lowest mean recall: " + "; ".join(f"{c} {CLASSES[c][1]} ({mean[c]:.1f}%)" for c in low)
    ax.set_title(f"{NAMES[model]} {best} per-class test recall (mean and std over seeds 0, 1, 2; red = mean below 97%; upper error bar clipped at 100%)", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.text(0.5, 0.012, note, ha="center", fontsize=8)
    fig.savefig(FIG / f"{model}_per_class_recall.png", dpi=150); plt.close(fig)


# figure functions per kind of model; a model chooses its kind through its config (seeds -> multi-seed)
def figure_functions(model):
    if not _INFO[model]["multi_seed"]:
        return (plot_factors, plot_curves, plot_confusion, plot_per_class_recall)
    fns = (plot_optim, plot_curves_multi, plot_confusion_multi, plot_per_class_multi)
    return ((plot_stem,) + fns) if "stem" in [p.name for p in get_spec(model).params] else fns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(_INFO))
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    for fn in figure_functions(args.model):
        fn(args.model)
        print("done", fn.__name__)


if __name__ == "__main__":
    main()
