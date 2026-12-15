"""Side-by-side predictions of the delivered models.

    traffic demo
Draws 20 test images (random seed 42) plus every image in demo/ with the top-1 class and confidence of each model.
Inference only: no test_log.jsonl entry, no accuracy is computed or stored. The result for the external photos
is written to docs/demo_results.md as a separate, qualitative section.
"""

import csv
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from traffic.config import ROOT  # noqa: E402
from traffic.data.dataset import load_test_samples_for_display  # noqa: E402
from traffic.experiments.protocol import load_protocol
from traffic.gtsrb import CLASSES  # noqa: E402
from traffic.inference import predict as P  # noqa: E402
from traffic.models import get_spec  # noqa: E402

DEMO = ROOT / "demo"
NAMES = P.model_names()
SHORT = {n: get_spec(n).display_name for n in NAMES}


def short_en(c, n=24):
    s = CLASSES[c][1].replace("Speed limit", "Limit").replace(" km/h", "")
    return s if len(s) <= n else s[: n - 1] + "."


def run_all(runners, u8):
    return {n: P.predict(runners[n], u8, 1)[0] for n in NAMES}  # (class, zh, en, prob)


def draw(items, title, out, cols):
    rows = -(-len(items) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.7, rows * (3.9 + max(0, len(NAMES) - 3) * 0.35)))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, it in zip(np.ravel(axes), items):
        ax.imshow(it["img"], interpolation="nearest")
        head = f"{it['name']}\n" + (
            f"true {it['true']}: {short_en(it['true'])}" if it["true"] is not None else "no label"
        )
        ax.set_title(head, fontsize=6.5, loc="left")
        lines = []
        for n in NAMES:
            c, _, _, p = it["pred"][n]
            lines.append(
                (
                    f"{SHORT[n]}: {c} {short_en(c, 18)} {100 * p:.0f}%",
                    None if it["true"] is None else c == it["true"],
                )
            )
        for k, (txt, ok) in enumerate(lines):
            color = "black" if ok is None else ("#1a7f37" if ok else "#c62828")
            mark = "" if ok is None else (" ok" if ok else " x")
            ax.text(
                0.0, -0.06 - 0.085 * k, txt + mark, transform=ax.transAxes, fontsize=6, color=color, va="top"
            )
    fig.suptitle(title, fontsize=9)
    fig.subplots_adjust(
        left=0.01, right=0.99, top=0.955, bottom=0.05, hspace=0.55, wspace=0.08
    )  # bottom margin keeps the last row's prediction lines inside the canvas
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    runners = {n: P.make_runner(n, "torch") for n in NAMES}
    n_test = load_protocol()["split"]["n_test"]
    idx = random.Random(42).sample(range(n_test), 20)
    images, truths, paths = load_test_samples_for_display(idx)
    items = [
        {"name": path, "img": u8, "true": true, "pred": run_all(runners, u8)}  # same preprocessing as predict
        for u8, true, path in zip(images, truths, paths)
    ]
    labels = (
        {r["file"]: int(r["class_id"]) for r in csv.DictReader(open(DEMO / "labels.csv"))}
        if (DEMO / "labels.csv").exists()
        else {}
    )
    ext = []
    for p in sorted(DEMO.glob("*.png")) + sorted(DEMO.glob("*.jpg")) + sorted(DEMO.glob("*.jpeg")):
        u8, _ = P.load_image(str(p))
        ext.append(
            {
                "name": p.name,
                "img": u8,
                "true": labels.get(p.name),
                "pred": run_all(runners, u8),
                "orig": np.asarray(Image.open(p).convert("RGB")),
            }
        )
    out = ROOT / "docs" / "figures" / "demo_compare.png"
    # one figure: 20 test images then the external photos, same layout
    draw(
        items + ext,
        "Top-1 class and confidence of the delivered models. First 20: test images (seed 42). Rest: external photos (demo/). Green = matches label, red = does not.",
        out,
        cols=6,
    )
    print("wrote", out, f"({len(items)} test images + {len(ext)} external photos)")

    # external photos: separate qualitative table
    lines = [
        "# 外部照片的预测（定性参考）",
        "",
        f"`demo/` 里 {len(ext)} 张照片，标签由人工目视判断得到（`demo/labels.csv`，没有经过独立核对）。这只是展示，**不是准确率**：样本太少，而且照片不在 GTSRB 里，不能和测试集成绩混在一起。照片只做了「整张图缩放到 32×32」，没有 ROI。",
        "",
        "| 照片 | 标签 | " + " | ".join(SHORT[n] for n in NAMES) + " |",
        "|---|---|" + "---|" * len(NAMES),
    ]
    n_ok = {n: 0 for n in NAMES}
    for e in ext:
        cells = []
        for n in NAMES:
            c, _, en, p = e["pred"][n]
            ok = e["true"] is not None and c == e["true"]
            n_ok[n] += int(ok)
            cells.append(f"{'✔' if ok else '✘'} {c} {en}（{100 * p:.1f}%）")
        lines.append(f"| {e['name']} | {e['true']} {CLASSES[e['true']][1]} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "**统计（仅作定性参考，样本很少）：** "
        + "；".join(f"{SHORT[n]} {len(ext)} 张中对 {n_ok[n]} 张" for n in NAMES)
        + "。",
        "",
    ]
    wrong = [(e, n) for e in ext for n in NAMES if e["pred"][n][0] != e["true"]]
    if wrong:
        lines.append("**答错的情况（只列事实，不推测原因）：**")
        for e, n in wrong:
            c, _, en, p = e["pred"][n]
            lines.append(
                f"- {SHORT[n]} 把 {e['name']}（标签 {e['true']} {CLASSES[e['true']][1]}）预测成 {c} {en}，置信度 {100 * p:.1f}%。"
            )
    (ROOT / "docs" / "demo_results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-12:]))


if __name__ == "__main__":
    main()
