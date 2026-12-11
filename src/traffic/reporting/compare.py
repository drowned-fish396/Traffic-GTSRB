"""Cross-model summary.

    python -m traffic.reporting.compare             # writes selection.json if missing, then docs/comparison.md + 3 figures
    python -m traffic.reporting.compare --reselect  # rewrite selection.json (validation data only)
Never runs a test evaluation and never writes test_log.jsonl. Test numbers are read from existing test_*.json files for reporting only.
"""
import argparse
import datetime
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from traffic.config import CKPT_DIR, ROOT  # noqa: E402
from traffic.inference.classes import CLASSES  # noqa: E402
from traffic.models import get_spec  # noqa: E402
from traffic.training.experiments import load_matrix, report_info, report_models  # noqa: E402

FIG = ROOT / "docs" / "figures"
EXP = ROOT / "experiments"
CKPT = CKPT_DIR
N_VAL = 7829
SEEDS = (0, 1, 2)
TOL = 0.001  # 0.1 percentage points, as a fraction


def best_runs(model):
    """(best config id, [(seed, exp_id), ...]) for each model."""
    info = INFO[model]
    if not info["multi_seed"]:  # fixed best configuration; its repeats with other seeds are listed in the config
        cfg = info["best_config"]
        return cfg, [(0, cfg)] + [(s, e) for s, e in enumerate(info["repeat_ids"][cfg], 1)]
    cfg = json.loads((EXP / model / "selection.json").read_text())["selected_config"]
    return cfg, [(s, f"{cfg}_s{s}") for s in SEEDS]


def summarize(model):
    cfg, runs = best_runs(model)
    rs = [(s, e, json.loads((EXP / model / f"{e}.json").read_text())) for s, e in runs]
    accs = [r["val_metrics"]["accuracy"] for _, _, r in rs]
    # delivered seed: highest validation accuracy, ties -> smaller seed number
    s_best, e_best, r_best = sorted(rs, key=lambda x: (-x[2]["val_metrics"]["accuracy"], x[0]))[0]
    return {
        "best_config": cfg, "params": rs[0][2]["params"],
        "seeds": [s for s, _, _ in rs], "exp_ids": [e for _, e, _ in rs],
        "val_correct": [round(a * N_VAL) for a in accs], "val_accuracy": accs,
        "val_acc_mean": st.mean(accs), "val_acc_std": st.stdev(accs),
        "delivered_exp_id": e_best, "delivered_seed": s_best,
        "delivered_val_accuracy": r_best["val_metrics"]["accuracy"],
        "delivered_ckpt": str(CKPT / model / f"{e_best}.pt"),
        "train_seconds_mean": st.mean(r["total_train_seconds"] for _, _, r in rs),
    }


def choose_default(models):
    top = max(models, key=lambda m: models[m]["val_acc_mean"])
    cands = [m for m in models
             if m == top or (models[top]["val_acc_mean"] - models[m]["val_acc_mean"] <= TOL and models[m]["params"] < models[top]["params"])]
    return min(cands, key=lambda m: (models[m]["params"], m)), top, cands


def select(reselect):
    path = EXP / "summary" / "selection.json"
    if path.exists() and not reselect:
        return json.loads(path.read_text())
    log = [json.loads(line) for line in (EXP / "test_log.jsonl").read_text().splitlines() if line.strip()]
    models = {m: summarize(m) for m in MODELS}
    default, top, cands = choose_default(models)
    out = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "uses_only": "validation data",
        "delivered_weight_rule": "the seed with the highest validation accuracy among the 3 seeds of the best configuration; ties go to the smaller seed number",
        "default_model_rule": "highest mean validation accuracy over the 3 seeds; models within 0.1 percentage points of it with fewer parameters are also candidates; the candidate with the fewest parameters is the default",
        "highest_mean_model": top, "default_candidates": cands, "default_model": default,
        "n_val": N_VAL, "test_log_entries_at_generation": len(log), "models": models,
    }
    path.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", path)
    return out


# ------------------------------------------------------------------ Step 9: tables, figures, comparison.md


def _trained(model):
    """A model joins the cross-model summary once every experiment in its config has a result file."""
    runs, _ = load_matrix(model)
    return all((EXP / model / f"{exp_id}.json").exists() for exp_id in runs)


MODELS = [m for m in report_models() if _trained(m)]
INFO = {m: report_info(m) for m in MODELS}
MODEL_NAMES = {m: get_spec(m).display_name for m in MODELS}
CFG_IDS = {m: INFO[m]["config_ids"] for m in MODELS}
COLORS = {m: INFO[m]["color"] for m in MODELS}
N_TEST = 12630


def jload(p):
    return json.loads(Path(p).read_text())


def exp_ids(model, cfg):
    if not INFO[model]["multi_seed"]:
        return [cfg] + INFO[model]["repeat_ids"].get(cfg, [])
    return [f"{cfg}_s{s}" for s in SEEDS]


def config_rows():
    """One dict per configuration (25 in total) with seed lists for the validation metrics and the test metrics if present."""
    rows = []
    for model, cfgs in CFG_IDS.items():
        for cfg in cfgs:
            runs = [jload(EXP / model / f"{e}.json") for e in exp_ids(model, cfg)]
            tests = []
            for e in exp_ids(model, cfg):
                tp = EXP / model / f"test_{e}.json"
                tests.append(jload(tp) if tp.exists() else None)
            c = runs[0]["config"]
            rows.append({
                "model": model, "cfg": cfg, "optimizer": c["optimizer"], "lr": c["lr"], "wd": c["weight_decay"],
                "activation": c.get("activation", "relu"),
                "structure": INFO[model]["structure"].format(**{**{"width_mult": 1, "blocks": 3}, **c}),
                "params": runs[0]["params"], "n_seeds": len(runs), "exp_ids": exp_ids(model, cfg),
                "best_epoch": st.median(r["best_epoch"] for r in runs),
                "val_acc": [r["val_metrics"]["accuracy"] for r in runs],
                "val_p": [r["val_metrics"]["precision_macro"] for r in runs], "val_r": [r["val_metrics"]["recall_macro"] for r in runs],
                "sec": [r["total_train_seconds"] for r in runs],
                "epoch_sec": [st.median(e["seconds"] for e in r["history"][1:]) for r in runs],
                "tests": tests, "has_test": all(t is not None for t in tests),
            })
    assert len(rows) == sum(len(v) for v in CFG_IDS.values())
    return rows


def mean_sd(v, fmt="{:.4f}"):
    return fmt.format(st.mean(v)) if len(v) == 1 else (fmt + " ± " + fmt).format(st.mean(v), st.stdev(v))


def table1(rows):
    out = ["| 模型 | 配置 | 优化器 | 学习率 | 权重衰减 | 激活函数 | 结构变化 | 参数量 | 种子数 | 最佳 epoch（中位数） | 验证 accuracy | 验证宏平均 precision | 验证宏平均 recall | 训练耗时（秒/次） |",
           "|" + "---|" * 14]
    for r in rows:
        out.append(f"| {MODEL_NAMES[r['model']]} | {r['cfg']} | {r['optimizer']} | {r['lr']:g} | {r['wd']:g} | {r['activation']} | {r['structure']} | {r['params']:,} | "
                   f"{r['n_seeds']} | {r['best_epoch']:g} | {mean_sd(r['val_acc'])} | {mean_sd(r['val_p'])[:6]} | {mean_sd(r['val_r'])[:6]} | {st.mean(r['sec']):.0f} |")
    return "\n".join(out)


def best_cfg_rows(rows, sel):
    return {m: next(r for r in rows if r["model"] == m and r["cfg"] == sel["models"][m]["best_config"]) for m in sel["models"]}


def hp_text(r):
    label = r["optimizer"].upper() if r["optimizer"] == "sgd" else r["optimizer"]
    return INFO[r["model"]]["hp_text"].format(**r, optimizer_label=label)


def test_metric(r, key):
    return [t["metrics"][key] for t in r["tests"]]


def table2(best, onnx):
    out = ["| 模型 | 最佳配置 | 参数量 | 测试 accuracy | 宏平均 precision | 宏平均 recall | 加权 precision | 加权 recall | 验证 accuracy | 单个 epoch 耗时（秒） | ONNX 大小（MB） | CPU 单张推理中位耗时（毫秒） |",
           "|" + "---|" * 12]
    for m, r in best.items():
        o = onnx["models"][m]
        out.append(f"| {MODEL_NAMES[m]} | {r['cfg']}：{hp_text(r)} | {r['params']:,} | {mean_sd(test_metric(r, 'accuracy'))} | {mean_sd(test_metric(r, 'precision_macro'))} | "
                   f"{mean_sd(test_metric(r, 'recall_macro'))} | {mean_sd(test_metric(r, 'precision_weighted'))} | {mean_sd(test_metric(r, 'recall_weighted'))} | "
                   f"{mean_sd(r['val_acc'])} | {st.mean(r['epoch_sec']):.1f} | {o['onnx_bytes'] / 1e6:.1f} | {o['cpu_single_image_median_ms']:.2f} |")
    return "\n".join(out)


def fig_optim(rows):
    opts = ["adam", "adamw", "sgd"]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    width = 0.26
    notes = []
    for k, m in enumerate(MODELS):
        for j, o in enumerate(opts):
            # resnet18: R00 (original stem) is a structure variant, not an optimizer config
            cands = [r for r in rows if r["model"] == m and r["optimizer"] == o and r["cfg"] not in INFO[m].get("exclude_from_optimizer_plots", [])]
            if "optimizer_figure" in INFO[m]:  # one learning rate per optimizer, seed 0 only
                r = next(r for r in cands if r["cfg"] == INFO[m]["optimizer_figure"][o])
                v = np.array([r["val_acc"][0]]) * 100
            else:
                r = max(cands, key=lambda c: st.mean(c["val_acc"]))
                v = np.array(r["val_acc"]) * 100
            x = j + (k - 1) * width
            ax.bar(x, v.mean(), width * 0.92, color=COLORS[m], label=MODEL_NAMES[m] if j == 0 else None,
                   yerr=v.std(ddof=1) if len(v) > 1 else None, capsize=3, error_kw={"lw": 1})
            if len(v) > 1:
                ax.scatter([x] * len(v), v, color="k", s=8, zorder=3)
            ax.text(x, v.max() + 0.06, f"{r['cfg']}\nlr {r['lr']:g}", ha="center", fontsize=6.5)
            notes.append((m, o, r["cfg"]))
    ax.set_xticks(range(3)); ax.set_xticklabels(["Adam", "AdamW", "SGD (momentum 0.9)"])
    ax.set_ylim(98.8, 100.2); ax.set_ylabel("Validation accuracy (%)"); ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Optimizer comparison, validation accuracy", fontsize=10)
    fig.text(0.5, 0.005, "ResNet18 / VGG11-BN: best learning rate per optimizer by 3-seed validation mean, bar = mean, bar end = sample std, dots = seeds. "
             "SimpleCNN: one learning rate per optimizer, seed 0 only.\nResNet18 uses the cifar stem (R01-R06). Weight decay changes with the optimizer.", ha="center", fontsize=6.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "compare_optim.png", dpi=150); plt.close(fig)


def fig_cost(best, onnx):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (xkey, xlabel) in zip(axes, (("params", "Parameters (log scale)"), ("epoch", "Time per epoch, seconds (log scale)"))):
        for m, r in best.items():
            a = np.array(test_metric(r, "accuracy")) * 100
            x = r["params"] if xkey == "params" else st.mean(r["epoch_sec"])
            ax.errorbar(x, a.mean(), yerr=a.std(ddof=1), fmt="o", color=COLORS[m], capsize=3, ms=7)
            ax.annotate(f"{MODEL_NAMES[m]} {r['cfg']}", (x, a.mean()), textcoords="offset points", xytext=(6, 6), fontsize=8)
        ax.set_xscale("log"); ax.set_xlabel(xlabel); ax.set_ylabel("Test accuracy (%)"); ax.grid(alpha=0.3)
    lo = min(st.mean(test_metric(r, "accuracy")) - st.stdev(test_metric(r, "accuracy")) for r in best.values()) * 100
    hi = max(st.mean(test_metric(r, "accuracy")) + st.stdev(test_metric(r, "accuracy")) for r in best.values()) * 100
    for ax in axes:
        ax.set_ylim(lo - 0.15, hi + 0.15)
    fig.suptitle("Best configuration of each model: test accuracy (mean and sample std over 3 seeds) against cost", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "compare_cost.png", dpi=150); plt.close(fig)


def per_class_recall(best):
    return {m: np.mean([t["per_class"]["recall"] for t in r["tests"]], axis=0) for m, r in best.items()}


def fig_perclass(best):
    rec = per_class_recall(best)
    mat = np.array([rec[m] for m in best]) * 100
    fig, ax = plt.subplots(figsize=(13, 3.4))
    im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=70, vmax=100)
    ax.set_yticks(range(3)); ax.set_yticklabels([f"{MODEL_NAMES[m]} {r['cfg']}" for m, r in best.items()])
    ax.set_xticks(range(43)); ax.set_xticklabels([str(c) for c in range(43)], fontsize=7); ax.set_xlabel("Class id")
    fig.colorbar(im, ax=ax, label="Test recall, mean of 3 seeds (%)", pad=0.01)
    for i in range(3):
        for j in range(43):
            if mat[i, j] < 95:
                ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", color="w", fontsize=6)
    ax.set_title("Per-class test recall of the best configurations (numbers shown where recall is below 95%)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "compare_perclass.png", dpi=150); plt.close(fig)


def demo_section():
    """Separate section for the external photos; numbers are read from docs/demo_results.md (written by traffic.serving.demo_compare)."""
    path = ROOT / "docs" / "demo_results.md"
    if not path.exists():
        return ""
    txt = path.read_text()
    stat = next((l for l in txt.split("\n") if l.startswith("**统计")), "")
    n = sum(1 for l in txt.split("\n") if l.startswith("| ") and l[2:4].isdigit())
    wrong = [l[2:] for l in txt.split("\n") if l.startswith("- ") and "预测成" in l]
    if wrong:
        imgs = sorted({l.split("把 ")[1].split("（")[0] for l in wrong})
        verdict = (f"其中有 {len(wrong)} 处预测与标签不一致，涉及 {len(imgs)} 张照片（{'、'.join(imgs)}，逐条见 `docs/demo_results.md`）。"
                   "这是外部照片上模型之间第一次出现分歧，但样本只有几张，不足以比较三个模型，也不能当作失败规律。")
    else:
        verdict = "没有出现预测错误的样本，所以无法借此比较三个模型，也看不出它们的失败方式。"
    return (f"## 7. 外部照片（单独成节，定性参考）\n\n"
            f"`demo/` 里有 {n} 张我们自己放进去的照片，标签由人工目视判断得到，没有独立核对（`demo/labels.csv`；原文件名对照在 `demo/original_names.csv`）。"
            f"它们不在 GTSRB 里，只做了「整张图缩放到 32×32」。这一节的结果**不是准确率**，不能与表 2 的测试集成绩混在一起，样本很少，只作定性参考。\n\n"
            f"{stat}\n\n"
            f"逐张结果见 `docs/demo_results.md`，并排预测图见下（前 20 张是随机种子 42 抽出的测试图，后面是外部照片，绿色表示与标签一致，红色表示不一致）：\n\n"
            f"![并排预测](figures/demo_compare.png)\n\n"
            f"需要说明的事实：这批照片都是清晰的德国样式标志，多数是限速、禁止驶入、让行等常见类。{verdict}\n\n")


def predict_example():
    img = "dataset/GTSRB/Train/12/00012_00002_00027.png"
    out = subprocess.run([sys.executable, "-m", "traffic.serving.predict", img, "--model", "all", "--topk", "2"],
                         capture_output=True, text=True, cwd=ROOT)
    return f"python -m traffic.serving.predict {img} --model all --topk 2\n" + out.stdout.strip()


def write_doc(rows, best, sel, onnx):
    names = list(best)
    mt = {m: test_metric(best[m], "accuracy") for m in names}
    vt_order = sorted(names, key=lambda m: -sel["models"][m]["val_acc_mean"])
    tt_order = sorted(names, key=lambda m: -st.mean(mt[m]))
    fmt_order = lambda o: " > ".join(MODEL_NAMES[m] for m in o)  # noqa: E731
    gap = (max(st.mean(v) for v in mt.values()) - min(st.mean(v) for v in mt.values())) * 100
    max_sd = max(st.stdev(v) for v in mt.values()) * 100
    rec = per_class_recall(best)
    low3 = {m: set(int(c) for c in np.argsort(rec[m])[:3]) for m in names}
    inter = set.intersection(*low3.values())
    low_txt = "；".join(f"{MODEL_NAMES[m]}：" + "、".join(f"{c} {CLASSES[c][1]}（{100 * rec[m][c]:.1f}%）" for c in sorted(low3[m], key=lambda c: rec[m][c])) for m in names)
    deliv = []
    for m in names:
        d = sel["models"][m]["delivered_exp_id"]
        tacc = jload(EXP / m / f"test_{d}.json")["metrics"]["accuracy"]
        deliv.append(f"{MODEL_NAMES[m]} 的 {d}：验证 {sel['models'][m]['delivered_val_accuracy']:.4f}，测试 {tacc:.4f}（该模型 3 个种子测试均值 {st.mean(mt[m]):.4f}）")
    pm = {m: best[m]["params"] for m in names}
    sec_run = {m: st.mean(best[m]["sec"]) for m in names}
    ep = {m: st.mean(best[m]["epoch_sec"]) for m in names}
    ms_ = {m: onnx["models"][m]["cpu_single_image_median_ms"] for m in names}
    mb = {m: onnx["models"][m]["onnx_bytes"] / 1e6 for m in names}
    same_rank = vt_order == tt_order
    parts = []
    for m in [m for m in MODELS if INFO[m]["multi_seed"]]:
        best_o = {}
        for r in rows:
            if r["model"] == m and r["cfg"] not in INFO[m].get("exclude_from_optimizer_plots", []):
                a = [x * N_VAL for x in r["val_acc"]]
                cur = best_o.get(r["optimizer"])
                if cur is None or st.mean(a) > cur[0]:
                    best_o[r["optimizer"]] = (st.mean(a), st.stdev(a), r["cfg"])
        means = [v[0] for v in best_o.values()]
        parts.append(f"{MODEL_NAMES[m]} 三种优化器的验证均值相差 {max(means) - min(means):.1f} 张（共 {N_VAL} 张），最大种子间标准差 {max(v[1] for v in best_o.values()):.1f} 张")
    sc0 = {o: round(next(r for r in rows if r["cfg"] == c)["val_acc"][0] * N_VAL) for o, c in (("adam", "S00"), ("adamw", "S04"), ("sgd", "S03"))}
    parts.append("SimpleCNN 只有种子 0，Adam、AdamW、SGD 分别答对 " + "、".join(str(sc0[o]) for o in ("adam", "adamw", "sgd")) + " 张")
    opt_text = "；".join(parts) + "。"
    if gap < 2 * max_sd:
        acc_line = (f"三个模型最佳配置的测试 accuracy 均值相差最多 {gap:.2f} 个百分点，各自的种子间标准差最大 {max_sd:.2f} 个百分点，差距与标准差同量级，不能据此说哪个模型更好（表 2）。")
    else:
        acc_line = f"三个模型最佳配置的测试 accuracy 均值相差最多 {gap:.2f} 个百分点，超过种子间标准差（最大 {max_sd:.2f} 个百分点）的 2 倍（表 2）。"
    demo = demo_section()
    doc = f"""# 三个模型的对比

三个模型都在同一份冻结的协议下训练：相同的划分、预处理、增强、损失、批大小、学习率调度和 epoch 数（见 `experiments/protocol.yaml`）。训练、验证、测试的样本数见 `docs/dataset.md`。本文的数字由 `python -m traffic.reporting.compare` 从结果 JSON 生成，没有手填。

## 1. 选哪个模型

**规则（只看验证集，`experiments/summary/selection.json`）：**
- 每个模型的最佳配置：SimpleCNN 取 S00（并列时按参数量再按实验编号，见 `docs/model/simplecnn/README.md`），ResNet18 和 VGG11-BN 取各自 `selection.json` 中按 3 个种子验证均值选出的配置。
- 交付权重：最佳配置 3 个种子中验证 accuracy 最高的那一个，并列取种子编号小的。
- 默认模型：3 个种子验证 accuracy 均值最高者；与它相差不超过 0.1 个百分点且参数量更少的模型也进入候选，候选中取参数量最少的。

**结果：**

| 模型 | 最佳配置 | 验证 accuracy（3 个种子均值 ± 标准差） | 交付的权重 |
|---|---|---|---|
""" + "\n".join(f"| {MODEL_NAMES[m]} | {best[m]['cfg']} | {sel['models'][m]['val_acc_mean']:.4f} ± {sel['models'][m]['val_acc_std']:.4f} | {sel['models'][m]['delivered_exp_id']} |" for m in vt_order) + f"""

默认模型：**{MODEL_NAMES[sel['default_model']]}**。验证均值最高的是 {MODEL_NAMES[sel['highest_mean_model']]}，其余两个模型都与它相差超过 0.1 个百分点，所以没有参数量更少的候选。

**验证排名与测试排名{"一致" if same_rank else "不一致"}：** 验证 {fmt_order(vt_order)}；测试 {fmt_order(tt_order)}。{"" if same_rank else "测试集只用于报告，没有参与选择。"}

**交付权重的单个数字不代表模型水平。** 交付权重按"验证最高"选出，会略偏乐观：{"；".join(deliv)}。对外报告的准确率以 3 个种子的均值为准（表 2）。

## 2. 表 1：全部配置（25 行，验证集）

每个配置一行。ResNet18 和 VGG11-BN 每行是 3 个种子的均值 ± 样本标准差（n−1）。SimpleCNN 只有 S00 有 3 个种子（S00、F1、F2），其余 11 行只有种子 0（种子数列为 1，不写标准差）。S11 与 S00 配置相同，种子 0 的结果与 S00 逐位一致。S03 同时改了优化器和学习率；AdamW 和 SGD 的配置同时改了权重衰减。ResNet18 的 R00 使用原始首层，其余使用改造首层。验证宏平均 precision 和 recall 取均值。

{table1(rows)}

## 3. 表 2：三个最佳配置（测试集）

测试集是官方的 {N_TEST} 张测试集，每个（实验，种子）只评估一次，只用于报告。除验证 accuracy 外的各指标都是 3 个种子的均值 ± 样本标准差（n−1）。单个 epoch 耗时是第 2 个 epoch 起的中位数，对 3 个种子取均值。ONNX 大小和 CPU 推理耗时来自 `experiments/summary/onnx_check.json`；耗时受机器状态影响，只作参考（batch 1，预热 20 次，计时 200 次，onnxruntime CPU）。

{table2(best, onnx)}

## 4. 图

![优化器比较](figures/compare_optim.png)

![精度与代价](figures/compare_cost.png)

![每类 recall 热力图](figures/compare_perclass.png)

## 5. 取舍分析

只描述数据里看得到的差异，括号里是对应的表或图。

- **精度：** {acc_line}
- **参数量：** {"、".join(f"{MODEL_NAMES[m]} {pm[m]:,}" for m in names)}（表 2，`compare_cost` 左图）。SimpleCNN 约为 ResNet18 的 {pm['simplecnn'] / pm['resnet18'] * 100:.1f}%。
- **训练耗时：** 最佳配置单个 epoch 约 {"、".join(f"{MODEL_NAMES[m]} {ep[m]:.1f} 秒" for m in names)}；单次训练约 {"、".join(f"{MODEL_NAMES[m]} {sec_run[m]:.0f} 秒" for m in names)}（表 2、表 1，`compare_cost` 右图）。
- **ONNX 体积和推理耗时：** {"、".join(f"{MODEL_NAMES[m]} {mb[m]:.1f} MB、{ms_[m]:.2f} 毫秒/张" for m in names)}（表 2）。
- **每类 recall：** 每个模型测试 recall 最低的三个类别：{low_txt}（`compare_perclass`）。{"三个模型的最低三类有共同的类别：" + "、".join(f"{c} {CLASSES[c][1]}" for c in sorted(inter)) + "。" if inter else "没有类别同时进入三个模型的最低三类。"}这些类别的测试样本只有 60 到 150 张，一个种子的整类误判就能让均值明显下降，这里只按数字描述，没有逐张核对原因。
- **优化器：** `compare_optim` 显示各模型在三种优化器下（每种取验证均值最高的学习率）的验证 accuracy。{opt_text}具体到每个模型见各自的 README。

## 6. 文献对照

- GTSRB 官方最终评测中，人类平均 98.84%、最佳个人 99.22%、IDSIA 的 25 个网络组成的委员会 99.46%（Stallkamp 等，《Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition》，Neural Networks，2012）。这三个数字取自本项目的 spec，没有在写作时重新核对原文。
- 本项目是单个模型从头训练，不是委员会，输入是缩放到 32×32 的 ROI 裁剪图。三个模型最佳配置的测试 accuracy 均值分别是 {"、".join(f"{MODEL_NAMES[m]} {100 * st.mean(mt[m]):.2f}%" for m in names)}。本项目的测试集是官方的 {N_TEST} 张测试集，但我们没有逐项核对官方评测的其余设置，所以只并排列出数字，不做排名。

{demo}## 8. 预测脚本

```bash
python -m traffic.serving.predict 图片路径... [--model simplecnn|resnet18|vgg11bn|all] [--backend torch|onnx] [--roi X1 Y1 X2 Y2] [--topk 3]
```

- 不写 `--model` 时用 `models/manifest.json` 里的默认模型（{MODEL_NAMES[sel['default_model']]}）。
- 路径位于 `dataset/GTSRB/` 且在 `Train.csv` 或 `Test.csv` 里的图片，自动取标注的 ROI，与训练一致。其他图片没有 ROI，用整张图；外部照片应先大致裁出标志，或用 `--roi` 指定（右下角坐标含端点）。
- `--backend onnx` 只需要 numpy、pillow 和 onnxruntime，不导入 torch。已在只装这三个包的新环境里验证。
- 模型对任何输入都会在 43 类里给出一个答案，包括根本不是交通标志的图片，置信度不能当作"这是交通标志"的证据。

示例（验证集里的一张图）：

```
{predict_example()}
```

## 9. 局限

- 不保持宽高比的缩放，且约一半的训练图是放大得到的。
- SimpleCNN 的调参配置（除 S00 外）只有一个种子，ResNet18 和 VGG11-BN 每个配置 3 个种子，三个模型的调参严谨度不同。
- 外部照片只有几张，标签是人工目视判断的，只能作定性参考。
"""
    (ROOT / "docs" / "comparison.md").write_text(doc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reselect", action="store_true", help="rewrite experiments/summary/selection.json")
    args = ap.parse_args()
    sel = select(args.reselect)
    print("default model:", sel["default_model"], "| highest mean:", sel["highest_mean_model"], "| candidates:", sel["default_candidates"])
    rows = config_rows()
    best = best_cfg_rows(rows, sel)
    onnx = jload(EXP / "summary" / "onnx_check.json")
    assert onnx["all_passed"]
    FIG.mkdir(parents=True, exist_ok=True)
    fig_optim(rows); fig_cost(best, onnx); fig_perclass(best)
    write_doc(rows, best, sel, onnx)
    print("wrote docs/comparison.md, docs/figures/compare_{optim,cost,perclass}.png")


if __name__ == "__main__":
    main()
