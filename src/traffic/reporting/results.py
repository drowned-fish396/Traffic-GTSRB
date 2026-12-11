"""Build docs/model/<model>/results.csv and results.md from the experiment JSON files.

    python -m traffic.reporting.results --model simplecnn
Every number is read from experiments/<model>/*.json; nothing is typed by hand.
"""
import argparse
import json
import statistics as st
from pathlib import Path

import pandas as pd

from traffic.config import ROOT
from traffic.training.experiments import report_info, report_models
N_VAL = 7829
N_TEST = 12630
_INFO = {m: report_info(m) for m in report_models()}
ORDER = {m: i["config_ids"] + [r for c in i["config_ids"] for r in i["repeat_ids"].get(c, [])]
         for m, i in _INFO.items() if not i["multi_seed"]}
MULTI = {m: i["config_ids"] for m, i in _INFO.items() if i["multi_seed"]}  # one config = every seed, ids <config>_s<seed>
SEEDS = next((tuple(i["seeds"]) for i in _INFO.values() if i["multi_seed"]), ())
TEST_KEYS = [("accuracy", "accuracy"), ("precision_macro", "宏平均 precision"), ("recall_macro", "宏平均 recall"),
             ("f1_macro", "宏平均 F1"), ("precision_weighted", "加权 precision"), ("recall_weighted", "加权 recall")]


def load(model):
    rows = []
    for exp_id in ORDER[model]:
        p = ROOT / "experiments" / model / f"{exp_id}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        c, m = r["config"], r["val_metrics"]
        rows.append({
            "实验ID": exp_id, "种子": r["seed"], "优化器": c["optimizer"], "学习率": c["lr"],
            "权重衰减": c["weight_decay"], "激活函数": c["activation"], "宽度倍数": c["width_mult"],
            "卷积块数": c["blocks"], "参数量": r["params"], "最佳epoch": r["best_epoch"],
            "验证accuracy": m["accuracy"], "验证答对数": round(m["accuracy"] * N_VAL),
            "验证宏平均precision": m["precision_macro"], "验证宏平均recall": m["recall_macro"],
            "验证宏平均F1": m["f1_macro"], "训练耗时(s)": r["total_train_seconds"],
        })
    return pd.DataFrame(rows)


def md_table(df):
    fmt = {"学习率": "{:g}", "权重衰减": "{:g}", "宽度倍数": "{:g}", "参数量": "{:,}", "验证accuracy": "{:.4f}",
           "验证宏平均precision": "{:.4f}", "验证宏平均recall": "{:.4f}", "验证宏平均F1": "{:.4f}", "训练耗时(s)": "{:.0f}"}
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt[c].format(row[c]) if c in fmt else str(row[c]) for c in df.columns) + " |")
    return "\n".join(lines)


def test_section(model):
    ids = [e for e in ("S00", "F1", "F2") if (ROOT / "experiments" / model / f"test_{e}.json").exists()]
    if not ids:
        return ""
    T = {e: json.loads((ROOT / "experiments" / model / f"test_{e}.json").read_text()) for e in ids}
    out = ["| 实验ID | 种子 | " + " | ".join(n for _, n in TEST_KEYS) + " | 答对数 |", "|" + "---|" * (len(TEST_KEYS) + 3)]
    for e, t in T.items():
        m = t["metrics"]
        out.append(f"| {e} | {t['seed']} | " + " | ".join(f"{m[k]:.4f}" for k, _ in TEST_KEYS) + f" | {round(m['accuracy'] * N_TEST)} |")
    out.append("| **均值 ± 标准差** | | " + " | ".join(
        f"{st.mean(t['metrics'][k] for t in T.values()):.4f} ± {st.stdev(t['metrics'][k] for t in T.values()):.4f}"
        for k, _ in TEST_KEYS) + " | |")
    return "\n".join(out)


def ms(vals, fmt="{:.4f}"):
    return (fmt + " ± " + fmt).format(st.mean(vals), st.stdev(vals))


def load_multi(model):
    """One dict per run (config x seed); validation metrics from <config>_s<seed>.json, test metrics if evaluated."""
    runs = []
    for cfg in MULTI[model]:
        for seed in SEEDS:
            exp_id = f"{cfg}_s{seed}"
            r = json.loads((ROOT / "experiments" / model / f"{exp_id}.json").read_text())
            tp = ROOT / "experiments" / model / f"test_{exp_id}.json"
            runs.append({"cfg": cfg, "seed": seed, "exp_id": exp_id, "r": r,
                         "t": json.loads(tp.read_text()) if tp.exists() else None})
    return runs


def multi_reports(model, out_dir):
    runs = load_multi(model)
    sel = json.loads((ROOT / "experiments" / model / "selection.json").read_text())
    best = sel["selected_config"]
    val_rank = {r["config"]: i for i, r in enumerate(sel["ranking"], 1)}
    has_stem = "stem" in runs[0]["r"]["config"]  # only models with a configurable first layer
    # per run table
    rr = []
    for x in runs:
        c, m = x["r"]["config"], x["r"]["val_metrics"]
        row = {"实验ID": x["exp_id"], "配置": x["cfg"], "种子": x["seed"], **({"首层": c["stem"]} if has_stem else {}), "优化器": c["optimizer"],
               "学习率": c["lr"], "权重衰减": c["weight_decay"], "参数量": x["r"]["params"], "最佳epoch": x["r"]["best_epoch"],
               "验证accuracy": m["accuracy"], "验证答对数": round(m["accuracy"] * N_VAL),
               "验证宏平均precision": m["precision_macro"], "验证宏平均recall": m["recall_macro"],
               "验证宏平均F1": m["f1_macro"], "训练耗时(s)": x["r"]["total_train_seconds"]}
        if x["t"]:
            tm = x["t"]["metrics"]
            row.update({"测试accuracy": tm["accuracy"], "测试答对数": round(tm["accuracy"] * N_TEST),
                        "测试宏平均precision": tm["precision_macro"], "测试宏平均recall": tm["recall_macro"],
                        "测试宏平均F1": tm["f1_macro"]})
        rr.append(row)
    pd.DataFrame(rr).to_csv(out_dir / "results_runs.csv", index=False, float_format="%.6g")
    # per config table (mean, std over seeds)
    cfg_rows, md_rows = [], []
    for cfg in MULTI[model]:
        xs = [x for x in runs if x["cfg"] == cfg]
        c = xs[0]["r"]["config"]
        v = lambda k: [x["r"]["val_metrics"][k] for x in xs]  # noqa: E731
        t = lambda k: [x["t"]["metrics"][k] for x in xs]  # noqa: E731
        has_t = all(x["t"] for x in xs)
        base = {"配置": cfg, **({"首层": c["stem"]} if has_stem else {}), "优化器": c["optimizer"], "学习率": c["lr"], "权重衰减": c["weight_decay"],
                "参数量": xs[0]["r"]["params"], "种子数": len(xs), "验证排名": val_rank[cfg],
                "验证accuracy均值": st.mean(v("accuracy")), "验证accuracy标准差": st.stdev(v("accuracy")),
                "验证宏平均precision均值": st.mean(v("precision_macro")), "验证宏平均recall均值": st.mean(v("recall_macro")),
                "最佳epoch(各种子)": "/".join(str(x["r"]["best_epoch"]) for x in xs),
                "训练耗时均值(s)": st.mean(x["r"]["total_train_seconds"] for x in xs)}
        if has_t:
            base.update({"测试accuracy均值": st.mean(t("accuracy")), "测试accuracy标准差": st.stdev(t("accuracy")),
                         "测试宏平均precision均值": st.mean(t("precision_macro")), "测试宏平均recall均值": st.mean(t("recall_macro")),
                         "测试排名": None})
        cfg_rows.append(base)
    if all("测试accuracy均值" in r for r in cfg_rows):
        order = sorted(cfg_rows, key=lambda r: -r["测试accuracy均值"])
        for i, r in enumerate(order, 1):
            r["测试排名"] = i
    df = pd.DataFrame(cfg_rows)
    df.to_csv(out_dir / "results.csv", index=False, float_format="%.6g")
    mark = lambda c: f"{c} **(选中)**" if c == best else c  # noqa: E731
    md = [f"# {model} 实验结果", "",
          f"每个配置跑种子 0、1、2，下表为 3 个种子的均值 ± 样本标准差（n-1）。最佳配置 {best} 在任何测试集评估之前，按 3 个种子的验证 accuracy 均值选定（`experiments/{model}/selection.json`，生成于 {sel['generated_at']}）。每次训练的明细见 `results_runs.csv`。", "",
          f"## 验证集结果（{N_VAL} 张）", "",
          "| 配置 |" + (" 首层 |" if has_stem else "") + " 优化器 | 学习率 | 权重衰减 | 参数量 | 验证 accuracy | 每个种子答对数 | 宏平均 precision | 宏平均 recall | 宏平均 F1 | 最佳 epoch（种子 0/1/2） | 训练耗时（秒/次） | 验证排名 |",
          "|---|" + "---|" * (12 + has_stem)]
    for cfg in MULTI[model]:
        xs = [x for x in runs if x["cfg"] == cfg]; c = xs[0]["r"]["config"]
        v = lambda k: [x["r"]["val_metrics"][k] for x in xs]  # noqa: E731
        md.append(f"| {mark(cfg)} | {(c['stem'] + ' | ') if has_stem else ''}{c['optimizer']} | {c['lr']:g} | {c['weight_decay']:g} | {xs[0]['r']['params']:,} | {ms(v('accuracy'))} | "
                  f"{[round(a * N_VAL) for a in v('accuracy')]} | {ms(v('precision_macro'))} | {ms(v('recall_macro'))} | {ms(v('f1_macro'))} | "
                  f"{'/'.join(str(x['r']['best_epoch']) for x in xs)} | {st.mean(x['r']['total_train_seconds'] for x in xs):.0f} | {val_rank[cfg]} |")
    if all(x["t"] for x in runs):
        md += ["", f"## 测试集结果（{N_TEST} 张，每次训练评估一次，只用于报告，没有用于选择）", "",
               "| 配置 | 测试 accuracy | 每个种子答对数 | 宏平均 precision | 宏平均 recall | 宏平均 F1 | 加权 precision | 加权 recall | 验证排名 | 测试排名 |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        trank = {r["配置"]: r["测试排名"] for r in cfg_rows}
        for cfg in MULTI[model]:
            xs = [x for x in runs if x["cfg"] == cfg]
            t = lambda k: [x["t"]["metrics"][k] for x in xs]  # noqa: E731
            md.append(f"| {mark(cfg)} | {ms(t('accuracy'))} | {[round(a * N_TEST) for a in t('accuracy')]} | {ms(t('precision_macro'))} | "
                      f"{ms(t('recall_macro'))} | {ms(t('f1_macro'))} | {ms(t('precision_weighted'))} | {ms(t('recall_weighted'))} | {val_rank[cfg]} | {trank[cfg]} |")
        same = [r["config"] for r in sel["ranking"]] == [r["配置"] for r in sorted(cfg_rows, key=lambda r: r["测试排名"])]
        md += ["", "验证排名与测试排名" + ("一致。" if same else "不完全一致，见表中两列。")]
    (out_dir / "results.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out_dir / 'results.csv'} ({len(df)} rows), results_runs.csv ({len(rr)} rows), results.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(ORDER) + sorted(MULTI))
    args = ap.parse_args()
    out_dir = ROOT / "docs" / "model" / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.model in MULTI:
        return multi_reports(args.model, out_dir)
    df = load(args.model)
    df.to_csv(out_dir / "results.csv", index=False, float_format="%.6g")
    md = [f"# {args.model} 实验结果", "",
          f"## 验证集结果（{N_VAL} 张，每个实验 1 个种子；F1、F2 是最佳配置 S00 的种子 1、2）", "", md_table(df), ""]
    t = test_section(args.model)
    if t:
        md += [f"## 测试集结果（{N_TEST} 张，每个（实验，种子）只评估一次；标准差为样本标准差，n-1）", "", t, ""]
    (out_dir / "results.md").write_text("\n".join(md))
    print(f"wrote {out_dir / 'results.csv'} ({len(df)} rows) and results.md")


if __name__ == "__main__":
    main()
