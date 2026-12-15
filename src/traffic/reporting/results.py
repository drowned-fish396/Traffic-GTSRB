"""Read recorded metrics, never run inference. Group by config ID, not filename conventions."""

import json
import statistics as st
from collections import defaultdict

import pandas as pd

from traffic.experiments.config import load_matrix
from traffic.experiments.protocol import frozen_protocol
from traffic.models import get_spec

METRICS = (
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "precision_weighted",
    "recall_weighted",
    "f1_weighted",
)


def collect(model, validation_only=False):
    runs, _ = load_matrix(model)
    proto = frozen_protocol()
    groups = defaultdict(list)
    for run in runs.values():
        record = run.recorded(proto)
        if record is None:
            raise ValueError(f"missing run: {run.exp_id}")
        test_path = run.path.with_name(f"test_{run.exp_id}.json")
        test = None
        if not validation_only and test_path.exists():
            test = json.loads(test_path.read_text())
            if any(record[k] != test[k] for k in ("model", "exp_id", "seed", "config")):
                raise ValueError(f"test result mismatch: {test_path}")
        groups[run.config_id].append((record, test))
    return groups


def rows(model, groups):
    summary = []
    details = []
    for cid, items in groups.items():
        first = items[0][0]
        base = {"model": model, "config": cid, **first["config"], "params": first["params"]}
        row = {
            **base,
            "seeds": ",".join(str(r["seed"]) for r, _ in items),
            "train_seconds": sum(r["total_train_seconds"] for r, _ in items),
            "diverged": any(r["diverged"] for r, _ in items),
        }
        for r, t in items:
            details.append(
                {
                    **base,
                    "exp_id": r["exp_id"],
                    "seed": r["seed"],
                    "best_epoch": r["best_epoch"],
                    "train_seconds": r["total_train_seconds"],
                    "diverged": r["diverged"],
                    **{f"val_{k}": v for k, v in r.get("val_metrics", {}).items()},
                    **({f"test_{k}": v for k, v in t["metrics"].items()} if t else {}),
                }
            )
        for split, metrics in [
            ("val", [r["val_metrics"] for r, _ in items if not r["diverged"]]),
            ("test", [t["metrics"] for _, t in items if t]),
        ]:
            row[f"{split}_count"] = len(metrics)
            if not metrics or row["diverged"]:
                continue
            for key in METRICS:
                vals = [m[key] for m in metrics]
                row[f"{split}_{key}"] = st.mean(vals)
                if len(vals) > 1:
                    row[f"{split}_{key}_std"] = st.stdev(vals)
        summary.append(row)
    return summary, details


def metric(row, key):
    if key not in row:
        return "—"
    value = f"{row[key]:.4f}"
    if key + "_std" in row:
        value += f" ± {row[key + '_std']:.4f}"
    return value


def table(summary, split):
    lines = [
        "| 模型 | 配置 | 优化器 | 学习率 | 超参数 | 种子数 | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |",
        "|" + "---|" * 10,
    ]
    for row in summary:
        count = row[split + "_count"]
        if split == "test" and not count:
            continue
        params = [
            "weight_decay",
            "momentum",
            "epochs",
            "batch_size",
            *(p.name for p in get_spec(row["model"]).params),
        ]
        hp = ", ".join(f"{k}={row[k]}" for k in params if row[k] is not None)
        scores = [metric(row, split + "_" + key) for key in METRICS[:4]]
        name = row["config"] + ("（发散）" if row["diverged"] else "")
        lines.append(
            "| "
            + " | ".join([row["model"], name, row["optimizer"], str(row["lr"]), hp, str(count), *scores])
            + " |"
        )
    return "\n".join(lines) if len(lines) > 2 else "暂无评估记录。"


def write_results(out, summary, details, validation_only):
    pd.DataFrame(summary).to_csv(out / "results.csv", index=False)
    pd.DataFrame(details).to_csv(out / "results_runs.csv", index=False)
    text = "# 验证集结果\n\n多种子显示均值 ± 样本标准差。发散配置不参与选优。\n\n" + table(summary, "val")
    if not validation_only:
        text += "\n\n## 测试集结果（仅展示已有记录）\n\n" + table(summary, "test")
    (out / "results.md").write_text(text + "\n")
