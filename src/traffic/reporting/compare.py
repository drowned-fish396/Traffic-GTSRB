"""Present a cross-model selection and recorded results, without selecting or evaluating."""

from traffic.config import ROOT
from traffic.reporting.figures import compare_cost
from traffic.reporting.results import collect, rows, table


def render(selection):
    all_rows = []
    best = []
    for model, info in selection["models"].items():
        summary, _ = rows(model, collect(model))
        all_rows.extend(summary)
        best.append(next(r for r in summary if r["config"] == info["best_config"]))
    compare_cost(selection["models"])
    lines = [
        "# 模型对比",
        "",
        f"默认模型：**{selection['default_model']}**。只按验证集选优，验证均值距最高值不超过 0.1 个百分点时优先参数更少的模型。",
        "",
        "## 全部配置（验证集）",
        "",
        "按实际种子统计均值和样本标准差；历史补跑计入展示，不参与首次选优。",
        "",
        table(all_rows, "val"),
        "",
        "## 最佳配置（已有测试结果）",
        "",
        table(best, "test"),
        "",
        "![验证准确率与参数量](figures/validation_cost.png)",
        "",
    ]
    if (ROOT / "docs" / "comparison_analysis.md").exists():
        lines.append("[原始三模型实验的取舍、文献与演示分析](comparison_analysis.md)")
    (ROOT / "docs" / "comparison.md").write_text("\n".join(lines) + "\n")
