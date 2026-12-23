"""Write generated files only. analysis.md belongs to the author."""

import argparse

from traffic.config import ROOT
from traffic.experiments.config import available_models
from traffic.experiments.protocol import frozen_protocol
from traffic.experiments.selection import selected_runs
from traffic.models import get_spec
from traffic.reporting.figures import plot
from traffic.reporting.results import collect, rows, write_results
from traffic.reporting.structure import describe


def report(model, validation_only=False):
    proto = frozen_protocol()
    selected = selected_runs(model, proto)[0]
    groups = collect(model, validation_only)
    summary, details = rows(model, groups)
    out = ROOT / "docs" / "model" / model
    if validation_only:
        out = out / "validation"
    out.mkdir(parents=True, exist_ok=True)
    write_results(out, summary, details, validation_only)
    figures = plot(model, summary, groups[selected.config_id])
    spec = get_spec(model)
    frameworks = sorted({record.get("framework", "pytorch") for items in groups.values() for record, _ in items})
    lines = [
        f"# {spec.display_name}",
        "",
        f"验证集选优：**{selected.config_id}**。共 {len(groups)} 个配置、{len(details)} 次训练，累计 {sum(r['train_seconds'] for r in summary):.1f} 秒。",
        f"训练记录使用的框架：{', '.join(frameworks)}。当前结构表通过 PaddlePaddle 版本源码生成。",
        "",
        "## 最佳配置的网络结构",
        "",
        describe(selected),
        "",
        "## 超参数与训练",
        "",
        f"模型可调参数（{len(spec.params)} 个）：`{selected.model_params}`。优化器：{selected.optimizer}，学习率：{selected.lr:g}。",
        f"批大小 {proto['batch_size']}，训练 {proto['epochs']} 轮，损失：{proto['loss']}；调度：{proto['lr_schedule']}。每轮验证，保留验证准确率最高的最早一轮。",
        "",
        "[指标表](results.md) · [配置汇总](results.csv) · [各次训练与时长](results_runs.csv)",
        "",
        "## 图表",
        "",
    ]
    for suffix in figures:
        image = ROOT / "docs" / "figures" / f"{model}_{suffix}.png"
        lines.append(f"![{suffix}]({'../' if validation_only else ''}../../figures/{image.name})\n")
    if (out / "analysis.md").exists():
        lines.append("[结构修改、实验分析与局限](analysis.md)\n")
    lines += [
        "## 复现",
        "",
        "```bash",
        f"traffic run --model {model}",
        f"traffic evaluate --model {model}",
        f"traffic report --model {model}",
        "```",
    ]
    (out / "README.md").write_text("\n".join(lines) + "\n")
    print("wrote", out)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="traffic report")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", choices=available_models())
    group.add_argument("--dataset", action="store_true")
    args = parser.parse_args(argv)
    if args.dataset:
        from traffic.reporting.dataset_doc import render

        (ROOT / "docs" / "dataset.md").write_text(render())
    else:
        report(args.model)
