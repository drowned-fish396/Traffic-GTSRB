"""Inspect instantiated layers; do not equate a module count with paper depth."""

from collections import Counter

from traffic.gtsrb import IMAGE_CHANNELS, IMAGE_SIZE, NUM_CLASSES
from traffic.models import build_model, count_params


def describe(run):
    model = build_model(run.model, **run.model_params)
    layers = [m for m in model.sublayers() if not list(m.children())]
    counts = Counter(type(m).__name__ for m in layers)
    lines = [
        f"输入：{IMAGE_CHANNELS}×{IMAGE_SIZE}×{IMAGE_SIZE}。输出：{NUM_CLASSES} 类。可训练参数：{count_params(model):,}。",
        "",
        "按模块统计（不含函数式操作）：" + "、".join(f"{k} × {v}" for k, v in counts.items()),
        "",
        "| 模块路径 | 类型与参数 |",
        "|---|---|",
    ]
    for name, m in model.named_sublayers():
        if not list(m.children()):
            lines.append(f"| `{name}` | `{m}` |")
    return "\n".join(lines)
