"""Run with Python 3.10+ and openpyxl to refresh the defense workbook."""
import csv
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

OUT = Path(__file__).resolve().parent
DOC = OUT.parent
names = dict(simplecnn="SimpleCNN", resnet18="ResNet18", vgg11bn="VGG11-BN")
selection = json.loads((DOC.parent / "experiments/selection.json").read_text(encoding="utf8"))["models"]
book = Workbook()
book.remove(book.active)


def sheet(name, note, labels, widths, rows, freeze="C4"):
    ws = book.create_sheet(name)
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = freeze
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.print_title_rows = "1:3"
    ws.append(["GTSRB    /    " + name])
    ws.append([note])
    ws.append(labels)
    for row in rows:
        ws.append(row)
    end = get_column_letter(len(labels))
    ws.auto_filter.ref = f"A3:{end}{ws.max_row}"
    for i, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = width
    for i, line in enumerate(ws.rows, 1):
        ws.row_dimensions[i].height = 34 if i <= 3 else 25
        color = {1: "16324A", 2: "E0F3EF", 3: "086D67"}.get(i, "EFF5F9" if i % 2 else "FFFFFF")
        for c in line:
            c.fill = PatternFill("solid", fgColor=color)
            c.font = Font(name="Microsoft YaHei", size=15 if i == 1 else 11,
                          bold=i in (1, 3) or c.column == 1,
                          color="FFFFFF" if i in (1, 3) else "16324A")
            c.alignment = Alignment(vertical="center", horizontal="left" if i < 3 else "center", wrap_text=i <= 3)
            if i > 3 and isinstance(c.value, float):
                c.number_format = "0.00%" if labels[c.column-1].endswith("%") else "0.0####"
    for i in (1, 2):
        ws.merge_cells(start_row=i, end_row=i, start_column=1, end_column=min(8, len(labels)))


def read(suffix):
    for model in names:
        with (DOC / "model" / model / f"results{suffix}.csv").open(encoding="utf8") as f:
            yield from csv.DictReader(f)


def metrics(r, split):
    return [float(r[split + "_" + k]) for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro")]


def settings(r):
    return [r["optimizer"], float(r["lr"]), float(r["weight_decay"]), float(r["momentum"] or 0) or None,
            int(r["epochs"]), int(r["batch_size"]), int(r["params"])]


labels = ["模型", "配置"]
scores = ["Accuracy %", "Precision 宏 %", "Recall 宏 %", "F1 宏 %"]
params = ["优化器", "初始 LR", "权重衰减", "动量 SGD", "轮数", "批量", "参数量"]
widths = [14, 11, 16, 18, 15, 14]
pw = [12, 12, 13, 13, 9, 9, 16]
final, val, runs = [], [], []
for r in read(""):
    model = r["model"]
    chosen = selection[model]
    key = [names[model], r["config"]]
    n = int(r["val_count"])
    seconds = round(float(r["train_seconds"]) / n, 2)
    if r["config"] == chosen["best_config"]:
        assert n == int(r["test_count"]) == 3
        final.append(key + metrics(r, "test") + [float(r["test_accuracy_std"]), seconds] +
                     settings(r) + [chosen["delivered_exp_id"]])
    structure = r.get("stem", "VGG + 256")
    if model == "simplecnn":
        structure = f'{r["blocks"]} 块 × {r["width_mult"]} / {r["activation"]}'
    val.append(key + metrics(r, "val") + [n, seconds, structure] + settings(r) +
               [float(r["val_accuracy_std"]) if n > 1 else None])
for r in read("_runs"):
    runs.append([names[r["model"]], r["config"], r["exp_id"], int(r["seed"]), int(r["best_epoch"]),
                 round(float(r["train_seconds"]), 2)] + metrics(r, "val") +
                ([float(r["test_accuracy"])] if r["test_accuracy"] else [None]))
sheet("入选配置测试", "官方测试 12,630 张 · 三种子均值，标准差按样本计算。末列是交付权重编号，单次成绩查逐次训练。",
      labels + scores + ["Acc 标准差 %", "秒/次"] + params + ["交付编号"],
      widths + [17, 12] + pw + [14], final)
sheet("配置验证", "验证 7,829 张 · S00 含补跑，首次筛选请看种子 0。S11 重复 S00。单种子不报标准差。结构列依次为块数、宽度倍率、激活或首层方案。",
      labels + scores + ["种子数", "秒/次", "结构"] + params + ["Acc 标准差 %"],
      widths + [10, 12, 26] + pw + [17], val)
sheet("逐次训练", "四项指标取最佳轮验证值。末列为历史测试记录，空白表示无记录。F1、F2 是 S00 补跑编号。",
      labels + ["实验编号", "种子", "最佳轮", "训练秒"] + scores + ["测试 Acc %"],
      [14, 11, 14, 9, 10, 12] + widths[2:] + [16], runs, "D4")
classes = []
for line in (DOC / "dataset.md").read_text(encoding="utf8").splitlines():
    parts = [x.strip() for x in line.strip("|").split("|")]
    if len(parts) == 8 and parts[0].isdigit():
        counts = list(map(int, parts[2:5]))
        classes.append([int(parts[0]), parts[1].split("（")[0], *counts, sum(counts)])
assert [sum(row[j] for row in classes) for j in range(2, 6)] == [31380, 7829, 12630, 51839]
assert list(map(len, (final, val, runs, classes))) == [3, 25, 53, 43]
sheet("类别分配", "共 51,839 张 · 训练 31,380 / 验证 7,829 / 测试 12,630。按类别和轨迹分组划分训练、验证。",
      ["编号", "类别名称", "训练", "验证", "测试", "总量"], [10, 44, 12, 12, 12, 12], classes)
book.save(OUT / "GTSRB.xlsx")
