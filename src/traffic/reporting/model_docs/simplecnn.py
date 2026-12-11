"""docs/model/simplecnn/README.md: structure, hyperparameters, training and results of simplecnn."""
import glob  # noqa: F401
import json  # noqa: F401
import statistics as st  # noqa: F401
from pathlib import Path  # noqa: F401

import numpy as np  # noqa: F401
import pandas as pd  # noqa: F401

from traffic.config import CACHE_DIR, ROOT  # noqa: E402,F401
from traffic.inference.classes import CLASSES  # noqa: E402,F401
from traffic.models import build_model, count_params  # noqa: E402,F401
from traffic.reporting.doc_registry import model_doc  # noqa: E402,F401
from traffic.reporting.results import N_TEST, N_VAL, load, md_table, test_section  # noqa: E402,F401
from traffic.reporting.util import J  # noqa: E402,F401
from traffic.training.protocol import load_protocol  # noqa: E402,F401

proto = load_protocol()
EXP = ROOT / "experiments" / "simplecnn"


@model_doc("simplecnn")
def render():
    df = load("simplecnn")
    R = {r.实验ID: r for r in df.itertuples(index=False)}
    base = J(EXP / "S00.json")
    trial = J(EXP / "S00_trial30.json")
    m = build_model("simplecnn")
    conv = sum(mod.weight.numel() + mod.bias.numel() for mod in m.features if mod.__class__.__name__ == "Conv2d")
    bn = sum(mod.weight.numel() + mod.bias.numel() for mod in m.features if mod.__class__.__name__ == "BatchNorm2d")
    fc1 = sum(p.numel() for p in m.classifier[1].parameters())
    out = sum(p.numel() for p in m.classifier[4].parameters())
    assert conv + bn + fc1 + out == count_params(m) == base["params"]
    ep_sec = [e["seconds"] for e in base["history"]]
    final = [J(f) for f in sorted(glob.glob(str(EXP / "S[0-9][0-9].json")) + glob.glob(str(EXP / "F[12].json")))]
    tot_sec = sum(r["total_train_seconds"] for r in final)
    n = {k: round(v.验证accuracy * N_VAL) for k, v in R.items()}
    # factor effect table: correct validation images relative to S00
    levels = [("学习率（Adam）", [("1e-4", "S02"), ("1e-3（基线）", "S00"), ("1e-2", "S01")]),
              ("优化器", [("Adam 1e-3（基线）", "S00"), ("AdamW 1e-3", "S04"), ("SGD 0.05", "S03")]),
              ("激活函数", [("ReLU（基线）", "S00"), ("LeakyReLU", "S05"), ("GELU", "S06")]),
              ("宽度倍数", [("0.5", "S07"), ("1.0（基线）", "S00"), ("2.0", "S08")]),
              ("卷积块数", [("2", "S09"), ("3（基线）", "S00"), ("4", "S10")])]
    ftab = ["| 因素 | 取值 | 实验 | 验证 accuracy | 答对/7829 | 与 S00 相差 | 参数量 |", "|---|---|---|---|---|---|---|"]
    for fac, lv in levels:
        for lab, e in lv:
            r = R[e]
            ftab.append(f"| {fac} | {lab} | {e} | {r.验证accuracy:.4f} | {n[e]} | {n[e] - n['S00']:+d} | {r.参数量:,} |")
    seeds = [R["S00"], R["F1"], R["F2"]]
    cs = [round(s.验证accuracy * N_VAL) for s in seeds]
    vacc = [s.验证accuracy for s in seeds]
    T = {e: J(EXP / f"test_{e}.json") for e in ("S00", "F1", "F2")}
    tacc = [t["metrics"]["accuracy"] for t in T.values()]
    rec = np.array([t["per_class"]["recall"] for t in T.values()])
    sup = T["S00"]["per_class"]["support"]
    low = np.argsort(rec.mean(0))[:3]
    cm = np.array(T["S00"]["confusion_matrix"])
    pairs = sorted(((cm[i, j], i, j) for i in range(43) for j in range(43) if i != j), reverse=True)[:5]
    dark = {c: [T[e]["per_class"]["recall"][c] for e in T] for c in (6, 8, 10, 42)}
    wd = proto["weight_decay"]
    aug = proto["augmentation"]
    assert all(abs(n[e] - n["S00"]) <= max(cs) - min(cs) for e in ("S03", "S04", "S05", "S08", "S10")), "doc text assumes these stay within the seed range"
    assert all(abs(n[e] - n["S00"]) > max(cs) - min(cs) for e in ("S01", "S02", "S07", "S09")), "doc text assumes these exceed the seed range"
    hp = [
        ("优化器", "adam", "是", "S03（SGD）、S04（AdamW）"),
        ("学习率", "1e-3", "是", "S01（1e-2）、S02（1e-4）、S03（SGD 用 0.05）"),
        ("权重衰减", f"Adam {wd['adam']:g}，AdamW {wd['adamw']:g}，SGD {wd['sgd']:g}", "随优化器", "S03、S04"),
        ("SGD 动量", f"{wd['sgd_momentum']}", "否", ""),
        ("激活函数", "ReLU", "是", "S05（LeakyReLU 0.01）、S06（GELU）"),
        ("宽度倍数", "1.0（通道 32/64/128）", "是", "S07（0.5）、S08（2.0）"),
        ("卷积块数", "3", "是", "S09（2）、S10（4）"),
        ("全连接隐层宽度", "256", "否", ""),
        ("Dropout", "0.5（仅隐层之后）", "否", ""),
        ("批大小", str(proto["batch_size"]), "否", ""),
        ("训练轮数 epochs", str(proto["epochs"]), "否（由 S00 试跑定出）", ""),
        ("学习率调度", "余弦退火到 0，无 warmup", "否", ""),
        ("增强参数", f"平移 ±{aug['translate_px']} 像素，旋转 ±{aug['rotate_deg']}°，亮度和对比度 ×[{aug['brightness'][0]}, {aug['brightness'][1]}]", "否", ""),
        ("数值精度", "bf16 自动混合精度", "否", ""),
        ("随机种子", "调参用 0；最佳配置另训 1、2", "仅 F1、F2", "F1（种子 1）、F2（种子 2）"),
    ]
    hptab = "\n".join(f"| {a} | {b} | {c} | {d} |" for a, b, c, d in hp)
    def cname(c):
        return f"{c} {CLASSES[c][0]}（{CLASSES[c][1]}）"
    return f"""# SimpleCNN

SimpleCNN 是本项目自行设计的基线卷积网络，不是预训练模型。代码在 `src/traffic/models/simplecnn.py`，训练在 `src/traffic/training/train.py`，实验结果在 `experiments/simplecnn/`。本文的数字由 `python -m traffic.reporting.docs` 从结果 JSON 生成。

## 1. 网络结构（基线 S00）

输入 3×32×32，输出 43 类 logits。

| 层 | 说明 | 输出形状 |
|---|---|---|
| 卷积块 1 | Conv 3×3（padding 1，步长 1，3→32），BatchNorm，ReLU，MaxPool 2×2 | 32×16×16 |
| 卷积块 2 | Conv 3×3（32→64），BatchNorm，ReLU，MaxPool 2×2 | 64×8×8 |
| 卷积块 3 | Conv 3×3（64→128），BatchNorm，ReLU，MaxPool 2×2 | 128×4×4 |
| 展平 | | 2048 |
| 全连接 1 | 2048→256，ReLU，Dropout 0.5 | 256 |
| 输出层 | 256→43，共 43 个神经元，不带激活，Softmax 包含在交叉熵损失里 | 43 |

- 卷积层 3 层，每层 1 个卷积（共 3 个卷积），卷积核 3×3；池化层 3 层（MaxPool 2×2）；全连接层 2 层（隐层 256 个神经元，输出层 43 个神经元）。
- 激活函数 ReLU，损失函数交叉熵，不加类别权重。
- 参数量 {base['params']:,}：卷积 {conv:,}，BatchNorm {bn:,}（只计可训练的 γ 和 β），全连接 1 {fc1:,}，输出层 {out:,}。与设计时的手算值一致。

## 2. 超参数

共 {len(hp)} 项，下表给出取值、是否在实验中变化，以及对应实验。

| 超参 | 基线值 | 是否变化 | 变化的实验 |
|---|---|---|---|
{hptab}

**设置依据：**
- 基线取 Adam、学习率 1e-3、ReLU，是这类小型卷积网络的常用起点，不是调出来的。其余实验每次只改一个因素。
- **S03 同时改了两项**：优化器换成 SGD 的同时，学习率改为 0.05（动量 0.9，权重衰减 5e-4）。因为 Adam 和 SGD 的合适学习率范围不同，直接沿用 1e-3 对 SGD 不公平。所以 S03 的结果反映的是"SGD 配 0.05"这一组，不能单独归因于优化器。
- 权重衰减随优化器给定：Adam 为 0，AdamW 为 1e-2，SGD 为 5e-4。所以 S04 与 S00 的区别是"AdamW 加权重衰减"这一组。
- 批大小、增强、调度、精度对所有实验固定，取自冻结的 `experiments/protocol.yaml`。`experiments/protocol.yaml` 和 `split.csv` 的 sha256 记录在 `experiments/frozen_hashes.txt`。本项目最初的协议文件是 JSON，三个模型各有一份旧哈希文件（`experiments/<模型>/frozen_hashes.txt`），保留作历史记录。

## 3. 训练过程

- 数据一次性放上 GPU，增强和取批都在 GPU 上完成，不用 DataLoader。硬件：NVIDIA GeForce RTX 4060 Laptop GPU。
- 每个 epoch 先在训练集上增强并更新，再在验证集上评估；保存验证 accuracy 最高的 epoch 的权重，并列时取最早的。
- **epoch 数的确定：** 先用 30 个 epoch 试跑 S00（保留为 `S00_trial30.json`），最佳 epoch 是第 {trial['best_epoch']} 个，验证 accuracy {trial['val_metrics']['accuracy']:.4f}，不在最后 5 个 epoch 内，按预定规则把 epoch 数改为 {proto['epochs']}，在协议冻结后重跑 S00，最佳 epoch 是第 {base['best_epoch']} 个，验证 accuracy {base['val_metrics']['accuracy']:.4f}。
- **训练时长：** S00 单个 epoch 约 {st.median(ep_sec[1:]):.1f} 秒（第 1 个 epoch {ep_sec[0]:.1f} 秒，含初始化），一次 {proto['epochs']} 个 epoch 的训练约 {base['total_train_seconds']:.0f} 秒。{len(final)} 次正式训练（S00 到 S11、F1、F2）合计 {tot_sec:.0f} 秒，单次耗时在 {min(r['total_train_seconds'] for r in final):.0f} 到 {max(r['total_train_seconds'] for r in final):.0f} 秒之间，其中 2 倍宽度的 S08 最慢。另有 30 epoch 试跑 {trial['total_train_seconds']:.0f} 秒。
- 同配置同种子的两次训练（S00 与 S11）的每个 epoch 的损失和准确率完全相同，在这台机器上训练可复现。这是观察到的现象，没有开启严格的确定性算法。

![训练曲线](../../figures/simplecnn_curves.png)

## 4. 是否修改了网络结构

SimpleCNN 是自行设计的，没有修改预训练结构。实验中只改了宽度和层数这两个结构因素，每次改一个：

- **宽度倍数**：所有卷积通道乘以倍数后取整（基线 32/64/128），全连接隐层固定为 256。0.5 倍的通道是 16/32/64，2 倍是 64/128/256。
- **卷积块数**：2 块的通道是 32/64，4 块是 32/64/128/256。块数变化会改变展平后的维度（2 块 4096，3 块 2048，4 块 1024），所以参数量不随块数单调变化：2 块 {R['S09'].参数量:,}，3 块 {R['S00'].参数量:,}，4 块 {R['S10'].参数量:,}。2 块的参数量比基线多，因为全连接 1 的输入更大。

## 5. 实验结果

### 验证集（表格由 `traffic.reporting.results` 生成，与 `results.md` 相同）

{md_table(df)}

### 各因素的影响（验证集，种子 0）

{chr(10).join(ftab)}

![各因素对验证准确率的影响](../../figures/simplecnn_factors.png)

### 种子带来的波动

最佳配置（S00，Adam 基线）另训种子 1、2（F1、F2）。三个种子的验证答对数分别是 {cs[0]}、{cs[1]}、{cs[2]}，极差 {max(cs) - min(cs)} 张（占 {N_VAL} 张的 {100*(max(cs)-min(cs))/N_VAL:.2f}%）；验证 accuracy 均值 {st.mean(vacc):.4f}，标准差 {st.stdev(vacc):.4f}。

据此：
- 学习率 1e-2（S01，相差 {n['S01'] - n['S00']:+d} 张）和 1e-4（S02，{n['S02'] - n['S00']:+d} 张）、宽度 0.5（S07，{n['S07'] - n['S00']:+d} 张）、2 个卷积块（S09，{n['S09'] - n['S00']:+d} 张）与基线的差距超过这个极差。
- S03、S04、S05、S08、S10 与 S00 的差距（分别 {n['S03'] - n['S00']:+d}、{n['S04'] - n['S00']:+d}、{n['S05'] - n['S00']:+d}、{n['S08'] - n['S00']:+d}、{n['S10'] - n['S00']:+d} 张）都在这个极差以内，单种子无法判断它们与基线孰优孰劣。
- S11 按规则（每个因素取最优值，并列取基线）推出的配置与 S00 完全相同，所以只是重复。S04（AdamW）与 S00 的验证答对数相同，按规则取基线 S00 作为最佳配置。
- 调参和选最佳配置都用种子 0，而种子 0（S00）的验证答对数在三个种子中最高，所以对外报告以三个种子的均值为准。

### 测试集（最佳配置 S00 的 3 个种子，各评估一次）

{test_section("simplecnn")}

- 测试 accuracy 均值 {st.mean(tacc):.4f}，比验证集的均值（{st.mean(vacc):.4f}）低 {100*(st.mean(vacc)-st.mean(tacc)):.2f} 个百分点。验证集由训练集按轨迹划出，测试集是官方独立的测试集；本项目没有单独验证两者差距的原因。
- 每类测试 recall 均值最低的三类：{"；".join(f"{cname(c)} {100*rec.mean(0)[c]:.1f}%（{sup[c]} 张）" for c in low)}。
- 种子 0 的混淆矩阵中，被误判最多的 5 组（真实类 → 预测类，张数）：{"；".join(f"{i}→{j}，{v} 张" for v, i, j in pairs)}。
- 训练集中暗图占比高的类别，其测试 recall（三个种子）：{"；".join(f"类 {c}：{'/'.join(f'{x:.3f}' for x in v)}" for c, v in dark.items())}。

![测试集混淆矩阵（种子 0）](../../figures/simplecnn_confusion.png)

![测试集每类 recall](../../figures/simplecnn_per_class_recall.png)

## 6. 复现

```bash
source ~/envs/ai-traffic/bin/activate
python -m traffic.data.prepare                      # 缓存、划分、草稿协议
python -m traffic.training.train --model simplecnn --exp-id S00 --seed 0   # 单次实验
python -m traffic.training.run_experiments --model simplecnn   # S01 到 S10
python -m traffic.training.run_experiments --model simplecnn --only S11 F1 F2
python -m traffic.evaluation.evaluate --model simplecnn --exp-id S00         # 测试集，每个（实验，种子）至多一次
python -m traffic.reporting.results --model simplecnn && python -m traffic.reporting.figures --model simplecnn
```

## 7. 局限

- 调参阶段每个配置只有一个种子，差距在 {max(cs) - min(cs)} 张以内的配置无法区分优劣。
- 输入缩放到 32×32 且不保持宽高比，约一半的训练图是放大得到的。
- 验证集上最弱的类和测试集上最弱的类不同，验证集上的弱点对测试集没有预测力。
"""
