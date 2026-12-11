"""docs/model/vgg11bn/README.md: structure, hyperparameters, training and results of vgg11bn."""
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


@model_doc("vgg11bn", requires=("selection.json",))
def render():
    import torch
    from traffic.reporting.results import MULTI, SEEDS, load_multi, ms
    E = ROOT / "experiments" / "vgg11bn"
    sel = J(E / "selection.json")
    best = sel["selected_config"]
    runs = load_multi("vgg11bn")
    by = {c: [x for x in runs if x["cfg"] == c] for c in MULTI["vgg11bn"]}
    rank = {r["config"]: i for i, r in enumerate(sel["ranking"], 1)}
    vorder = [r["config"] for r in sel["ranking"]]
    P = {sd: J(E / f"{best}_s{sd}.json") for sd in SEEDS}
    m = build_model("vgg11bn")
    convs = [x for x in m[0] if isinstance(x, torch.nn.Conv2d)]
    pools = [x for x in m[0] if isinstance(x, torch.nn.MaxPool2d)]
    lins = [x for x in m[1:] if isinstance(x, torch.nn.Linear)]
    conv_bn = sum(p.numel() for p in m[0].parameters()); head = sum(p.numel() for p in m[1:].parameters())
    n_params = count_params(m)
    assert n_params == by["V00"][0]["r"]["params"] and len(convs) == 8 and len(pools) == 5 and len(lins) == 2
    assert tuple(m[0](torch.randn(2, 3, 32, 32)).shape) == (2, 512, 1, 1)
    chans = [c.out_channels for c in convs]
    v = lambda c, k: [x["r"]["val_metrics"][k] for x in by[c]]  # noqa: E731
    t = lambda c, k: [x["t"]["metrics"][k] for x in by[c]]  # noqa: E731
    sec = {c: st.mean(x["r"]["total_train_seconds"] for x in by[c]) for c in by}
    ep = {c: st.median(e["seconds"] for e in by[c][0]["r"]["history"][1:]) for c in by}
    allsec = sum(x["r"]["total_train_seconds"] for x in runs)
    diverged = [c for c in by if any(x["r"]["diverged"] for x in by[c])]
    trank = sorted(MULTI["vgg11bn"], key=lambda c: -st.mean(t(c, "accuracy")))
    tpos = {c: i for i, c in enumerate(trank, 1)}
    mean_cor = lambda c, f, n: st.mean(a * n for a in f(c, "accuracy"))  # noqa: E731
    gap_v = mean_cor(best, v, N_VAL) - mean_cor(vorder[1], v, N_VAL)
    gap_t = mean_cor(trank[0], t, N_TEST) - mean_cor(best, t, N_TEST)
    sd_t = st.stdev(a * N_TEST for a in t(best, "accuracy"))
    near = [c for c in MULTI["vgg11bn"] if c not in (best, trank[0]) and abs(st.mean(t(c, "accuracy")) - st.mean(t(best, "accuracy"))) < 0.0005]
    rn_best = J(ROOT / "experiments" / "resnet18" / "selection.json")["selected_config"]
    rn = [J(ROOT / "experiments" / "resnet18" / f"test_{rn_best}_s{sd}.json")["metrics"] for sd in SEEDS]
    sc = [J(ROOT / "experiments" / "simplecnn" / f"test_{e}.json")["metrics"] for e in ("S00", "F1", "F2")]
    b_t = [x["t"]["metrics"] for x in by[best]]
    rec = np.array([x["t"]["per_class"]["recall"] for x in by[best]]); sup = by[best][0]["t"]["per_class"]["support"]
    low = np.argsort(rec.mean(0))[:3]
    cname = lambda c: f"{c} {CLASSES[c][0]}（{CLASSES[c][1]}）"  # noqa: E731
    low_txt = "；".join(f"{cname(c)} 均值 {100*rec.mean(0)[c]:.1f}%（{sup[c]} 张，种子 0/1/2：{'/'.join(f'{x:.3f}' for x in rec[:, c])}）" for c in low)
    curve = []
    for sd in SEEDS:
        h = P[sd]["history"]
        full = next((e["epoch"] for e in h if e["train_acc"] >= 0.999), None)
        va = [e["val_acc"] for e in h]; peak = 0.0; drop = (0.0, 0)
        for i, a in enumerate(va):
            peak = max(peak, a)
            if peak - a > drop[0]:
                drop = (peak - a, i + 1)
        curve.append(f"种子 {sd}：训练 accuracy 首次到 0.999 以上在第 {full if full else '（未达到）'} 个 epoch，最终训练损失 {h[-1]['train_loss']:.4f}；验证 accuracy 相对此前最高值的最大回落 {100*drop[0]:.2f} 个百分点（第 {drop[1]} 个 epoch）")
    hp = [
        ("优化器", "Adam", "是", "V02、V03（AdamW）、V04、V05（SGD）"),
        ("学习率", "1e-3", "是", "V01、V03（3e-4）、V04（0.05）、V05（0.01）"),
        ("权重衰减", "Adam 0，AdamW 1e-2，SGD 5e-4", "随优化器", "V02 到 V05"),
        ("SGD 动量", "0.9", "否", ""),
        ("分类头隐层宽度", "256", "否", ""),
        ("Dropout", "0.5（仅隐层之后）", "否", ""),
        ("批大小", str(proto["batch_size"]), "否", ""),
        ("训练轮数 epochs", str(proto["epochs"]), "否（来自 01 的冻结协议）", ""),
        ("学习率调度", "余弦退火到 0，无 warmup", "否", ""),
        ("增强", "平移 ±3 像素，旋转 ±10°，亮度和对比度 ×[0.8, 1.2]", "否", ""),
        ("数值精度", "bf16 自动混合精度", "否", ""),
        ("随机种子", "每个配置 0、1、2", "全部配置", "每个配置 3 个种子"),
    ]
    hptab = "\n".join(f"| {a} | {b} | {c} | {d} |" for a, b, c, d in hp)
    assert vorder[-1] == trank[-1] == "V05" and vorder[0] != trank[0], "doc text assumes V05 is last on both and the first place differs"
    others_t = "、".join(f"{c}（{ms(t(c, 'accuracy'))}）" for c in trank)
    return f"""# VGG11-BN

从头训练的 VGG11-BN 卷积部分加自定义分类头，不使用预训练权重，作为"只有卷积堆叠、没有残差连接"的对照。代码在 `src/traffic/models/vgg11bn.py`，结果在 `experiments/vgg11bn/`，训练协议与另外两个模型完全相同（来自冻结的 `experiments/protocol.yaml`）。本文的数字由 `python -m traffic.reporting.docs` 从结果 JSON 生成。

## 1. 网络结构

输入 3×32×32，输出 43 类 logits。

| 部分 | 说明 |
|---|---|
| 卷积部分 | {len(convs)} 个 Conv 3×3（padding 1，步长 1），每个后接 BatchNorm 和 ReLU。通道序列 {"、".join(map(str, chans))}，在第 1、2、4、6、8 个卷积后各接 1 个 MaxPool 2×2（步长 2），共 {len(pools)} 个 |
| 空间尺寸 | 32 → 16 → 8 → 4 → 2 → 1，卷积部分输出 512×1×1 |
| 自适应池化 | 去掉 |
| 分类头 | 展平 512 → 全连接 256 → ReLU → Dropout 0.5 → 全连接 43，输出层共 43 个神经元 |

- 卷积层 {len(convs)} 层，卷积核 3×3；池化层 {len(pools)} 层（最大池化）；全连接层 {len(lins)} 层（隐层 256 个神经元，输出层 43 个神经元）。
- 激活函数 ReLU，损失函数交叉熵，不加类别权重。
- 参数量 {n_params:,}：卷积和 BatchNorm {conv_bn:,}（BatchNorm 只计可训练的 γ 和 β），分类头 {head:,}。与设计时的手算值一致。

## 2. 是否修改了网络结构

修改了分类头，卷积部分没有改。原版 VGG11-BN 在卷积部分之后有自适应平均池化（把特征图拉到 7×7），再接 25088 → 4096 → 4096 → 1000 的分类头，约 1.2 亿参数，针对 224×224 的输入设计。本项目的输入只有 32×32，卷积部分输出 512×1×1，自适应池化没有意义，原版分类头也用不上，容易过拟合。所以改为 512 → 256 → 43，并加 Dropout 0.5。输出层由 1000 改为 43，不使用预训练权重。

本项目没有做"原版分类头"的对照实验：那需要再构造一个与 32×32 输入不匹配的结构，对本项目没有信息量。所以这个改动的效果没有被实验验证，只是出于输入尺寸的理由。

## 3. 超参数

共 {len(hp)} 项。

| 超参 | 基线值（V00） | 是否变化 | 变化的实验 |
|---|---|---|---|
{hptab}

**设置依据：**
- 基线取 Adam、1e-3，与另外两个模型的基线一致。Adam、AdamW 的学习率取 1e-3 和 3e-4，SGD 取 0.05 和 0.01，是这类网络常见的取值范围，不是调出来的。
- V02 到 V05 同时改变了权重衰减（AdamW 1e-2，SGD 5e-4），因为权重衰减属于优化器设置的一部分，所以它们的结果反映的是"优化器加对应权重衰减"这一组。
- 批大小、增强、调度、精度对所有实验固定，取自冻结协议。`experiments/protocol.yaml` 和 `split.csv` 的 sha256 记录在 `experiments/frozen_hashes.txt`。本项目最初的协议文件是 JSON，三个模型各有一份旧哈希文件（`experiments/<模型>/frozen_hashes.txt`），保留作历史记录。
- 每个配置跑 3 个种子（0、1、2），共 {len(runs)} 次训练。**最佳配置 {best}** 在任何测试集评估之前，按 3 个种子的验证 accuracy 均值选定，记录在 `experiments/vgg11bn/selection.json`（生成于 {sel["generated_at"]}）。

## 4. 训练过程

- 数据一次性放上 GPU，增强和取批在 GPU 上完成。硬件：NVIDIA GeForce RTX 4060 Laptop GPU。epoch 数 {proto["epochs"]}，来自 SimpleCNN 阶段确定并冻结的协议，本阶段没有修改。
- 保存验证 accuracy 最高的 epoch 的权重，并列取最早的。
- **训练时长：** Adam 和 AdamW 配置单个 epoch 中位数约 {st.mean([ep[c] for c in ("V00", "V01", "V02", "V03")]):.1f} 秒、一次训练约 {st.mean([sec[c] for c in ("V00", "V01", "V02", "V03")]):.0f} 秒；SGD 配置（V04、V05）单个 epoch 约 {ep["V04"]:.1f} 和 {ep["V05"]:.1f} 秒、一次约 {sec["V04"]:.0f} 和 {sec["V05"]:.0f} 秒。{len(runs)} 次训练合计 {allsec:.0f} 秒（{allsec/60:.0f} 分钟）。耗时是同一台机器上的实测，只作参考。
- {"没有训练发散的配置。" if not diverged else "训练发散的配置：" + "、".join(diverged)}
- 最佳配置 {best} 的曲线（三个种子）：{"；".join(curve)}。

![最佳配置的训练曲线](../../figures/vgg11bn_curves.png)

## 5. 实验结果

每个配置 3 个种子，下表为均值 ± 样本标准差（n−1）。

{(ROOT / "docs" / "model" / "vgg11bn" / "results.md").read_text().split(chr(10), 3)[3].rstrip().replace("## ", "#### ")}

### 优化器和学习率的影响（验证集）

![优化器和学习率](../../figures/vgg11bn_optim.png)

### 怎么解读这些结果

- **验证排名和测试排名不一致。** 验证 accuracy 均值最高的是 {best}（{ms(v(best, "accuracy"))}），按预定规则被选为最佳配置；但它在测试集上排第 {tpos[best]}（{ms(t(best, "accuracy"))}），测试第 1 名是 {trank[0]}（{ms(t(trank[0], "accuracy"))}），它在验证集上排第 {rank[trank[0]]}。{trank[0]} 比 {best} 平均多答对 {gap_t:.1f} 张测试图，约是 {best} 种子间标准差（{sd_t:.1f} 张）的 {gap_t / sd_t:.1f} 倍。测试排名（高到低）：{others_t}。按已定的规则，测试结果只用于报告，不用来改选。
- 验证第 1 名 {best} 与第 2 名 {vorder[1]}（{ms(v(vorder[1], "accuracy"))}）每个种子平均只差 {gap_v:.1f} 张，两者分不出高下。测试集上 {best} 与 {"、".join(near) if near else "其他配置"} 的均值差在 0.05 个百分点以内。
- 在两个集合上排最后的都是 {vorder[-1]}（SGD 学习率 0.01）。两个集合的完整排名为：验证 {" > ".join(vorder)}；测试 {" > ".join(trank)}。位置没有变化的配置：{"、".join(c + "（第 " + str(vorder.index(c) + 1) + " 名）" for c in vorder if vorder.index(c) == trank.index(c))}。
- 与另外两个模型最佳配置的测试 accuracy 比较：VGG11-BN {best} {ms([x["accuracy"] for x in b_t])}，ResNet18 {rn_best} {ms([x["accuracy"] for x in rn])}，SimpleCNN S00 {ms([x["accuracy"] for x in sc])}。差距与各自的标准差同量级，不能据此说哪个模型更好。参数量 VGG11-BN 约 {n_params / 1e6:.1f}M、ResNet18 约 {J(ROOT / "experiments" / "resnet18" / "R01_s0.json")["params"] / 1e6:.1f}M、SimpleCNN 约 0.63M；单次训练耗时 {sec[best]:.0f} 秒（{best}）、{J(ROOT / "experiments" / "resnet18" / "R01_s0.json")["total_train_seconds"]:.0f} 秒（{rn_best}_s0）、{J(ROOT / "experiments" / "simplecnn" / "S00.json")["total_train_seconds"]:.0f} 秒（S00）。

### 最佳配置在测试集上的每类表现

![测试集混淆矩阵（种子 0）](../../figures/vgg11bn_confusion.png)

![测试集每类 recall](../../figures/vgg11bn_per_class_recall.png)

最佳配置 {best} 每类测试 recall 均值最低的三类：{low_txt}。这些类别在种子之间的 recall 差异大，图中误差条最大的就是它们；这里只按 recall 数字描述，没有逐张核对误判的原因。

## 6. 复现

```bash
source ~/envs/ai-traffic/bin/activate
python -m traffic.training.train --model vgg11bn --exp-id V00_s0 --optimizer adam --lr 1e-3 --seed 0
python -m traffic.training.run_experiments --model vgg11bn # 6 个配置 x 种子 0/1/2，已有结果自动跳过
# 选最佳配置并写 selection.json 之后：
python -m traffic.evaluation.evaluate --model vgg11bn --exp-id V04_s0       # 每个（实验，种子）至多一次
python -m traffic.reporting.results --model vgg11bn && python -m traffic.reporting.figures --model vgg11bn
```

## 7. 局限

- 每个配置只有 3 个种子，标准差本身估计得很粗，差距在标准差以内的配置无法区分优劣。
- 验证排名与测试排名不一致，说明按验证集选出的"最佳"配置不一定是测试集上最好的。
- 输入缩放到 32×32 且不保持宽高比。
- 分类头的改动没有通过实验验证，只是出于输入尺寸的考虑。
"""
