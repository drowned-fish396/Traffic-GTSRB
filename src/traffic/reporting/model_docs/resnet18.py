"""docs/model/resnet18/README.md: structure, hyperparameters, training and results of resnet18."""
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


@model_doc("resnet18", requires=("selection.json",))
def render():
    import torch
    import torchvision  # noqa: F401
    from traffic.reporting.results import MULTI, SEEDS, load_multi, ms
    E = ROOT / "experiments" / "resnet18"
    sel = J(E / "selection.json")
    best = sel["selected_config"]
    runs = load_multi("resnet18")
    by = {c: [x for x in runs if x["cfg"] == c] for c in MULTI["resnet18"]}
    rank = {r["config"]: i for i, r in enumerate(sel["ranking"], 1)}
    cn = {c: sel_r for c, sel_r in zip([r["config"] for r in sel["ranking"]], sel["ranking"])}
    P = {s: J(E / f"{best}_s{s}.json") for s in SEEDS}
    # structure facts from the actual model
    ms_ = {stem: build_model("resnet18", stem=stem) for stem in ("cifar", "orig")}
    n3 = sum(1 for m in ms_["cifar"].modules() if isinstance(m, torch.nn.Conv2d) and m.kernel_size == (3, 3))
    n1 = sum(1 for m in ms_["cifar"].modules() if isinstance(m, torch.nn.Conv2d) and m.kernel_size == (1, 1))
    np_ = {k: count_params(v) for k, v in ms_.items()}
    assert np_["cifar"] == by["R01"][0]["r"]["params"] and np_["orig"] == by["R00"][0]["r"]["params"]
    v = lambda c, k: [x["r"]["val_metrics"][k] for x in by[c]]  # noqa: E731
    t = lambda c, k: [x["t"]["metrics"][k] for x in by[c]]  # noqa: E731
    vacc = lambda c: [x["r"]["val_metrics"]["accuracy"] for x in by[c]]  # noqa: E731
    n = lambda c, a: [round(x * N_VAL) for x in a]  # noqa: E731
    r00c = [round(a * N_VAL) for a in vacc("R00")]; r01c = [round(a * N_VAL) for a in vacc("R01")]
    r00t = [round(a * N_TEST) for a in t("R00", "accuracy")]; r01t = [round(a * N_TEST) for a in t("R01", "accuracy")]
    sec = {c: st.mean(x["r"]["total_train_seconds"] for x in by[c]) for c in by}
    allsec = sum(x["r"]["total_train_seconds"] for x in runs)
    ep = {c: st.median(e["seconds"] for e in by[c][0]["r"]["history"][1:]) for c in by}
    best_t = ms([x["t"]["metrics"]["accuracy"] for x in by[best]])
    sc = [J(ROOT / "experiments" / "simplecnn" / f"test_{e}.json")["metrics"] for e in ("S00", "F1", "F2")]
    sc_acc = ms([m["accuracy"] for m in sc]); sc_rec = ms([m["recall_macro"] for m in sc])
    r1 = [x["t"] for x in by[best]]
    rec = np.array([x["per_class"]["recall"] for x in r1]); sup = r1[0]["per_class"]["support"]
    unstable = [c for c in range(43) if rec[:, c].max() - rec[:, c].min() >= 0.2]
    parts = []
    for sd in SEEDS:
        h = P[sd]["history"]
        full = next((e["epoch"] for e in h if e["train_acc"] >= 0.9999), None)
        va = [e["val_acc"] for e in h]
        peak = 0.0; drop = (0.0, 0)
        for i, a in enumerate(va):
            peak = max(peak, a)
            if peak - a > drop[0]:
                drop = (peak - a, i + 1)
        parts.append(f"种子 {sd}：训练 accuracy 首次到 0.9999 以上在第 {full if full else '（未达到）'} 个 epoch，最终训练损失 {h[-1]['train_loss']:.4f}；验证 accuracy 相对此前最高值的最大回落 {100*drop[0]:.2f} 个百分点（第 {drop[1]} 个 epoch）")
    curve_note = "；".join(parts) + "。"
    ust = "；".join(f"类 {c}（{sup[c]} 张）{'/'.join(f'{x:.3f}' for x in rec[:, c])}" for c in unstable)
    trank = sorted(MULTI["resnet18"], key=lambda c: -st.mean(t(c, "accuracy")))
    vorder = [r["config"] for r in sel["ranking"]]
    moved = [(c, rank[c], trank.index(c) + 1) for c in vorder if rank[c] != trank.index(c) + 1]
    diverged = [c for c in by if any(x["r"]["diverged"] for x in by[c])]
    gap = lambda a, b: st.mean(a) - st.mean(b)  # noqa: E731
    df_ = pd.read_csv(ROOT / "docs" / "model" / "resnet18" / "results.md".replace("md", "csv"))
    hp = [
        ("首层 stem", "cifar（3×3，步长 1）", "是", "R00（orig：7×7，步长 2 加最大池化）"),
        ("优化器", "Adam", "是", "R03、R04（AdamW）、R05、R06（SGD）"),
        ("学习率", "1e-3", "是", "R02（3e-4）、R04（3e-4）、R05（0.05）、R06（0.01）"),
        ("权重衰减", "Adam 0，AdamW 1e-2，SGD 5e-4", "随优化器", "R03 到 R06"),
        ("SGD 动量", "0.9", "否", ""),
        ("批大小", str(proto["batch_size"]), "否", ""),
        ("训练轮数 epochs", str(proto["epochs"]), "否（来自 01 的冻结协议）", ""),
        ("学习率调度", "余弦退火到 0，无 warmup", "否", ""),
        ("增强", "平移 ±3 像素，旋转 ±10°，亮度和对比度 ×[0.8, 1.2]", "否", ""),
        ("数值精度", "bf16 自动混合精度", "否", ""),
        ("随机种子", "每个配置 0、1、2", "全部配置", "每个配置 3 个种子"),
    ]
    hptab = "\n".join(f"| {a} | {b} | {c} | {d} |" for a, b, c, d in hp)
    return f"""# ResNet18

从头训练的 ResNet18（`torchvision.models.resnet18(weights=None, num_classes=43)`），不使用 ImageNet 预训练权重。代码在 `src/traffic/models/resnet18.py`，结果在 `experiments/resnet18/`，训练协议与 SimpleCNN 完全相同（来自冻结的 `experiments/protocol.yaml`）。本文的数字由 `python -m traffic.reporting.docs` 从结果 JSON 生成。

## 1. 网络结构

输入 3×32×32，输出 43 类 logits。有两个版本，区别只在首层：

| 项 | 改造版（stem=cifar，R01 到 R06） | 原始版（stem=orig，R00） |
|---|---|---|
| 首层 | Conv 3×3，步长 1，padding 1，64 通道，无 bias | Conv 7×7，步长 2，padding 3，64 通道 |
| 首层后的 BN 和 ReLU | 有 | 有 |
| 首个池化 | 去掉 | MaxPool 3×3，步长 2 |
| 残差阶段 | 4 个阶段，每阶段 2 个 BasicBlock，通道 64、128、256、512，步长 1、2、2、2 | 同左 |
| 全局池化 | 全局平均池化 | 同左 |
| 输出层 | 全连接 512→43，共 43 个神经元 | 同左 |
| 进入 layer1 的空间尺寸 | 32×32 | 8×8 |
| 参数量 | {np_["cifar"]:,} | {np_["orig"]:,} |

- 卷积层：3×3 卷积 {n3} 层（首层 1 层加残差块内 16 层），1×1 捷径卷积 {n1} 层；全连接 1 层。
- 激活函数 ReLU，损失函数交叉熵，不加类别权重。池化层为全局平均池化（原始版另有 1 个最大池化）。
- 参数量与设计时的手算值一致（改造版 11,190,891，原始版 11,198,571）。

## 2. 是否修改了网络结构

修改了。在标准的 ResNet18 上做了四处改动：

1. 首层由 7×7 步长 2 改为 3×3 步长 1。
2. 去掉首个最大池化。这两处让进入 layer1 的特征图保持 32×32；标准结构会在进入残差阶段前先缩成 8×8，对 32×32 的输入损失了太多空间信息。
3. 输出层由 1000 类改为 43 类。
4. 不使用预训练权重。

**改造是否有效（验证集，3 个种子）：** R00（原始版）{ms(vacc("R00"))}（每个种子答对 {r00c}），R01（改造版）{ms(vacc("R01"))}（{r01c}）。三个种子的范围没有重叠。测试集上 R00 为 {ms(t("R00", "accuracy"))}（{r00t}），R01 为 {ms(t("R01", "accuracy"))}（{r01t}）。改造版高 {100*gap(vacc("R01"), vacc("R00")):.2f} 个百分点（验证）和 {100*gap(t("R01", "accuracy"), t("R00", "accuracy")):.2f} 个百分点（测试）。代价是训练耗时从约 {sec["R00"]:.0f} 秒增到约 {sec["R01"]:.0f} 秒（单个 epoch 中位数 {ep["R00"]:.1f} 秒对 {ep["R01"]:.1f} 秒），因为 layer1 在更大的特征图上计算。

![首层改造的影响](../../figures/resnet18_stem.png)

## 3. 超参数

共 {len(hp)} 项。

| 超参 | 基线值（R01） | 是否变化 | 变化的实验 |
|---|---|---|---|
{hptab}

**设置依据：**
- 基线取 Adam、1e-3，与 SimpleCNN 的基线一致，方便比较。Adam 和 AdamW 的学习率取 1e-3 和 3e-4，SGD 取 0.05 和 0.01，是这类网络常见的取值范围，不是调出来的。
- R00 与 R01 只差首层。
- R03 到 R06 同时改变了权重衰减（AdamW 1e-2，SGD 5e-4），因为权重衰减属于优化器设置的一部分，所以它们的结果反映的是"优化器加对应权重衰减"这一组。
- 批大小、增强、调度、精度对所有实验固定，取自冻结协议。`experiments/protocol.yaml` 和 `split.csv` 的 sha256 记录在 `experiments/frozen_hashes.txt`。本项目最初的协议文件是 JSON，三个模型各有一份旧哈希文件（`experiments/<模型>/frozen_hashes.txt`），保留作历史记录。
- 每个配置跑 3 个种子（0、1、2），共 {len(runs)} 次训练。**最佳配置 {best}** 在任何测试集评估之前，按 3 个种子的验证 accuracy 均值选定，记录在 `experiments/resnet18/selection.json`（生成于 {sel["generated_at"]}）。

## 4. 训练过程

- 数据一次性放上 GPU，增强和取批在 GPU 上完成。硬件：NVIDIA GeForce RTX 4060 Laptop GPU。epoch 数 {proto["epochs"]}，来自 SimpleCNN 阶段确定并冻结的协议，本阶段没有修改。
- 保存验证 accuracy 最高的 epoch 的权重，并列取最早的。
- **训练时长：** 改造版单个 epoch 中位数约 {ep["R01"]:.1f} 秒，一次训练约 {sec["R01"]:.0f} 秒；原始版单个 epoch 约 {ep["R00"]:.1f} 秒，一次约 {sec["R00"]:.0f} 秒。{len(runs)} 次训练合计 {allsec:.0f} 秒（{allsec/60:.0f} 分钟）。耗时是同一台机器上的实测，只作参考。
- {"没有训练发散的配置。" if not diverged else "训练发散的配置：" + "、".join(diverged)}
- 最佳配置 {best} 的曲线（三个种子）：{curve_note}

![最佳配置的训练曲线](../../figures/resnet18_curves.png)

## 5. 实验结果

每个配置 3 个种子，下表为均值 ± 样本标准差（n−1）。

{(ROOT / "docs" / "model" / "resnet18" / "results.md").read_text().split(chr(10), 3)[3].rstrip().replace("## ", "#### ")}

### 优化器和学习率的影响（改造版首层，验证集）

![优化器和学习率](../../figures/resnet18_optim.png)

### 怎么解读这些差距

- 最佳配置 {best} 的验证 accuracy {ms(vacc(best))}，但与第 2 名 {vorder[1]}（{ms(vacc(vorder[1]))}）只差 {st.mean([x * N_VAL for x in vacc(best)]) - st.mean([x * N_VAL for x in vacc(vorder[1])]):.1f} 张（每个种子平均），小于两者各自的种子间标准差，两者分不出高下。选 {best} 是按预定规则得到的结果，不是证明它更好。
- 测试集上 {best}（{best_t}）与 {vorder[1]}（{ms(t(vorder[1], "accuracy"))}）同样接近。宏平均 recall 则是 {ms(t(best, "recall_macro"))} 对 {ms(t(vorder[1], "recall_macro"))}，{vorder[1]} 的种子间波动更小。
- 验证排名与测试排名{"一致" if not moved else "不完全一致：" + "；".join(f"{c} 验证第 {a} 名、测试第 {b} 名" for c, a, b in moved)}。
- 与 SimpleCNN 最佳配置比较：测试 accuracy {best_t} 对 {sc_acc}，宏平均 recall {ms([x["t"]["metrics"]["recall_macro"] for x in by[best]])} 对 {sc_rec}。差距都小于各自的标准差，不能据此说哪个模型更好。ResNet18 参数量约 {np_["cifar"] / 1e6:.1f}M，SimpleCNN 约 0.63M，ResNet18 单次训练耗时约为 SimpleCNN 的 {sec["R01"] / J(ROOT / "experiments" / "simplecnn" / "S00.json")["total_train_seconds"]:.0f} 倍。

### 最佳配置在测试集上的每类表现

![测试集混淆矩阵（种子 0）](../../figures/resnet18_confusion.png)

![测试集每类 recall](../../figures/resnet18_per_class_recall.png)

最佳配置 {best} 在三个种子之间 recall 相差 0.2 以上的类别（测试 recall，种子 0/1/2）：{ust}。这些类别在不同种子之间的 recall 差异很大，图中误差条最大的就是它们；这里只按 recall 数字描述，没有逐张核对误判的原因。

## 6. 复现

```bash
source ~/envs/ai-traffic/bin/activate
python -m traffic.training.train --model resnet18 --exp-id R01_s0 --stem cifar --optimizer adam --lr 1e-3 --seed 0
python -m traffic.training.run_experiments --model resnet18 # 7 个配置 x 种子 0/1/2，已有结果自动跳过
# 选最佳配置并写 selection.json 之后：
python -m traffic.evaluation.evaluate --model resnet18 --exp-id R01_s0      # 每个（实验，种子）至多一次
python -m traffic.reporting.results --model resnet18 && python -m traffic.reporting.figures --model resnet18
```

## 7. 局限

- 每个配置只有 3 个种子，标准差本身估计得很粗，差距在标准差以内的配置无法区分优劣。
- 输入缩放到 32×32 且不保持宽高比。
- 个别类别（例如上面列出的）recall 在种子之间差异很大，每类 recall 的稳定性比整体 accuracy 差。
"""
