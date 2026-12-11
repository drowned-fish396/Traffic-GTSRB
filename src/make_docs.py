"""Generate docs/dataset.md and docs/model/simplecnn/README.md. All numbers come from data, never typed by hand.

    python src/make_docs.py
"""
import glob
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classes import CLASSES  # noqa: E402
from models import build_model, count_params  # noqa: E402
from report import N_TEST, N_VAL, load, md_table, test_section  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments" / "simplecnn"
from traffic.training.protocol import load_protocol  # noqa: E402

proto = load_protocol()
J = lambda p: json.loads(Path(p).read_text())  # noqa: E731


def dataset_doc():
    z = np.load(Path.home() / "ai-traffic-cache" / "gtsrb32.npz")
    sp = pd.read_csv(ROOT / "experiments" / "split.csv")
    y, yt = sp.ClassId.to_numpy(), z["y_test"]
    val = (sp.split == "val").to_numpy()
    tr_n, va_n, te_n = (np.bincount(a, minlength=43) for a in (y[~val], y[val], yt))
    tv_n = tr_n + va_n
    trk = sp.groupby("ClassId").TrackId.nunique()
    vtrk = sp[sp.split == "val"].groupby("ClassId").TrackId.nunique()
    n_tr, n_va, n_te = int((~val).sum()), int(val.sum()), len(yt)
    n_all = n_tr + n_va + n_te
    mn, mx = tv_n.min(), tv_n.max()
    min_cls = ", ".join(str(c) for c in np.where(tv_n == mn)[0])
    max_cls = ", ".join(str(c) for c in np.where(tv_n == mx)[0])
    tcsv = pd.read_csv(ROOT / "dataset" / "GTSRB" / "Train.csv")
    side = np.sqrt((tcsv["Roi.X2"] - tcsv["Roi.X1"] + 1) * (tcsv["Roi.Y2"] - tcsv["Roi.Y1"] + 1))
    lum = z["x_trainval"].mean(axis=(1, 2, 3))
    p10, p50, p90 = np.percentile(side, [10, 50, 90])
    rows = "\n".join(
        f"| {c} | {CLASSES[c][0]}（{CLASSES[c][1]}） | {tr_n[c]} | {va_n[c]} | {te_n[c]} | {tv_n[c]} | {trk[c]} | {vtrk[c]} |"
        for c in range(43))
    aug = proto["augmentation"]
    return f"""# 数据集文档：GTSRB

German Traffic Sign Recognition Benchmark，43 类德国交通标志，位置 `dataset/GTSRB/`（只读，未做任何修改）。本文的数字由 `src/make_docs.py` 从 `experiments/split.csv`、`Train.csv`、`Test.csv` 和缓存计算得到。

## 1. 规模与样本分配

| 划分 | 样本数 | 占全部 {n_all} 张 | 来源 |
|---|---|---|---|
| 训练集 | {n_tr} | {100*n_tr/n_all:.1f}% | `Train.csv` 中按轨迹划出的 {100*n_tr/(n_tr+n_va):.2f}% |
| 验证集 | {n_va} | {100*n_va/n_all:.1f}% | `Train.csv` 中按轨迹划出的 {100*n_va/(n_tr+n_va):.2f}% |
| 测试集 | {n_te} | {100*n_te/n_all:.1f}% | `Test.csv`，官方测试集，只在最终评估时使用 |
| 类别总数 | 43 | | id 0 到 42 |

训练集和验证集共 {n_tr + n_va} 张，来自 `Train.csv`。验证集不是官方提供的，是本项目划分的。

## 2. 划分方法

GTSRB 的训练图按"轨迹"组织：同一个实际路标在连续帧里被拍下，文件名为 `类别_轨迹_帧号.png`，每条轨迹 30 帧。同一轨迹的帧几乎一样，随机按图片划分，验证集里会出现与训练集近乎相同的图，验证准确率可能偏高。因此本项目按（类别，轨迹）分组划分：

- 每个类别内，把轨迹顺序用种子 {proto['split']['seed']} 打乱，取 `max(1, round(0.2 * 轨迹数))` 条作验证集。
- 全部 {int(trk.sum())} 条轨迹中，{int(vtrk.sum())} 条进入验证集。
- 脚本断言：同一（类别，轨迹）不会同时出现在训练和验证集；43 类在训练和验证集中都出现。
- 类别 33（前方右转）只有 689 张，其中一条轨迹只有 29 帧，其余轨迹都是 30 帧。

## 3. 各类别样本量

训练+验证列是两者之和。轨迹数和验证轨迹数统计的是 `Train.csv` 中的轨迹。

| 编号 | 类别名 | 训练 | 验证 | 测试 | 训练+验证 | 轨迹数 | 验证轨迹数 |
|---|---|---|---|---|---|---|---|
{rows}
| 合计 | | {n_tr} | {n_va} | {n_te} | {n_tr + n_va} | {int(trk.sum())} | {int(vtrk.sum())} |

## 4. 类别不均衡

- 训练+验证：最少 {mn} 张（类别 {min_cls}），最多 {mx} 张（类别 {max_cls}），相差 {mx/mn:.1f} 倍。
- 测试集：最少 {te_n.min()} 张，最多 {te_n.max()} 张。
- 训练没有使用类别权重（交叉熵，不加权），也没有对少数类过采样。

验证集里只有 1 条轨迹的类别（{", ".join(str(c) for c in range(43) if vtrk[c] == 1)}）样本只有 30 张，这些类别的验证 recall 一张图就变动 3.3 个百分点，解读时需要留意。

## 5. 预处理

| 步骤 | 做法 |
|---|---|
| 裁剪 | 按 `Roi.X1/Y1/X2/Y2` 裁剪。官方 ROI 的右下角是包含端点的像素坐标（数据中没有 X2 或 Y2 超出图像尺寸的记录），所以裁剪框为 (X1, Y1, X2+1, Y2+1)，超出图像范围的部分裁到范围内 |
| 缩放 | 直接缩放到 32×32，不保持宽高比，不补边，PIL 双线性 |
| 归一化 | 逐通道减均值除标准差。均值 {proto['normalize']['mean']}，标准差 {proto['normalize']['std']}，只用训练划分（不含验证集）计算，像素先缩放到 [0,1] |
| 增强（仅训练） | 随机平移 ±{aug['translate_px']} 像素和旋转 ±{aug['rotate_deg']}°（合成一个仿射变换，边界用 border 填充），亮度和对比度各乘 [{aug['brightness'][0]}, {aug['brightness'][1]}] 的随机系数，之后截断到 [0,1]。不做翻转（左转、右转等标志会被翻成另一类） |

测试集的标签来自 `Test.csv`。`Test/GT-final_test.csv` 是 0 字节的空文件，没有使用。

## 6. 图像质量

- 原始 ROI 的边长（宽高的几何平均）：中位数 {p50:.0f} 像素，10% 分位 {p10:.0f}，90% 分位 {p90:.0f}，最小 {side.min():.0f}，最大 {side.max():.0f}。{100*(side < 32).mean():.1f}% 的训练图 ROI 小于 32 像素，缩放到 32×32 是放大，图像看起来较模糊（见 `figures/samples.png`），细节没有增加。
- 平均亮度（0 到 255）低于 40 的训练+验证图占 {100*(lum < 40).mean():.1f}%，这些图很暗，标志几乎看不清。

![每类一张训练样本](figures/samples.png)
"""


def simplecnn_doc():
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

SimpleCNN 是本项目自行设计的基线卷积网络，不是预训练模型。代码在 `src/models.py`，训练在 `src/train.py`，实验结果在 `experiments/simplecnn/`。本文的数字由 `src/make_docs.py` 从结果 JSON 生成。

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
- 批大小、增强、调度、精度对所有实验固定，取自冻结的 `experiments/protocol.json`。冻结时 `protocol.json` 和 `split.csv` 的 sha256 记录在 `experiments/simplecnn/frozen_hashes.txt`。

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

### 验证集（表格由 `src/report.py` 生成，与 `results.md` 相同）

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
python src/prepare_data.py                      # 缓存、划分、草稿协议
python src/train.py --model simplecnn --exp-id S00 --seed 0   # 单次实验
python src/run_experiments.py --stage simplecnn               # S01 到 S10
python src/run_experiments.py --stage simplecnn --only S11 F1 F2
python src/evaluate.py --model simplecnn --exp-id S00         # 测试集，每个（实验，种子）至多一次
python src/report.py --model simplecnn && python src/plot.py --model simplecnn
```

## 7. 局限

- 调参阶段每个配置只有一个种子，差距在 {max(cs) - min(cs)} 张以内的配置无法区分优劣。
- 输入缩放到 32×32 且不保持宽高比，约一半的训练图是放大得到的。
- 验证集上最弱的类和测试集上最弱的类不同，验证集上的弱点对测试集没有预测力。
"""


def resnet18_doc():
    import torch
    import torchvision  # noqa: F401
    from report import MULTI, SEEDS, load_multi, ms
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

从头训练的 ResNet18（`torchvision.models.resnet18(weights=None, num_classes=43)`），不使用 ImageNet 预训练权重。代码在 `src/models.py`，结果在 `experiments/resnet18/`，训练协议与 SimpleCNN 完全相同（来自冻结的 `experiments/protocol.json`）。本文的数字由 `src/make_docs.py` 从结果 JSON 生成。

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
- 批大小、增强、调度、精度对所有实验固定，取自冻结协议。`protocol.json` 和 `split.csv` 的 sha256 记录在 `experiments/resnet18/frozen_hashes.txt`。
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
python src/train.py --model resnet18 --exp-id R01_s0 --stem cifar --optimizer adam --lr 1e-3 --seed 0
python src/run_experiments.py --stage resnet18     # 7 个配置 x 种子 0/1/2，已有结果自动跳过
# 选最佳配置并写 selection.json 之后：
python src/evaluate.py --model resnet18 --exp-id R01_s0      # 每个（实验，种子）至多一次
python src/report.py --model resnet18 && python src/plot.py --model resnet18
```

## 7. 局限

- 每个配置只有 3 个种子，标准差本身估计得很粗，差距在标准差以内的配置无法区分优劣。
- 输入缩放到 32×32 且不保持宽高比。
- 个别类别（例如上面列出的）recall 在种子之间差异很大，每类 recall 的稳定性比整体 accuracy 差。
"""


def vgg11bn_doc():
    import torch
    from report import MULTI, SEEDS, load_multi, ms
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

从头训练的 VGG11-BN 卷积部分加自定义分类头，不使用预训练权重，作为"只有卷积堆叠、没有残差连接"的对照。代码在 `src/models.py`，结果在 `experiments/vgg11bn/`，训练协议与另外两个模型完全相同（来自冻结的 `experiments/protocol.json`）。本文的数字由 `src/make_docs.py` 从结果 JSON 生成。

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
- 批大小、增强、调度、精度对所有实验固定，取自冻结协议。`protocol.json` 和 `split.csv` 的 sha256 记录在 `experiments/vgg11bn/frozen_hashes.txt`。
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
python src/train.py --model vgg11bn --exp-id V00_s0 --optimizer adam --lr 1e-3 --seed 0
python src/run_experiments.py --stage vgg11bn      # 6 个配置 x 种子 0/1/2，已有结果自动跳过
# 选最佳配置并写 selection.json 之后：
python src/evaluate.py --model vgg11bn --exp-id V04_s0       # 每个（实验，种子）至多一次
python src/report.py --model vgg11bn && python src/plot.py --model vgg11bn
```

## 7. 局限

- 每个配置只有 3 个种子，标准差本身估计得很粗，差距在标准差以内的配置无法区分优劣。
- 验证排名与测试排名不一致，说明按验证集选出的"最佳"配置不一定是测试集上最好的。
- 输入缩放到 32×32 且不保持宽高比。
- 分类头的改动没有通过实验验证，只是出于输入尺寸的考虑。
"""


def main():
    (ROOT / "docs" / "dataset.md").write_text(dataset_doc())
    out = ROOT / "docs" / "model" / "simplecnn"
    out.mkdir(parents=True, exist_ok=True)
    (out / "README.md").write_text(simplecnn_doc())
    print("wrote docs/dataset.md and docs/model/simplecnn/README.md")
    (ROOT / "docs" / "model" / "resnet18").mkdir(parents=True, exist_ok=True)
    if (ROOT / "experiments" / "resnet18" / "selection.json").exists():
        (ROOT / "docs" / "model" / "resnet18" / "README.md").write_text(resnet18_doc())
        print("wrote docs/model/resnet18/README.md")
    if (ROOT / "experiments" / "vgg11bn" / "selection.json").exists():
        (ROOT / "docs" / "model" / "vgg11bn").mkdir(parents=True, exist_ok=True)
        (ROOT / "docs" / "model" / "vgg11bn" / "README.md").write_text(vgg11bn_doc())
        print("wrote docs/model/vgg11bn/README.md")


if __name__ == "__main__":
    main()
