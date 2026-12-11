"""docs/dataset.md: dataset size, split and per-class counts (all numbers computed from the cache)."""
import glob  # noqa: F401
import json  # noqa: F401
import statistics as st  # noqa: F401
from pathlib import Path  # noqa: F401

import numpy as np  # noqa: F401
import pandas as pd  # noqa: F401

from traffic.config import CACHE_DIR, ROOT  # noqa: E402,F401
from traffic.data.dataset import load_test_labels  # noqa: E402
from traffic.inference.classes import CLASSES  # noqa: E402,F401
from traffic.models import build_model, count_params  # noqa: E402,F401
from traffic.reporting.doc_registry import model_doc  # noqa: E402,F401
from traffic.reporting.results import N_TEST, N_VAL, load, md_table, test_section  # noqa: E402,F401
from traffic.reporting.util import J  # noqa: E402,F401
from traffic.training.protocol import load_protocol  # noqa: E402,F401

proto = load_protocol()


def render():
    z = np.load(CACHE_DIR / "gtsrb32.npz")
    sp = pd.read_csv(ROOT / "experiments" / "split.csv")
    y, yt = sp.ClassId.to_numpy(), load_test_labels()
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

German Traffic Sign Recognition Benchmark，43 类德国交通标志，位置 `dataset/GTSRB/`（只读，未做任何修改）。本文的数字由 `python -m traffic.reporting.docs` 从 `experiments/split.csv`、`Train.csv`、`Test.csv` 和缓存计算得到。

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
