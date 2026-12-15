# GTSRB 交通标志识别

在 GTSRB（德国交通标志，43 类）上从头训练并对比三个卷积网络，并提供命令行和网页两种预测方式。

## 做了什么

- 按"类别 + 轨迹"划分训练集和验证集（同一轨迹的帧不跨集），预处理和训练协议冻结后不再改动。
- 训练 SimpleCNN、ResNet18、VGG11-BN，共 25 个配置、53 次训练。覆盖优化器、学习率、激活函数、宽度、层数和首层。ResNet18 和 VGG11-BN 的每个配置跑 3 个种子，SimpleCNN 只有最佳配置跑 3 个种子。
- 配置只用验证集选，选定后才评估测试集。
- 三个模型导出为 ONNX，核对与 PyTorch 输出一致，可脱离 PyTorch 运行。

## 结果

测试集 12630 张，最佳配置 3 个种子的均值 ± 标准差：

| 模型 | 最佳配置 | 参数量 | 测试 accuracy |
|---|---|---|---|
| SimpleCNN | S00（Adam，1e-3） | 0.63M | 98.87% ± 0.20 |
| ResNet18 | R01（改造首层，Adam，1e-3） | 11.2M | 99.04% ± 0.22 |
| VGG11-BN | V04（SGD，0.05） | 9.4M | 98.61% ± 0.15 |

三者的差距与标准差同量级，不能据此排名。默认模型 ResNet18 是按验证集规则选出的。完整表格和取舍分析见 [`docs/comparison.md`](docs/comparison.md)。

## 快速开始：使用已交付模型

在仓库根目录用 Python 3.10 创建环境（已有环境可跳过第一行）。使用可编辑安装，因为配置、数据和权重位于源码仓库内。无需下载训练集即可对外部图片预测。

```bash
uv venv ~/envs/ai-traffic --python 3.10
source ~/envs/ai-traffic/bin/activate
uv pip install -e .
traffic --help
traffic predict demo/14_41.png --model all
```

`python -m traffic` 与 `traffic` 等价。默认使用 ONNX Runtime CPU；`--backend torch` 要另装 PyTorch 和 torchvision。省略 `--model` 时加载 `models/manifest.json` 指定的默认模型。

对 `dataset/GTSRB/` 下 CSV 中列出的图片会按标注裁剪；外部图片取整张图，可以用 `--roi X1 Y1 X2 Y2` 指定范围（含右下角）。

## 用网页验收任意图片

在项目根目录运行（先激活环境）：

```bash
source ~/envs/ai-traffic/bin/activate
traffic web
```

看到"演示已就绪"后，在浏览器打开 <http://127.0.0.1:8000>。按 Ctrl+C 停止。

1. 选择图片（JPG、PNG、WebP，最大 10 MB），或直接 Ctrl+V 粘贴。
2. 点击"开始识别"。
3. 结果表给出三个模型各自的首选类别和置信度；展开"第 2、3 名"看候选；页面下方可对照 43 类标志（图鉴缩略图需要本地 `dataset/GTSRB/Meta/`）。

注意：
- 网页把整张图直接缩放到 32×32，不检测标志。上传前先裁出以标志为主体的图。
- 模型对任何输入都会在 43 类里给出一个答案，包括不是交通标志的图。置信度高不代表这是 GTSRB 里的标志。
- 服务只监听本机（127.0.0.1）。WSL2 里通常可以从 Windows 浏览器访问，本项目没有在其他环境验证。

## 实验环境与目录

按 [环境记录](docs/environment.md) 安装适合本机的 PyTorch 和 torchvision，再安装完整依赖：

```bash
uv pip install -e ".[train,report,export,test]"
pytest                 # CPU、模拟数据和仓库自带权重，不要求原始数据集
ruff check .
```

| 位置 | 用途 |
|---|---|
| `configs/protocol.yaml` | 冻结协议，与 `experiments/split.csv` 一起由 `experiments/frozen_hashes.txt` 校验 |
| `configs/models/` | 每个模型的实验矩阵，配置项覆盖 defaults |
| `experiments/<模型>/` | 训练结果、单模型选优、正式测试结果 |
| `experiments/selection.json` | 跨模型选优，交付权重由验证结果决定 |
| `models/` | Git 跟踪的最终 `.pt`、`.onnx`、元数据、清单与 `onnx_check.json` |
| `docs/` | 数据集、模型和对比报告；历史分析与自动生成文件分开 |
| `src/traffic/` | `models` 定义网络，`experiments` 调度选优，`data`、`training`、`evaluation` 处理数据与训练评估，`reporting` 出报告，`inference`、`deployment`、`demo` 负责预测、交付和展示 |

将 GTSRB 原始数据放在 `dataset/GTSRB/`（包含 `Train.csv`、`Test.csv`、`Train/`、`Test/`）。缓存查找顺序：`AI_TRAFFIC_CACHE` → 本机 `configs/paths.yaml` 的 `cache_dir` → `~/ai-traffic-cache`。数据缓存和 `ckpt/` 不入 Git。新训练记录用缓存相对路径；旧记录可按模型和 ID 在新缓存下定位。

```bash
traffic prepare                        # 首次生成缓存；已有缓存不必重复运行
pytest -m data                         # 需要真实数据与缓存
traffic report --dataset               # 更新数据集文档
traffic train --model resnet18 --smoke # 临时训练 1 轮，最多 256 张样本
traffic run --model resnet18 --dry-run # 检查配置与已有结果，不训练、不写报告
```

## 增加一个网络

例如，新增 `src/traffic/models/tinycnn.py`，输入为 RGB 32×32，返回 43 个 logits。`Param` 的名称和类型要与工厂参数一致。

```python
from torch import nn
from traffic.gtsrb import IMAGE_CHANNELS, NUM_CLASSES
from traffic.models import Param, register_model

@register_model("tinycnn", "TinyCNN", params=[Param("width", int, 32)])
def tinycnn(width=32):
    return nn.Sequential(
        nn.Conv2d(IMAGE_CHANNELS, width, 3), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(width, NUM_CLASSES),
    )
```

新增 `configs/models/tinycnn.yaml`：

```yaml
model: tinycnn
seeds: [0, 1, 2]
defaults: {optimizer: adam, lr: 0.001, width: 32}
experiments:
  T00: {}
  T01: {width: 64}
  T02: {optimizer: adamw, lr: 0.0003}
```

新模型省略 `seeds` 时默认 `[0, 1, 2]`。每个配置按种子展开，例如 `T00_s0`。SimpleCNN 单独保留历史编号、种子 0 调参与 F1/F2 补跑规则。

```bash
traffic train --model tinycnn --smoke
traffic train --model tinycnn --exp-id T00_s0     # 单次训练，使用该 ID 对应的配置
traffic run --model tinycnn --only T01_s0 T01_s1 # 只执行部分实验
traffic run --model tinycnn                       # 补齐矩阵、选优、生成 validation/ 报告
traffic select --model tinycnn                    # 可选：单独重算验证排名
traffic evaluate --model tinycnn                  # 显式测试最佳配置的每个种子
traffic report --model tinycnn                    # 读已有结果，不触发测试
traffic compare                                   # 跨模型选优并生成对比报告
```

- 同一模型内 ID 唯一。单次训练拒绝覆盖，批量训练跳过配置相同的记录，配置冲突时报错。修改网络源码后需自行换 ID；未列入矩阵的单次实验不参与排名。
- 所需种子缺失则不选优；任一种子发散则排除该配置。按验证 accuracy 均值降序、参数量升序、配置 ID 升序选优。交付种子看验证 accuracy，并列取较小种子。跨模型在最高均值 0.1 个百分点范围内优先参数更少者。
- 正式测试按模型、实验 ID 和种子在 `experiments/test_log.jsonl` 去重，请勿并行启动相同评估。原 42 次测试记录保留，不重跑。
- `docs/model/<模型>/analysis.md` 可手写架构改动、设计原因和实验结论；自动报告只链接此文件，不改写它。网络结构表统计实际注册子模块，不推断函数式操作或论文定义的网络深度。

## 交付与演示

```bash
traffic package  # 在 CPU 验证选定的检查点后更新 models/，旧 ONNX 验证失效
traffic export   # 需要网络支持 ONNX；用完整验证集检查后才能重新启用 ONNX 推理
traffic demo     # 需缓存，生成测试样例与外部图片并排预测图，不写测试指标
```

打包、导出不会自动提交。请确认 `models/onnx_check.json` 通过后再提交交付文件。已有模型可直接使用，不必重新打包。新机器没有训练检查点时，只有与选定实验 ID 一致的已交付权重可作为回退。

## 局限

- 输入直接缩放到 32×32，不保持宽高比，约一半的训练图是放大得到的。
- 外部照片只有十几张，标签没有独立核对，结果只作定性参考。
- SimpleCNN 的调参配置（除最佳配置外）只有一个种子，三个模型的调参严谨度不同。

## 文档

[数据集](docs/dataset.md) · [SimpleCNN](docs/model/simplecnn/README.md) · [ResNet18](docs/model/resnet18/README.md) · [VGG11-BN](docs/model/vgg11bn/README.md) · [模型对比](docs/comparison.md) · [外部照片](docs/demo_results.md)
