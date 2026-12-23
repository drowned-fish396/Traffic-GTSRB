# GTSRB 交通标志识别

在 GTSRB（德国交通标志，43 类）上从头训练并对比三个卷积网络，并提供命令行和网页两种预测方式。

当前源码已迁移到 PaddlePaddle，保留原有的模型结构、训练流程和实验配置。仓库现有的实验指标、训练时长、`.pt` 权重及 ONNX 模型来自此前的 PyTorch 实验。PaddlePaddle 版本尚未重新训练，也没有生成新的 `.pdparams` 权重。现场演示仍使用已有 ONNX 模型。

[答辩电脑安装指南](#答辩电脑安装指南) · [六人答辩手册](docs/defense/README.md) · [离线报告（本地浏览器打开）](docs/defense/index.html) · [实验 Excel](docs/defense/GTSRB.xlsx) · [分段讲稿](docs/defense/script.md)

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

## 答辩电脑安装指南

**只做现场预测，准备 64 位 Python 3.11 和浏览器即可。** 推理使用 ONNX Runtime 和 CPU，无需 GPU、CUDA、PaddlePaddle、训练集或重新训练。查看现成的 Excel 用 Excel 或 WPS 即可。

### 1. 提前把项目放到答辩电脑

1. 将完整项目复制到答辩电脑并解压，或从包含答辩材料的版本克隆。保留 `models/` 下的三个 `.onnx` 文件及配套 JSON、`src/`、`demo/` 和整个 `docs/`。不要复制别人电脑上的 `.venv`，在目标电脑上重新创建。
2. 安装 [Python 3.11](https://www.python.org/downloads/)。Windows 安装时保留 Python Launcher，并勾选将 Python 加入 PATH 的选项。Linux 若提示缺少 venv，先安装发行版对应的 Python 3.11 venv 包。
3. 在解压后的项目根目录打开终端，确认能看到 `pyproject.toml`。Windows 可在文件夹空白处右键选择“在终端中打开”。**首次安装需要联网**，请在答辩前完成。以下命令按系统选一组，逐行执行，无需激活环境。

### 2. 安装并测试一张图片

**Windows（PowerShell 或 CMD）**

```powershell
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m traffic predict demo/14_41.png --model all
```

**macOS / Linux**

```bash
python3.11 --version
python3.11 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m pip check
.venv/bin/python -m traffic predict demo/14_41.png --model all
```

安装命令末尾的 `.` 表示当前项目。看到 `No broken requirements found.`，且三个模型的 `#1` 都是 `class 41 解除禁止超车`，就通过了单图自检。可将图片路径替换为任意本地图片，路径含空格时加双引号。

### 3. 答辩当天启动网页

在同一个项目根目录打开终端，**当天只需执行对应系统的这一条命令**。安装完成后可断网运行。

**Windows**

```powershell
.\.venv\Scripts\python.exe -m traffic web
```

**macOS / Linux**

```bash
.venv/bin/python -m traffic web
```

看到“演示已就绪”后，保持终端运行，在浏览器打开 <http://127.0.0.1:8000/>。另开标签页打开本地 [答辩报告](docs/defense/index.html)，第 06 节可直接跳转到识别程序。提前断网试传一张图片，确认能出结果。答辩结束回到终端按 Ctrl+C 停止服务。

1. 选择图片（JPG、PNG、WebP，最大 10 MB），直接 Ctrl+V 粘贴，或点击 4 张测试示例之一。
2. 点击"开始识别"。
3. 结果表给出三个模型各自的首选类别和置信度；展开"第 2、3 名"看候选；页面下方可对照 43 类标志。

顶部导航可查看数据集划分与类别分布、三个网络的结构与调参表、训练流程和线性/对数 Loss、最佳配置指标对比。训练曲线按最佳配置的三个种子逐轮取均值；结果页报告均值和样本标准差。

展示数据与图片已包含在 `src/traffic/demo/web/`，无需下载原始数据集或联网。更新实验及 `docs/model/` 汇总后，在具备训练依赖和完整数据集的环境运行 `python -m traffic.demo.build_report` 重新生成 `report.json` 和 `images/`。图鉴来自 GTSRB Meta，示例取自 Test 的 00001、00006、00009、00012，预处理使用训练集停车标志。

注意：
- 网页把整张图直接缩放到 32×32，不检测标志。上传前先裁出以标志为主体的图。
- 模型对任何输入都会在 43 类里给出一个答案，包括不是交通标志的图。置信度高不代表这是 GTSRB 里的标志。
- 服务只监听本机（127.0.0.1）。请在运行程序的电脑上打开网页。

### 常见问题

| 现象 | 处理方法 |
|---|---|
| Windows 找不到 `py` | 重新打开终端，执行 `python --version`。如果显示 3.11.x，可用 `python` 替换上面的 `py -3.11` |
| 找不到 `pyproject.toml` 或图片 | 确认终端位于项目根目录，避免停在外层解压目录或 `docs/` 中 |
| 安装时报 `No matching distribution found` | 核对 Python 版本、系统架构和网络。使用 64 位 Python 3.11，在虚拟环境内先执行 `-m pip install --upgrade pip`（前面加对应系统的虚拟环境 Python 路径），再重试安装 |
| Windows 加载 ONNX Runtime 时提示 DLL 缺失 | 安装 [Microsoft Visual C++ x64 运行库](https://aka.ms/vs/17/release/vc_redist.x64.exe)，重开终端再自检 |
| 网页打不开或 8000 端口被占用 | 检查服务终端是否仍在运行。若已有本项目服务，直接打开本机地址。现场可用第 2 步最后一条命令替换图片路径完成预测 |

### 其他推理用法

已有激活环境时，`traffic` 与 `python -m traffic` 等价。省略 `--model` 使用 `models/manifest.json` 指定的默认模型。`--backend paddle` 需要安装 PaddlePaddle，并提供对应的 `models/<模型>.pdparams` 权重。命令行对 `dataset/GTSRB/` 下 CSV 中列出的图片按标注裁剪，外部图片取整张图，也可以用 `--roi X1 Y1 X2 Y2` 指定范围（含右下角）。

## 实验环境与目录

历史实验环境见 [环境记录](docs/environment.md)。PaddlePaddle 源码的 CPU 依赖可按以下方式安装。GPU 版本按飞桨官方安装指南选择与设备和 CUDA 匹配的 `paddlepaddle-gpu`。

```bash
python -m pip install paddlepaddle
python -m pip install -e ".[train,report,export,test]"
pytest                 # CPU、模拟数据，已有 .pdparams 时检查权重
ruff check .
```

| 位置 | 用途 |
|---|---|
| `configs/protocol.yaml` | 冻结协议，与 `experiments/split.csv` 一起由 `experiments/frozen_hashes.txt` 校验 |
| `configs/models/` | 每个模型的实验矩阵，配置项覆盖 defaults |
| `experiments/<模型>/` | 训练结果、单模型选优、正式测试结果 |
| `experiments/selection.json` | 跨模型选优，交付权重由验证结果决定 |
| `models/` | 已交付的历史 `.pt`、`.onnx`、元数据、清单与 `onnx_check.json`。新 PaddlePaddle 模型使用 `.pdparams` |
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

PaddlePaddle 的新实验使用新的 `--exp-id`；批量复跑可在 `configs/models/` 中修改实验 ID。原有编号对应的训练记录仍会被识别为已完成的历史实验。新训练记录注明 `framework: paddlepaddle`。

## 增加一个网络

例如，新增 `src/traffic/models/tinycnn.py`，输入为 RGB 32×32，返回 43 个 logits。`Param` 的名称和类型要与工厂参数一致。

```python
from paddle import nn
from traffic.gtsrb import IMAGE_CHANNELS, NUM_CLASSES
from traffic.models import Param, register_model

@register_model("tinycnn", "TinyCNN", params=[Param("width", int, 32)])
def tinycnn(width=32):
    return nn.Sequential(
        nn.Conv2D(IMAGE_CHANNELS, width, 3), nn.ReLU(),
        nn.AdaptiveAvgPool2D(1), nn.Flatten(), nn.Linear(width, NUM_CLASSES),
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
traffic package  # 验证选定的 .pdparams 检查点后更新 models/，旧 ONNX 验证失效
traffic export   # 使用 PaddlePaddle 与 paddle2onnx 导出并在完整验证集核对
traffic demo     # 需缓存，生成测试样例与外部图片并排预测图，不写测试指标
```

打包、导出需要新训练的 PaddlePaddle 检查点。请确认 `models/onnx_check.json` 通过后再提交交付文件。已有 ONNX 模型可直接使用，不必重新打包。新机器没有训练检查点时，只有与选定实验 ID 一致的已交付 PaddlePaddle 权重可作为回退。

## 局限

- 输入直接缩放到 32×32，不保持宽高比，约一半的训练图是放大得到的。
- 外部照片只有十几张，标签没有独立核对，结果只作定性参考。
- SimpleCNN 的调参配置（除最佳配置外）只有一个种子，三个模型的调参严谨度不同。

## 文档

[数据集](docs/dataset.md) · [SimpleCNN](docs/model/simplecnn/README.md) · [ResNet18](docs/model/resnet18/README.md) · [VGG11-BN](docs/model/vgg11bn/README.md) · [模型对比](docs/comparison.md) · [外部照片](docs/demo_results.md)
