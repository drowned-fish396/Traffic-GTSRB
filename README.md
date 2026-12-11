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

## 快速开始

需要 Python 3.10。先建虚拟环境，装 PyTorch，再装其余依赖：

```bash
uv venv ~/envs/ai-traffic --python 3.10
source ~/envs/ai-traffic/bin/activate
uv pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install -r requirements.txt
python src/predict.py demo/14_41.png --model all
```

PyTorch 的 CUDA 版本、国内镜像的装法见 [`docs/environment.md`](docs/environment.md)。之后每次打开新终端，下面的命令都要先 `source ~/envs/ai-traffic/bin/activate`。没有 `uv` 时可以用 `python3 -m venv` 加 `pip install`，参数相同。

不写 `--model` 时用默认模型；`--backend onnx` 只需要 numpy、pillow、onnxruntime。`dataset/GTSRB/` 内的图片会自动按标注裁剪；其他图片取整张图，需先裁出标志，或用 `--roi X1 Y1 X2 Y2` 指定。

## 用网页验收任意图片

在项目根目录运行（先激活环境）：

```bash
source ~/envs/ai-traffic/bin/activate
python src/web_demo.py
```

看到"演示已就绪"后，在浏览器打开 <http://127.0.0.1:8000>。按 Ctrl+C 停止。

1. 选择图片（JPG、PNG、WebP，最大 10 MB），或直接 Ctrl+V 粘贴。
2. 点击"开始识别"。
3. 结果表给出三个模型各自的首选类别和置信度；展开"第 2、3 名"看候选；页面下方有 43 类标志图鉴，可以对照。

注意：
- 网页把整张图直接缩放到 32×32，不检测标志。上传前先裁出以标志为主体的图。
- 模型对任何输入都会在 43 类里给出一个答案，包括不是交通标志的图。置信度高不代表这是 GTSRB 里的标志。
- 服务只监听本机（127.0.0.1）。WSL2 里通常可以从 Windows 浏览器访问，本项目没有在其他环境验证。

## 目录

| 路径 | 内容 |
|---|---|
| `src/` | 数据准备、模型、训练、评估、报告、预测和网页服务 |
| `experiments/` | 冻结的协议和划分、全部训练和测试结果、选择记录 |
| `models/` | 三个模型的权重（`.pt`）、ONNX 和元数据 |
| `docs/` | 数据集文档、三个模型的文档、对比文档、图表、各阶段 spec |
| `demo/` | 外部照片，文件名为 `序号_类别.png`，标签在 `labels.csv`（人工目视判断） |

## 复现

数据缓存写到 `~/ai-traffic-cache`，需要 GPU 训练。先激活环境（`source ~/envs/ai-traffic/bin/activate`）。

```bash
python src/prepare_data.py                          # 缓存、划分、草稿协议
python src/run_experiments.py --stage simplecnn     # 也可换成 resnet18、vgg11bn
python src/evaluate.py --model resnet18 --exp-id R01_s0   # 每个（实验，种子）至多评估一次
python src/report.py --model resnet18 && python src/plot.py --model resnet18
python src/compare.py && python src/package_models.py && python src/export_onnx.py
```

各步的细节和决定见 [`docs/specs/`](docs/specs/) 与各模型的 `docs/model/<模型>/README.md`。

## 后续方向

- **新增网络。** 现在每个模型是单独加的分支，没有通用注册表，新增网络需要在这些位置各加一项：`src/models.py`、`src/train.py`（配置分支）、`src/run_experiments.py`（实验矩阵）、`src/report.py`、`src/plot.py`、`src/make_docs.py`，以及写死了模型名的 `src/compare.py`、`src/package_models.py`、`src/export_onnx.py`、`src/predict.py`、`src/web_demo.py`、`src/demo_compare.py`。新增多个网络时，先把这些改成一个注册表更省事。
- **网页支持框选标志。** 现在网页不裁剪，背景多的图会影响结果。
- **更多外部照片，并独立核对标签。** 现有标签是人工目视判断。

## 局限

- 输入直接缩放到 32×32，不保持宽高比，约一半的训练图是放大得到的。
- 外部照片只有十几张，标签没有独立核对，结果只作定性参考。
- SimpleCNN 的调参配置（除最佳配置外）只有一个种子，三个模型的调参严谨度不同。

## 文档

[数据集](docs/dataset.md) · [SimpleCNN](docs/model/simplecnn/README.md) · [ResNet18](docs/model/resnet18/README.md) · [VGG11-BN](docs/model/vgg11bn/README.md) · [模型对比](docs/comparison.md) · [外部照片](docs/demo_results.md)
