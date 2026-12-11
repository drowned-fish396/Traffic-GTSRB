# Spec 01：共用基础设施 + SimpleCNN（基线）

本 spec 写给执行 agent。🧑 表示人工节点，agent 必须停下，等用户确认后再继续。
项目背景见 `/home/me/AI-Traffic/AGENTS.md`。本 spec 是系列中的第 1 份：01 SimpleCNN，02 ResNet18，03 VGG11-BN，04 汇总比较。

## 0. 工作方式

- 沙箱：agent 可写项目目录 `/home/me/AI-Traffic`（已从 `/d/AI-Traffic` 迁入 WSL）和 `/tmp`，看不到 GPU。写项目目录以外的 WSL home 目录（如 `~/envs`、`~/ai-traffic-cache`）需要向用户申请权限。
- GPU 训练命令由用户在 WSL 终端运行。agent 给出完整命令和预期输出，随后读取结果文件核对。agent 自己只在 CPU 上做冒烟测试。
- 遇到本 spec 没有规定的决策：停下来向用户提问，给出 2 到 3 个选项，每个选项写明取舍，推荐项放第一。
- 不执行任何 git 命令，也不初始化仓库。
- 数据集目录是 `dataset/GTSRB/`（已从 `dateset` 改名）。不得修改其中任何文件。

## 1. 目标与完成定义

目标：搭好全部共用部分（环境、数据、训练评估脚本、统一协议），训练并评估 SimpleCNN，写出数据集文档和 SimpleCNN 文档。

完成定义（全部满足才算完成）：
1. `experiments/protocol.json` 已冻结（见第 3 节）。
2. 12 次 SimpleCNN 实验（S00 到 S11）和最佳配置的 2 个额外种子（F1、F2）都有结果 JSON。
3. 最佳配置的 3 个种子都在测试集上评估过，各一次。
4. `docs/dataset.md`、`docs/model/simplecnn/README.md` 和第 7 节列出的图表已生成。
5. 第 8 节人工验收清单全部由用户勾选。

## 2. 硬规则

1. 协议冻结后，02、03 不得修改 `train.py` 的训练协议、数据划分和预处理。确需修改时必须先问用户，并重跑受影响的实验。
2. 只能用验证集选模型和选超参。测试集仅用于最终评估。
   - **修订（仅适用于 02、03，01 已按原规则完成，只评估了最佳配置的 3 个种子）**：测试集可以评估所有配置，但只用于报告。最佳配置必须在任何测试集评估之前，按 3 个种子的验证 accuracy 均值选定，并写入 `experiments/<模型>/selection.json`；之后才允许评估，评估后不得改选。`evaluate.py` 对 resnet18 和 vgg11bn 在 `selection.json` 不存在时拒绝运行。
3. 对同一个（实验 ID，种子）组合，测试集评估至多一次。`evaluate.py` 在 `experiments/test_log.jsonl` 里追加记录，发现已有记录就拒绝再次评估。评估后不得根据测试结果改配置。
4. 文档里的所有数字必须来自实验 JSON，由脚本生成表格后复制，不得手填或估算。
5. 图中文字用英文，避免 WSL 缺少中文字体。文档用中文，类别名写“中文名（英文名）”，代码注释用英文。

## 3. 冻结的协议（写入 `experiments/protocol.json`）

| 项 | 值 |
|---|---|
| 输入 | 按 `Roi.X1/Y1/X2/Y2` 裁剪，直接缩放到 32×32（不保持宽高比，不补边），PIL 双线性。ROI 越界时裁到图像范围内 |
| 归一化 | 逐通道均值和标准差，只用训练划分（不含验证集）计算，写入 protocol.json |
| 划分 | 按（类别，轨迹）分组，每类的轨迹打乱后取 `max(1, round(0.2*轨迹数))` 条作验证，split 种子 42。轨迹 ID 来自文件名 `类别_轨迹_帧号.png` |
| 增强（仅训练） | 平移 ±3 像素，旋转 ±10°，亮度和对比度各乘 [0.8, 1.2]。不翻转 |
| 损失 | 交叉熵，不加类别权重 |
| 批大小 | 128 |
| 学习率调度 | 余弦退火到 0，无 warmup |
| 精度 | AMP，优先 bf16（不需要 GradScaler） |
| 权重衰减 | Adam 0，AdamW 1e-2，SGD 5e-4（动量 0.9） |
| epoch 数 | 默认 30，由第 4 节 Step 5 的规则最终确定 |
| 选模 | 保存验证集准确率最高的 epoch 的权重，并列时取最早的 |
| 种子 | 调参实验用种子 0。最佳配置另训种子 1、2 |

## 4. 分步指导

### Step 1：环境（agent 配置，🧑 验证）
- 在 WSL home 下创建虚拟环境：`uv venv ~/envs/ai-traffic --python 3.10`，激活后安装 PyTorch 和 torchvision 的 CUDA 版。索引地址查 PyTorch 官方安装页，驱动支持 CUDA 13.1。
- 再安装 numpy、pandas、scikit-learn、matplotlib、pillow、tqdm。
- 依赖写入 `/home/me/AI-Traffic/requirements.txt`（不含 torch），torch 的安装命令和实际版本记录在 `docs/environment.md`。
- 🧑 用户在 WSL 终端运行：`python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"`。
- 验收：输出 `True` 和 RTX 4060。否则停下排查，不要继续。

### Step 2：数据缓存与划分（agent 写脚本，用户或 agent 运行）
- 脚本 `src/prepare_data.py`。输出：
  - `~/ai-traffic-cache/gtsrb32.npz`：uint8 数组，含训练全集、测试集、标签和分组信息。
  - `experiments/split.csv`：列为 `Path, ClassId, TrackId, split`，其中 split 取值 `train` 或 `val`。
- 脚本末尾自动断言并打印：
  - 训练加验证共 39209 张，测试 12630 张。
  - 同一（类别，轨迹）不会同时出现在训练和验证。
  - 43 类在训练和验证中都出现。
  - 除类 33（689 张）外，每条轨迹 30 帧。
  - 验证集占比应在 15% 到 22% 之间，并打印实际数字。
- 另外生成 `docs/figures/samples.png`：每类 1 张训练样本的网格图。
- 🧑 用户检查：断言全部通过；`samples.png` 里图像清晰、没有裁偏；对照 `dataset/GTSRB/Meta/*.png` 抽查 5 个类别名。

### Step 3：模型与训练脚本（agent）
- `src/models.py`：`build_model(name, **cfg)`。本阶段实现 `simplecnn`，结构见第 5 节。02、03 会在这里追加模型。
- `src/train.py` 命令行示例：
  `python src/train.py --model simplecnn --exp-id S00 --optimizer adam --lr 1e-3 --activation relu --width-mult 1.0 --blocks 3 --seed 0 --epochs 30`
  - 数据一次性放上 GPU，在 GPU 上做增强和取批，不用 DataLoader。
  - 输出 `experiments/simplecnn/<exp-id>.json`，内容：完整配置、参数量、每个 epoch 的（训练损失、训练准确率、验证损失、验证准确率、学习率、耗时秒数）、最佳 epoch、验证集的 accuracy、宏平均和加权平均的 precision、recall、F1、总训练秒数。
  - 最佳权重存到 `~/ai-traffic-cache/ckpt/<model>/<exp-id>.pt`。
- `src/run_experiments.py`：实验矩阵写在代码里，支持 `--stage simplecnn`、`--only S03`，已有结果 JSON 的实验自动跳过，可断点续跑。
- `src/evaluate.py`：加载权重，在测试集上输出 accuracy、宏平均和加权平均的 precision、recall、F1、每类 precision、recall、support 以及混淆矩阵，写入 `experiments/simplecnn/test_<exp-id>.json`，遵守硬规则 3。

### Step 4：冒烟测试（agent，CPU）
- 用训练集的 1000 张样本跑 1 个 epoch，确认：输出形状为 [N, 43]，损失下降，结果 JSON 字段齐全，断点续跑会跳过已完成实验。
- 打印 SimpleCNN 基线的参数量，与第 5 节的手算值核对。
- 验收：冒烟测试通过后才能进入 Step 5。冒烟产生的 JSON 要删除或放到 `/tmp`，不得留在 `experiments/`。

### Step 5：基线试跑并确定 epoch 数（🧑 在 GPU 上运行）
- 用户运行 S00，30 个 epoch。agent 给出命令。
- agent 读取 S00 的曲线，按规则判定：
  - 验证集最优 epoch 落在最后 5 个 epoch 内：epoch 数定为 30。
  - 否则（最优出现得更早，之后验证准确率下降）：epoch 数定为 20，用 20 epoch 重跑 S00，把 30 epoch 的结果改名为 `S00_trial30.json` 保留，并在文档里说明。
- 🧑 节点 N1：agent 展示 S00 曲线和判定结果，实测单个 epoch 耗时，以及 S01 到 S11 的总时间预估。用户确认后，agent 才冻结 `protocol.json`。

### Step 6：单因素实验 S01 到 S10（🧑 运行）
- 用户运行 `python src/run_experiments.py --stage simplecnn`（只跑 S01 到 S10）。
- 每次实验结束后 agent 不改任何配置。如果某次训练发散（损失为 NaN），照实记录，不重试。
- 验收：10 个结果 JSON 齐全，字段完整。

### Step 7：组合实验 S11（🧑 确认）
- agent 按下面的规则生成 S11 的配置：
  1. 对每个因素（学习率、优化器、激活函数、宽度、层数），在基线和该因素的各档中取验证准确率最高者，并列时取基线值。
  2. 学习率只在 Adam 下比较。如果优化器的最优值不是 Adam，则沿用该优化器实验 S 里的学习率，学习率这一因素不再单独取值。
- 🧑 节点 N2：agent 展示 S11 配置和推导过程，用户确认后再运行。

### Step 8：选出最佳配置，重训另外 2 个种子（🧑 运行）
- 最佳配置 = S00 到 S11 中验证准确率最高者，并列时取参数量更少者。
- 🧑 节点 N3：agent 展示验证准确率前 3 名的表，以及被选中的配置。用户确认后才能进入下一步。
- 用户运行最佳配置的种子 1、2（实验 ID 为 F1、F2）。

### Step 9：测试集评估（🧑 节点 N4）
- 🧑 用户确认：已选定配置，之后不再修改。
- 对最佳配置的 3 个种子（种子 0 用被选中的那个实验自己的权重，F1，F2）各运行一次 `evaluate.py`。
- 报告 3 个种子的均值和标准差。

### Step 10：图表与文档（agent）
- `src/report.py --model simplecnn`：生成 `docs/model/simplecnn/results.csv` 和 `results.md`，列为：实验 ID、优化器、学习率、权重衰减、激活函数、宽度倍数、卷积块数、参数量、最佳 epoch、验证 accuracy、验证宏平均 precision 和 recall、训练耗时。
- `src/plot.py --model simplecnn`：生成第 7 节的图。
- 写 `docs/dataset.md` 和 `docs/model/simplecnn/README.md`，内容见第 7 节。

### Step 11：验收（🧑）
用户按第 8 节清单逐项检查。通过后，agent 在第 10 节填写完成记录。

## 5. SimpleCNN 结构与实验清单

基线结构（S00）：

| 层 | 说明 |
|---|---|
| 卷积块 ×3 | 每块：Conv 3×3（padding 1，步长 1），BatchNorm，激活，MaxPool 2×2。通道 32、64、128，空间尺寸 32→16→8→4 |
| 展平 | 128×4×4 = 2048 |
| 全连接 1 | 2048 → 256，激活，Dropout 0.5 |
| 输出层 | 256 → 43，共 43 个神经元，Softmax 由损失函数内含 |

基线超参：Adam，学习率 1e-3，权重衰减 0，ReLU，宽度倍数 1.0，3 个卷积块。

基线参数量手算值：629,291（卷积 93,248 + BN 448 + FC1 524,544 + 输出层 11,051，BN 只计可训练参数）。代码输出与此不一致时先查原因，不要直接改手算值。

宽度倍数缩放所有卷积通道，取整，全连接隐层固定为 256。层数 2 个块：通道 32、64。层数 4 个块：通道 32、64、128、256。

| ID | 改动（其余同基线） |
|---|---|
| S00 | 基线 |
| S01 | 学习率 1e-2 |
| S02 | 学习率 1e-4 |
| S03 | SGD，学习率 0.05，动量 0.9，权重衰减 5e-4 |
| S04 | AdamW，学习率 1e-3，权重衰减 1e-2 |
| S05 | LeakyReLU（斜率 0.01） |
| S06 | GELU |
| S07 | 宽度 0.5 倍 |
| S08 | 宽度 2 倍 |
| S09 | 2 个卷积块 |
| S10 | 4 个卷积块 |
| S11 | 各因素最优值组合（Step 7 规则） |
| F1、F2 | 最佳配置，种子 1、2 |

S03 的学习率与 Adam 不同，是因为优化器的合适学习率范围不同，所以这一组改了优化器和学习率两项。文档里要注明这一点。

## 6. 产出文件与对 02、03 的接口

02、03 依赖以下内容，必须保持稳定：
- `experiments/protocol.json`、`experiments/split.csv`、`~/ai-traffic-cache/gtsrb32.npz`
- `src/train.py` 的命令行参数、`build_model(name, **cfg)` 的签名、结果 JSON 的字段
- `src/evaluate.py`、`src/report.py`、`src/plot.py` 的命令行接口，以及 `experiments/test_log.jsonl`

目录约定：`experiments/<模型名>/`、`docs/model/<模型名>/`。

## 7. 文档与图表内容

`docs/dataset.md`：
- 训练、验证、测试的样本数和占比，类别总数 43。
- 43 个类别的名称（见第 9 节）、各自在训练、验证、测试中的样本量。
- 类别不均衡情况（最少 210 张，最多 2250 张），以及划分方法（按轨迹分组）。
- 预处理方法（ROI 裁剪、32×32、归一化、增强），类 33 少 1 帧，`Test/GT-final_test.csv` 为空文件而标签来自 `Test.csv`。

`docs/model/simplecnn/README.md`（对应 AGENTS.md 的要求）：
- 网络结构表：几层卷积、卷积核大小、激活函数、损失函数、池化层、全连接层、输出层神经元数。
- 超参表：每个超参的值、怎么设置的、依据。说明哪些固定，哪些在实验中变化。
- 训练过程：epoch 数是怎么定的、每次实验耗时、总耗时、曲线图。
- 是否修改了网络结构：SimpleCNN 是自行设计的，没有修改预训练结构。说明宽度和层数的变体。
- 实验表（来自 `results.md`）以及测试集结果（3 个种子的均值和标准差，含 accuracy、宏平均 precision 和 recall）。

图（保存到 `docs/figures/simplecnn_*.png`）：
- `factors`：5 个子图，分别是学习率、优化器、激活函数、宽度、层数对验证准确率的影响。
- `curves`：基线和最佳配置的训练和验证曲线（损失和准确率）。
- `confusion`：测试集混淆矩阵（种子 0）。
- `per_class_recall`：测试集每类 recall 的柱状图。

## 8. 人工验收清单

- [x] Step 1：`torch.cuda.is_available()` 为 True，显卡为 RTX 4060。
- [x] Step 2：数据断言全部通过，`samples.png` 看起来正常，抽查的类别名和 Meta 图标一致。
- [x] N1：S00 的曲线和 epoch 数判定合理，时间预估可接受。
- [x] N2：S11 的配置推导正确。
- [x] N3：最佳配置的选择符合验证集结果。
- [x] N4：确认评估测试集，之后不再改配置。
- [x] `test_log.jsonl` 中同一（实验，种子）没有重复。
- [x] 随机抽 3 个文档里的数字，核对和结果 JSON 一致。
- [x] 文档里没有未经 JSON 支持的结论性描述。
- [x] 12 次实验加 2 个额外种子的结果齐全，图表可读。

## 9. 附录：类别名（官方 GTSRB，id 0 到 42）

0 限速 20 (Speed limit 20)，1 限速 30，2 限速 50，3 限速 60，4 限速 70，5 限速 80，6 解除限速 80 (End of speed limit 80)，7 限速 100，8 限速 120，9 禁止超车 (No passing)，10 3.5 吨以上车辆禁止超车 (No passing for vehicles over 3.5 tons)，11 下一路口优先通行 (Right-of-way at next intersection)，12 优先道路 (Priority road)，13 让行 (Yield)，14 停车 (Stop)，15 禁止车辆通行 (No vehicles)，16 禁止 3.5 吨以上车辆通行 (Vehicles over 3.5 tons prohibited)，17 禁止驶入 (No entry)，18 注意危险 (General caution)，19 向左急弯 (Dangerous curve left)，20 向右急弯 (Dangerous curve right)，21 连续弯路 (Double curve)，22 路面颠簸 (Bumpy road)，23 路面湿滑 (Slippery road)，24 右侧变窄 (Road narrows on the right)，25 道路施工 (Road work)，26 交通信号灯 (Traffic signals)，27 行人 (Pedestrians)，28 注意儿童 (Children crossing)，29 注意自行车 (Bicycles crossing)，30 注意冰雪 (Beware of ice/snow)，31 注意野生动物 (Wild animals crossing)，32 解除所有限速和禁止超车 (End of all speed and passing limits)，33 前方右转 (Turn right ahead)，34 前方左转 (Turn left ahead)，35 只准直行 (Ahead only)，36 直行或右转 (Go straight or right)，37 直行或左转 (Go straight or left)，38 靠右行驶 (Keep right)，39 靠左行驶 (Keep left)，40 环岛行驶 (Roundabout mandatory)，41 解除禁止超车 (End of no passing)，42 解除 3.5 吨以上车辆禁止超车 (End of no passing by vehicles over 3.5 tons)。

写入代码时放在 `src/classes.py`。限速类的中文名统一写成“限速 N km/h”。

## 10. 完成记录（agent 在完成后填写）

- 修改和新增的文件：
  - 脚本：`src/classes.py`、`prepare_data.py`、`common.py`、`models.py`、`train.py`、`evaluate.py`、`run_experiments.py`、`report.py`、`plot.py`、`make_docs.py`。
  - 数据与协议：`experiments/protocol.json`（已冻结）、`experiments/split.csv`、`experiments/test_log.jsonl`、`experiments/simplecnn/` 下 14 个训练结果 JSON、`S00_trial30.json`、3 个 `test_*.json`、`frozen_hashes.txt`；缓存 `~/ai-traffic-cache/gtsrb32.npz`。
  - 文档：`docs/dataset.md`、`docs/environment.md`、`docs/model/simplecnn/{README.md,results.csv,results.md}`、`docs/figures/{samples,simplecnn_factors,simplecnn_curves,simplecnn_confusion,simplecnn_per_class_recall}.png`、`requirements.txt`。
  - 仅改路径或追加说明：本 spec 的路径同步（项目迁入 WSL）和硬规则 2 的修订（只适用于 02、03）。
- 实测数据：
  - epoch 数 20（30 epoch 试跑 S00 的最佳 epoch 是第 19 个，不在最后 5 个内）。单个 epoch 中位数约 1.2 秒，一次训练约 26 秒；14 次正式训练合计 371 秒，单次 20 到 36 秒。
  - 最佳配置 S00：Adam，学习率 1e-3，ReLU，宽度 1.0，3 个卷积块，参数量 629,291。
  - 测试集（S00、F1、F2 三个种子，各评估一次）：accuracy 0.9887 ± 0.0020，宏平均 precision 0.9852 ± 0.0019，宏平均 recall 0.9842 ± 0.0034。
- 遇到的问题和用户的决定：
  - 环境：官方 PyTorch 源下载很慢且 `pypi.nvidia.com` 超时，改用阿里云镜像安装，版本一致（见 `docs/environment.md`）。项目目录从 `/d/AI-Traffic` 迁入 `/home/me/AI-Traffic`，因为 `/d` 读小文件太慢。
  - 决定：ROI 右下角取包含端点；增强的边界用 border 填充；随机性只固定种子、不开严格确定性；最佳配置并列时先比参数量，再取实验 ID 较小者。
  - N1：S00 的 30 epoch 试跑最佳 epoch 在第 19，按规则定 20 epoch，协议冻结后重跑 S00。
  - N2：各因素最优值都是基线，S11 配置与 S00 相同，照常运行；S11 与 S00 逐 epoch 完全一致。
  - N3：S00、S04、S11 验证答对数并列，按规则选 S00。
  - N4：确认后只评估 S00、F1、F2 的测试集。
  - 暗图（平均亮度低于 40，约 19%）：担心暗图多的类会偏低，S00 的验证 recall 和三个种子的测试 recall 都没有显示这个问题，用户决定不改预处理。
  - 类别 32 的验证 recall 只有 0.717（60 张，2 条轨迹），但它不在测试集 recall 最低的类之中；没有核实它偏低的原因，也与暗图没有关联证据。
  - 调参阶段每个配置只有一个种子，用户决定不补；后续 02、03 改为每个配置 3 个种子，并修订了硬规则 2。
