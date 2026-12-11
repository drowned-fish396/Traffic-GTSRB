# Spec 02：ResNet18

本 spec 写给执行 agent。🧑 表示人工节点，agent 必须停下，等用户确认后再继续。
阅读顺序：先读 `01-simplecnn.md` 的第 0、2、3、6 节（工作方式、硬规则、冻结协议、接口），再读本 spec。冲突时以本 spec 为准。本 spec 没覆盖的按 01 执行，仍不明确就停下提问（给 2 到 3 个选项，写明各自取舍，推荐项放第一）。

## 1. 目标与完成定义

目标：在 01 冻结的协议下训练并评估 ResNet18，并用实验说明“把首层改成适合 32×32 输入”是否有效。

完成定义（全部满足才算完成）：
1. 7 个配置（R00 到 R06）各 3 个种子（0、1、2），共 21 个结果 JSON，位于 `experiments/resnet18/`，文件名形如 `R01_s0.json`。
2. `experiments/resnet18/selection.json` 已在任何测试集评估之前写好。21 次训练各在测试集上评估过一次，且只评估一次。
3. `docs/model/resnet18/README.md`、`results.csv`、`results.md` 和第 7 节的图已生成。
4. 第 8 节人工验收清单全部由用户勾选。

## 2. 前置条件（agent 先检查，缺任何一项就停下告知用户）

- 01 的完成记录已填写，验收清单已全部勾选。
- 以下文件存在：`experiments/protocol.json`、`experiments/split.csv`、`~/ai-traffic-cache/gtsrb32.npz`、`experiments/test_log.jsonl`、`src/` 下 01 产出的全部脚本。
- 计算 `protocol.json` 和 `split.csv` 的 sha256，写入 `experiments/resnet18/frozen_hashes.txt`。本阶段结束时重算核对，必须一致。
- 本阶段所有 epoch 数取自 `protocol.json`，不得自行设定。

## 3. 允许与禁止的改动

允许：
- `src/models.py`：追加 `resnet18` 分支，参数 `stem` 取 `cifar` 或 `orig`。
- `src/train.py`：只增加 `--stem` 参数并透传给 `build_model`。不带该参数时行为与 01 完全一致。
- `src/run_experiments.py`：追加 `--stage resnet18` 的实验矩阵。每个配置跑种子 0、1、2，实验 ID 为 `<配置>_s<种子>`，例如 `R01_s0`。
- `src/evaluate.py`：只增加一项检查：`--model` 为 resnet18 或 vgg11bn 时，`experiments/<模型>/selection.json` 不存在就拒绝运行。其余行为和 01 完全一致。
- `src/report.py`、`src/plot.py`：追加 resnet18 分支，按配置汇总 3 个种子（均值和标准差），不得改变 simplecnn 的输出。`results.csv` 每个配置一行，另写 `results_runs.csv` 每次训练一行。
- 新增 `experiments/resnet18/`、`docs/model/resnet18/`。

禁止：修改 `protocol.json`、`split.csv`、缓存、增强、损失、批大小、学习率调度、精度设置、选模规则、`evaluate.py` 的评估和 `test_log` 规则；修改 `experiments/simplecnn/` 下任何文件。
确需修改时，停下问用户，并在得到同意后重跑受影响的实验。

## 4. 网络结构

从头训练，不使用 ImageNet 预训练权重：`torchvision.models.resnet18(weights=None, num_classes=43)`，再按下表改造。

| 项 | 改造版（stem=cifar，R01 到 R06） | 原始版（stem=orig，R00） |
|---|---|---|
| 首层 | Conv 3×3，步长 1，padding 1，64 通道，无 bias | Conv 7×7，步长 2，padding 3，64 通道 |
| 首层后的 BN 和 ReLU | 有 | 有 |
| 首个池化 | 去掉（`nn.Identity()`） | MaxPool 3×3，步长 2 |
| 残差阶段 | 4 个阶段，每阶段 2 个 BasicBlock，通道 64、128、256、512，步长 1、2、2、2 | 同左 |
| 全局池化 | 全局平均池化 | 同左 |
| 输出层 | 全连接 512 → 43，共 43 个神经元 | 同左 |

结构统计（写入 README）：3×3 卷积 17 层（首层 1 层加残差块内 16 层），1×1 捷径卷积 3 层，全连接 1 层，激活函数 ReLU，损失函数交叉熵，池化层为全局平均池化（原始版另有 1 个最大池化）。
进入 layer1 的空间尺寸：改造版 32×32，原始版 8×8。改造版 layer4 输出 4×4，原始版 1×1。
参数量手算值：改造版 11,190,891，原始版 11,198,571。代码输出与此不一致时先查原因。

## 5. 实验清单

训练协议同 01 第 3 节。Adam、AdamW 的学习率取 1e-3 和 3e-4，SGD 取 0.05 和 0.01（SGD 动量 0.9，权重衰减 5e-4，AdamW 权重衰减 1e-2，Adam 权重衰减 0）。**每个配置跑 3 个种子（0、1、2）**，实验 ID 为 `<配置>_s<种子>`，共 21 次训练。不再有 F1、F2。

| ID | 首层 | 优化器 | 学习率 |
|---|---|---|---|
| R00 | orig | Adam | 1e-3 |
| R01 | cifar | Adam | 1e-3（基线） |
| R02 | cifar | Adam | 3e-4 |
| R03 | cifar | AdamW | 1e-3 |
| R04 | cifar | AdamW | 3e-4 |
| R05 | cifar | SGD | 0.05 |
| R06 | cifar | SGD | 0.01 |

R00 与 R01 只差首层。优化器的比较中，权重衰减属于优化器设置的一部分，所以 R03 到 R06 同时改变了权重衰减，文档里要注明。

## 6. 分步指导

### Step 1：前置检查（agent）
按第 2 节逐项检查并写出 frozen_hashes.txt。

### Step 2：实现与形状检查（agent，CPU）
- 实现 `build_model("resnet18", stem=...)`。
- 用随机输入检查：输出形状 [N, 43]；打印两种首层的参数量，与第 4 节手算值核对；用 forward hook 打印进入 layer1 的空间尺寸，期望改造版 32×32、原始版 8×8。

### Step 3：冒烟测试（agent，CPU）
- 用训练集的 1000 张样本跑 1 个 epoch，两种首层各一次，确认损失下降、结果 JSON 字段齐全。
- 回归检查：重跑 01 的 SimpleCNN 冒烟测试，确认仍然通过。
- 冒烟产生的 JSON 放 `/tmp`，不得留在 `experiments/`。

### Step 4：先跑基线 R01_s0（🧑 在 GPU 上运行）
- agent 给出命令，例如：
  `python src/train.py --model resnet18 --exp-id R01_s0 --stem cifar --optimizer adam --lr 1e-3 --seed 0 --epochs <protocol.json 中的值>`
- 如果显存不足，停下报告，不得自行改批大小。
- 🧑 节点 N1：agent 展示 R01_s0 的曲线、单个 epoch 耗时，以及其余 20 次训练（7 个配置 × 3 个种子，减去已跑的 1 次）的总时间预估。时间不可接受时，停下和用户商量缩减方案，不得自行只给部分配置补种子。

### Step 5：其余训练（🧑 运行）
- 用户运行 `python src/run_experiments.py --stage resnet18`。矩阵是 7 个配置 × 种子 0、1、2，共 21 次训练，已完成的自动跳过。
- 训练发散（损失为 NaN）时照实记录，不重试。任何一个种子发散的配置，不参与最佳配置的竞争（均值不可靠），在表中标注“发散”和实际完成的种子数。
- 验收：21 个结果 JSON 齐全。

### Step 6：选最佳配置（agent，🧑 节点 N2）
- agent 先检查 `test_log.jsonl` 中没有任何 resnet18 的记录，否则停下。
- 对每个配置，把 3 个种子的验证答对数相加（等价于比较验证 accuracy 的均值），最高者为最佳配置。并列时取参数量更少者，仍并列取配置 ID 较小者。R00 也参与竞争，如果 R00 最好就照实选 R00。
- 写 `experiments/resnet18/selection.json`：每个配置 3 个种子的验证 accuracy、均值、标准差，选中的配置 ID，选择规则，生成时间。
- 🧑 节点 N2：agent 展示验证均值前 3 名（含标准差）和选中的配置，用户确认。前几名的差距小于标准差时，如实说明它们分不出高下。没有 F1、F2，最佳配置的 3 个种子已经在 Step 5 跑完。

### Step 7：测试集评估（🧑 节点 N3）
- 🧑 用户确认：`selection.json` 已定，之后不改选。
- agent 对 21 次训练各运行一次 `evaluate.py`，遵守 01 的硬规则 3 和修订后的规则 2。
- 报告每个配置的测试 accuracy、宏平均 precision 和 recall 的均值和标准差，最佳配置单独列出。各配置按验证均值的排名与按测试均值的排名不一致时，如实写明。测试结果不得用于改选。

### Step 8：图表与文档（agent）
- 运行 `report.py --model resnet18` 和 `plot.py --model resnet18`。
- 写 `docs/model/resnet18/README.md`（内容见第 7 节）。
- 重算 sha256，与 frozen_hashes.txt 核对。

### Step 9：验收（🧑）
用户按第 8 节清单检查。通过后 agent 填写第 10 节。

## 7. 文档与图表内容

`docs/model/resnet18/README.md` 需要包含（对应 AGENTS.md 的要求）：
- 网络结构：第 4 节的表格和统计。
- 超参：每个值怎么设置、依据；哪些固定、哪些在实验中变化。
- 训练过程：epoch 数来自 01 的协议，每次实验耗时、总耗时、曲线图。
- 是否修改网络结构：是。改了首层（7×7 步长 2 改为 3×3 步长 1）、去掉首个最大池化、输出层由 1000 改为 43、不使用预训练权重。给出 R00 和 R01 的验证和结果对比，数字来自 JSON。如果改造没有带来提升，也照实写。
- 实验表（`results.md`）：每个配置一行，验证和测试的 accuracy、宏平均 precision 和 recall 都写 3 个种子的均值 ± 标准差；最佳配置单独标出；验证排名与测试排名是否一致。

图（`docs/figures/resnet18_*.png`，图中文字用英文）：
- `stem`：R00 与 R01 的验证准确率对比（各 3 个种子的均值和误差条，并画出每个种子的点）。
- `optim`：优化器和学习率的分组柱状图（R01 到 R06），均值加误差条。
- `curves`：最佳配置 3 个种子的训练和验证曲线。
- `confusion`：最佳配置的测试集混淆矩阵（种子 0）。
- `per_class_recall`：测试集每类 recall。

## 8. 人工验收清单

- [x] 参数量与手算值一致，进入 layer1 的空间尺寸为 32×32 和 8×8。
- [x] N1：单 epoch 耗时和总时间预估可接受。
- [x] N2：最佳配置按 3 个种子的验证均值选出，`selection.json` 内容与结果 JSON 一致。
- [x] N3：确认评估测试集，之后不改选。`selection.json` 的生成时间早于 `test_log.jsonl` 中第一条 resnet18 记录。
- [x] `test_log.jsonl` 中同一（实验，种子）没有重复，resnet18 共 21 条。
- [x] sha256 核对一致，`experiments/simplecnn/` 没有被改动。
- [x] 随机抽 3 个文档里的数字，核对和结果 JSON 一致。
- [x] 文档里没有未经 JSON 支持的结论性描述。

## 9. 交接给 04

04 依赖：`experiments/resnet18/` 下的全部结果 JSON、`docs/model/resnet18/results.csv`、测试集评估结果和 `test_log.jsonl`。

## 10. 完成记录（agent 在完成后填写）

- 修改和新增的文件：
  - 脚本：`src/models.py`（加 resnet18）、`src/train.py`（加 `--stem`）、`src/evaluate.py`（加 `selection.json` 检查和 resnet18 配置读取）、`src/run_experiments.py`（改为支持多种子矩阵，simplecnn 的行为不变）、`src/report.py`、`src/plot.py`、`src/make_docs.py`（各加 resnet18 分支）。
  - 数据：`experiments/resnet18/` 下 21 个训练结果 JSON（`R0X_sY.json`）、21 个测试结果 JSON（`test_R0X_sY.json`）、`selection.json`、`frozen_hashes.txt`；`experiments/test_log.jsonl` 新增 21 条。
  - 文档：`docs/model/resnet18/{README.md,results.csv,results_runs.csv,results.md}`、`docs/figures/resnet18_{stem,optim,curves,confusion,per_class_recall}.png`。
  - 没有修改：`protocol.json`、`split.csv`、缓存、`experiments/simplecnn/`、simplecnn 的文档和图（改动前后逐文件比对 sha256，一致）。
- 实测数据：
  - 参数量：改造版 11,190,891，原始版 11,198,571，与手算值一致；进入 layer1 的空间尺寸 32×32 和 8×8。
  - 耗时：改造版单个 epoch 中位数约 9.8 秒，一次约 200 秒；原始版约 4.9 秒，一次约 104 秒；21 次训练合计 3878 秒。
  - 最佳配置 R01（cifar 首层，Adam，1e-3），按 3 个种子的验证均值选出：验证 accuracy 0.9983 ± 0.0006。与第 2 名 R03 只差 2.3 张（每个种子平均），分不出高下。
  - 测试集（R01 的 3 个种子，各一次）：accuracy 0.9904 ± 0.0022，宏平均 precision 0.9854 ± 0.0053，宏平均 recall 0.9828 ± 0.0071。
  - 首层改造：R00 到 R01 验证 accuracy 0.9867 到 0.9983，测试 0.9703 到 0.9904，三个种子无重叠；训练耗时约翻倍。
  - 验证排名与测试排名只有 R02 和 R05 换位。
- 遇到的问题和用户的决定：
  - 用户决定 02、03 每个配置跑 3 个种子（SimpleCNN 不补），取消 F1、F2，最佳配置按 3 个种子的验证均值选；并修订了 01 的硬规则 2：允许评估全部配置，但必须先写好 `selection.json`。
  - N1：用户接受约 1 小时的总训练时间，运行完整矩阵。
  - N2：用户确认选 R01，随后评估全部 21 次训练。
  - 没有训练发散的配置。
  - 冒烟测试在 CPU 上进行；GPU 路径由用户运行的 R01_s0 首先验证。
