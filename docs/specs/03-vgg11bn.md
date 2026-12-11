# Spec 03：VGG11-BN

本 spec 写给执行 agent。🧑 表示人工节点，agent 必须停下，等用户确认后再继续。
阅读顺序：先读 `01-simplecnn.md` 的第 0、2、3、6 节（工作方式、硬规则、冻结协议、接口），再读本 spec。冲突时以本 spec 为准。本 spec 没覆盖的按 01 执行，仍不明确就停下提问（给 2 到 3 个选项，写明各自取舍，推荐项放第一）。

## 1. 目标与完成定义

目标：在 01 冻结的协议下训练并评估 VGG11-BN，作为“只有卷积堆叠、没有残差连接”的对照。

完成定义（全部满足才算完成）：
1. 6 个配置（V00 到 V05）各 3 个种子（0、1、2），共 18 个结果 JSON，位于 `experiments/vgg11bn/`，文件名形如 `V00_s0.json`。
2. `experiments/vgg11bn/selection.json` 已在任何测试集评估之前写好。18 次训练各在测试集上评估过一次，且只评估一次。
3. `docs/model/vgg11bn/README.md`、`results.csv`、`results.md` 和第 7 节的图已生成。
4. 第 8 节人工验收清单全部由用户勾选。

## 2. 前置条件（agent 先检查，缺任何一项就停下告知用户）

- 01 的完成记录已填写且验收清单已勾选。02 的完成记录已填写（02 改动了 `models.py`、`train.py` 等共用文件，03 需要在它之上继续）。
- 以下文件存在：`experiments/protocol.json`、`experiments/split.csv`、`~/ai-traffic-cache/gtsrb32.npz`、`experiments/test_log.jsonl`、`src/` 下全部脚本。
- 计算 `protocol.json` 和 `split.csv` 的 sha256，写入 `experiments/vgg11bn/frozen_hashes.txt`，结束时核对，必须一致。
- 本阶段所有 epoch 数取自 `protocol.json`，不得自行设定。

## 3. 允许与禁止的改动

允许：
- `src/models.py`：追加 `vgg11bn` 分支。
- `src/run_experiments.py`：追加 `--stage vgg11bn` 的实验矩阵。每个配置跑种子 0、1、2，实验 ID 为 `<配置>_s<种子>`，例如 `V00_s0`。
- `src/report.py`、`src/plot.py`：追加 vgg11bn 分支，按配置汇总 3 个种子（均值和标准差），不得改变 simplecnn 和 resnet18 的输出。`results.csv` 每个配置一行，另写 `results_runs.csv` 每次训练一行。
- `src/evaluate.py` 的 `selection.json` 检查已在 02 加好，本阶段不再改动。
- 新增 `experiments/vgg11bn/`、`docs/model/vgg11bn/`。
- `src/train.py` 本阶段不需要改动，除非必须，必须先问用户。

禁止：修改 `protocol.json`、`split.csv`、缓存、增强、损失、批大小、学习率调度、精度设置、选模规则、`evaluate.py` 的评估和 `test_log` 规则；修改 `experiments/simplecnn/` 和 `experiments/resnet18/` 下任何文件。
确需修改时，停下问用户，并在得到同意后重跑受影响的实验。

## 4. 网络结构

从头训练，不使用预训练权重。基于 `torchvision.models.vgg11_bn(weights=None)` 的卷积部分，替换分类头。

| 部分 | 说明 |
|---|---|
| 卷积部分 | 8 个 Conv 3×3（padding 1，步长 1），每个后接 BatchNorm 和 ReLU。通道序列 64、M、128、M、256、256、M、512、512、M、512、512、M，其中 M 为 MaxPool 2×2 步长 2 |
| 空间尺寸 | 32 → 16 → 8 → 4 → 2 → 1，卷积部分输出 512×1×1 |
| 自适应池化 | 去掉（原版把特征图拉伸到 7×7，对 1×1 没有意义） |
| 分类头（修改） | 展平 512 → 全连接 256 → ReLU → Dropout 0.5 → 全连接 43，共 43 个神经元 |

结构统计（写入 README）：卷积层 8 层，卷积核 3×3，激活函数 ReLU，损失函数交叉熵，最大池化 5 层，全连接 2 层。
参数量手算值：9,368,363（卷积和 BN 9,225,984，分类头 142,379，BN 只计可训练参数）。代码输出与此不一致时先查原因。

结构修改说明（写入 README）：原版分类头为 25088 → 4096 → 4096 → 1000，约 1.2 亿参数，主要服务于 224×224 输入。32×32 输入下卷积部分只输出 512 维，原版分类头既用不上也容易过拟合，所以换成 512 → 256 → 43。本阶段不做“原版分类头”对照，因为那需要再造一个与输入尺寸不匹配的结构，对本项目没有信息量。

## 5. 实验清单

训练协议同 01 第 3 节。Adam、AdamW 的学习率取 1e-3 和 3e-4，SGD 取 0.05 和 0.01（SGD 动量 0.9，权重衰减 5e-4，AdamW 权重衰减 1e-2，Adam 权重衰减 0）。**每个配置跑 3 个种子（0、1、2）**，实验 ID 为 `<配置>_s<种子>`，共 18 次训练。不再有 F1、F2。

| ID | 优化器 | 学习率 |
|---|---|---|
| V00 | Adam | 1e-3（基线） |
| V01 | Adam | 3e-4 |
| V02 | AdamW | 1e-3 |
| V03 | AdamW | 3e-4 |
| V04 | SGD | 0.05 |
| V05 | SGD | 0.01 |

权重衰减属于优化器设置的一部分，所以 V02 到 V05 同时改变了权重衰减，文档里要注明。

## 6. 分步指导

### Step 1：前置检查（agent）
按第 2 节逐项检查并写出 frozen_hashes.txt。

### Step 2：实现与形状检查（agent，CPU）
- 实现 `build_model("vgg11bn")`。
- 用随机输入检查：输出形状 [N, 43]；打印参数量，与第 4 节手算值核对；确认卷积部分输出形状为 [N, 512, 1, 1]。

### Step 3：冒烟测试（agent，CPU）
- 用训练集的 1000 张样本跑 1 个 epoch，确认损失下降、结果 JSON 字段齐全。
- 回归检查：重跑 simplecnn 和 resnet18 的冒烟测试，确认仍然通过。
- 冒烟产生的 JSON 放 `/tmp`，不得留在 `experiments/`。

### Step 4：先跑基线 V00_s0（🧑 在 GPU 上运行）
- agent 给出命令，例如：
  `python src/train.py --model vgg11bn --exp-id V00_s0 --optimizer adam --lr 1e-3 --seed 0 --epochs <protocol.json 中的值>`
- 如果显存不足，停下报告，不得自行改批大小。
- 🧑 节点 N1：agent 展示 V00_s0 的曲线、单个 epoch 耗时，以及其余 17 次训练（6 个配置 × 3 个种子，减去已跑的 1 次）的总时间预估。时间不可接受时，停下和用户商量缩减方案，不得自行只给部分配置补种子。

### Step 5：其余训练（🧑 运行）
- 用户运行 `python src/run_experiments.py --stage vgg11bn`。矩阵是 6 个配置 × 种子 0、1、2，共 18 次训练，已完成的自动跳过。
- 训练发散（损失为 NaN）时照实记录，不重试。VGG 在 SGD 0.05 下可能不稳定，这是需要如实记录的结果。任何一个种子发散的配置，不参与最佳配置的竞争（均值不可靠），在表中标注“发散”和实际完成的种子数。
- 验收：18 个结果 JSON 齐全。

### Step 6：选最佳配置（agent，🧑 节点 N2）
- agent 先检查 `test_log.jsonl` 中没有任何 vgg11bn 的记录，否则停下。
- 对每个配置，把 3 个种子的验证答对数相加（等价于比较验证 accuracy 的均值），最高者为最佳配置。并列时取参数量更少者（此阶段参数量相同，则取学习率较小者），仍并列取配置 ID 较小者。
- 写 `experiments/vgg11bn/selection.json`：每个配置 3 个种子的验证 accuracy、均值、标准差，选中的配置 ID，选择规则，生成时间。
- 🧑 节点 N2：agent 展示验证均值前 3 名（含标准差）和选中的配置，用户确认。前几名的差距小于标准差时，如实说明它们分不出高下。没有 F1、F2，最佳配置的 3 个种子已经在 Step 5 跑完。

### Step 7：测试集评估（🧑 节点 N3）
- 🧑 用户确认：`selection.json` 已定，之后不改选。
- agent 对 18 次训练各运行一次 `evaluate.py`，遵守 01 的硬规则 3 和修订后的规则 2。
- 报告每个配置的测试 accuracy、宏平均 precision 和 recall 的均值和标准差，最佳配置单独列出。各配置按验证均值的排名与按测试均值的排名不一致时，如实写明。测试结果不得用于改选。

### Step 8：图表与文档（agent）
- 运行 `report.py --model vgg11bn` 和 `plot.py --model vgg11bn`。
- 写 `docs/model/vgg11bn/README.md`（内容见第 7 节）。
- 重算 sha256，与 frozen_hashes.txt 核对。

### Step 9：验收（🧑）
用户按第 8 节清单检查。通过后 agent 填写第 10 节。

## 7. 文档与图表内容

`docs/model/vgg11bn/README.md` 需要包含（对应 AGENTS.md 的要求）：
- 网络结构：第 4 节的表格和统计。
- 超参：每个值怎么设置、依据；哪些固定、哪些在实验中变化。
- 训练过程：epoch 数来自 01 的协议，每次实验耗时、总耗时、曲线图。
- 是否修改网络结构：是。去掉自适应池化，分类头由 25088 → 4096 → 4096 → 1000 改为 512 → 256 → 43，并加 Dropout 0.5，不使用预训练权重。写明理由（第 4 节）。
- 实验表（`results.md`）：每个配置一行，验证和测试的 accuracy、宏平均 precision 和 recall 都写 3 个种子的均值 ± 标准差；最佳配置单独标出；验证排名与测试排名是否一致。

图（`docs/figures/vgg11bn_*.png`，图中文字用英文）：
- `optim`：优化器和学习率的分组柱状图（V00 到 V05），均值加误差条。
- `curves`：最佳配置 3 个种子的训练和验证曲线。
- `confusion`：最佳配置的测试集混淆矩阵（种子 0）。
- `per_class_recall`：测试集每类 recall。

## 8. 人工验收清单

- [x] 参数量与手算值一致，卷积部分输出形状为 [N, 512, 1, 1]。
- [x] N1：单 epoch 耗时和总时间预估可接受。
- [x] N2：最佳配置按 3 个种子的验证均值选出，`selection.json` 内容与结果 JSON 一致。
- [x] N3：确认评估测试集，之后不改选。`selection.json` 的生成时间早于 `test_log.jsonl` 中第一条 vgg11bn 记录。
- [x] `test_log.jsonl` 中同一（实验，种子）没有重复，vgg11bn 共 18 条。
- [x] sha256 核对一致，`experiments/simplecnn/` 和 `experiments/resnet18/` 没有被改动。
- [x] 随机抽 3 个文档里的数字，核对和结果 JSON 一致。
- [x] 文档里没有未经 JSON 支持的结论性描述。

## 9. 交接给 04

04 依赖：三个模型目录下的全部结果 JSON、各自的 `results.csv`、测试集评估结果和 `test_log.jsonl`。

## 10. 完成记录（agent 在完成后填写）

- 修改和新增的文件：
  - 脚本：`src/models.py`（加 vgg11bn）、`src/train.py`（`--stem` 之外的模型配置改为按模型名处理，vgg11bn 不需要 `--stem`，经用户同意）、`src/evaluate.py`（同样处理 vgg11bn 的配置读取）、`src/run_experiments.py`（加 vgg11bn 矩阵）、`src/report.py`、`src/plot.py`、`src/make_docs.py`（各加 vgg11bn 分支；`plot.py` 的每类 recall 图纵轴改为自适应下限，resnet18 的这张图因此重画，数据不变）。
  - 数据：`experiments/vgg11bn/` 下 18 个训练结果 JSON（`V0X_sY.json`）、18 个测试结果 JSON、`selection.json`、`frozen_hashes.txt`；`experiments/test_log.jsonl` 新增 18 条，共 42 条。
  - 文档：`docs/model/vgg11bn/{README.md,results.csv,results_runs.csv,results.md}`、`docs/figures/vgg11bn_{optim,curves,confusion,per_class_recall}.png`。
  - 没有修改：`protocol.json`、`split.csv`、缓存、`experiments/simplecnn/`、`experiments/resnet18/`（改动前后逐文件比对 sha256，一致）。
- 实测数据：
  - 参数量 9,368,363（卷积和 BN 9,225,984，分类头 142,379），与手算值一致；卷积部分输出 [N, 512, 1, 1]。
  - 耗时：Adam 和 AdamW 配置单个 epoch 中位数约 4.8 秒，一次约 98 秒；SGD 配置一次约 77 秒；18 次训练合计 1637 秒。
  - 最佳配置 V04（SGD，学习率 0.05，动量 0.9，权重衰减 5e-4），按 3 个种子的验证均值选出：验证 accuracy 0.9945 ± 0.0006。与验证第 2 名 V00 只差 4.3 张（每个种子平均），分不出高下。
  - 测试集（V04 的 3 个种子，各一次）：accuracy 0.9861 ± 0.0015，宏平均 precision 0.9734 ± 0.0022，宏平均 recall 0.9802 ± 0.0025。
  - 验证排名与测试排名不一致：验证第 1 的 V04 在测试集排第 3，测试第 1 是 V02（验证第 4）。只有 V00（第 2 名）和 V05（第 6 名）在两个集合上位置相同。按规则不改选，已写入 README。
- 遇到的问题和用户的决定：
  - 用户同意修改 `train.py` 和 `evaluate.py`（选项 A，最小改动），使 vgg11bn 不需要 `--stem`；改动前后 simplecnn 和 resnet18 的冒烟结果和已有实验文件的 sha256 都一致。
  - N1：用户接受约 28 分钟的总训练时间，运行完整矩阵。
  - N2：用户确认选 V04，随后评估全部 18 次训练。
  - 没有训练发散的配置。此前我预期 SGD 学习率 0.05 在 VGG 上可能不稳定，实际三个种子都收敛，且验证均值最高。
  - 分类头的改动没有通过实验验证，只是出于输入尺寸的考虑，README 里已注明。
