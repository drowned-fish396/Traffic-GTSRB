# Spec 04：汇总比较、部署与预测

本 spec 写给执行 agent。🧑 表示人工节点，agent 必须停下，等用户确认后再继续。
阅读顺序：先读 `01-simplecnn.md` 的第 0、2、3、6 节，再读本 spec。冲突时以本 spec 为准。本 spec 没覆盖的按 01 执行，仍不明确就停下提问（给 2 到 3 个选项，写明各自取舍，推荐项放第一）。

## 1. 目标与完成定义

目标：汇总三个模型的结果，生成对比表和跨模型图，把三个模型都做成可部署的交付物，并提供 `predict.py`。

完成定义（全部满足才算完成）：
1. `docs/comparison.md` 含两张表、三张跨模型图和取舍分析。
2. `models/` 下三个模型各有 `.pt`、`.onnx`、`.json`，另有 `manifest.json`。
3. `src/predict.py` 支持三个模型，PyTorch 和 ONNX 两种后端。
4. 并排预测图 `docs/figures/demo_compare.png` 已生成。
5. 第 8 节人工验收清单全部由用户勾选，其中包含需求对照表。

## 2. 前置条件（agent 先检查，缺任何一项就停下告知用户）

- 01、02、03 的完成记录都已填写，验收清单都已勾选。
- 三个模型的最佳配置各有 3 个种子的验证结果；ResNet18 和 VGG11-BN 的每个配置都有 3 个种子。测试集评估：SimpleCNN 评估了最佳配置的 3 个种子，ResNet18 和 VGG11-BN 评估了全部配置的全部种子。`experiments/test_log.jsonl` 共 42 条（3 + 21 + 18），每个（模型，实验，种子）只有一条记录。`experiments/resnet18/selection.json` 和 `experiments/vgg11bn/selection.json` 存在。
- 重算 `protocol.json` 和 `split.csv` 的 sha256，与 01、02、03 记录的 `frozen_hashes.txt` 一致。结束时再核对一次。

## 3. 硬规则

1. 本阶段不得调用 `evaluate.py`，不得新增任何测试集评估记录。表里的测试集数字全部取自已有的 `experiments/<模型>/test_<exp-id>.json`。
2. 选模型只看验证集。测试集结果只用于报告，不参与任何选择。
3. 不得修改 `experiments/` 下已有的结果文件，不得修改 `protocol.json`、`split.csv`、缓存和训练协议。
4. 文档里的数字必须来自 JSON，由脚本生成。结论性描述必须能被表或图支持，否则不写。
5. 预处理必须和训练完全一致，不得为部署另写一套逻辑（见 Step 4）。
6. 演示图只用于展示，不得据此报告任何准确率。外部照片的结果与测试集成绩分开写，并注明样本数很少。

## 4. 允许改动

新增：`models/`、`demo/`、`experiments/summary/`、`src/compare.py`、`src/export_onnx.py`、`src/predict.py`、`docs/comparison.md`，以及对 `requirements.txt` 和 `docs/environment.md` 的追加（`onnx`、`onnxruntime`）。
如需复用训练时的裁剪和缩放函数，允许把它从 `prepare_data.py` 移到新文件 `src/preprocess.py` 再导入。移动后必须通过 Step 4 的像素一致性检查。
其余 `src/` 脚本不改。确需修改时先问用户。

## 5. 分步指导

### Step 1：前置检查（agent）
按第 2 节逐项检查，写出 `experiments/summary/frozen_hashes.txt`。

### Step 2：汇总与选择（agent）
- 运行 `python src/compare.py`，生成 `experiments/summary/selection.json`。
- 对每个模型：最佳配置取自该模型已定的选择（SimpleCNN 为 S00，它的 3 个种子是 S00、F1、F2；ResNet18 和 VGG11-BN 为各自的 `selection.json`）。算最佳配置 3 个种子验证准确率的均值和标准差；选出验证准确率最高的那个种子，作为该模型的交付权重。并列时取种子编号小的。文档里写明：交付权重是 3 个种子中验证最高的，对外报告的准确率以 3 个种子的均值为准。
- 默认模型的选法：按 3 个种子验证准确率均值排序，取最高者；如果有其他模型与最高者相差不超过 0.1 个百分点，且参数量更少，则在这些模型里取参数量最少的。
- 🧑 节点 N1：agent 展示三个模型的验证均值和标准差、每个模型选中的种子、默认模型。如果测试集排名和验证集排名不一致，也要如实指出。用户确认后继续。

### Step 3：整理权重（agent）
- 把选中种子的权重复制到 `models/<模型名>.pt`，只保留 `state_dict`，不含优化器状态。源文件在 `~/ai-traffic-cache/ckpt/<模型>/<exp-id>.pt`，不得移动或删除。
- 为每个模型写 `models/<模型名>.json`：模型名、构造参数（首层类型、宽度倍数、卷积块数、激活函数等）、实验 ID 和种子、验证准确率、参数量、输入尺寸 32、归一化的均值和标准差（取自 `protocol.json`）、43 个类别名（取自 `src/classes.py`）、预处理说明。
- 写 `models/manifest.json`：三个模型的文件名、验证均值、默认模型。
- 验收：三个 `.pt` 都能被 `build_model` 加载，在 CPU 上对完整验证集推理，准确率与该实验记录的验证准确率相差不超过 0.3 个百分点（训练用 bf16，这里用 fp32，允许小幅差异）。超出就停下排查。

### Step 4：预测脚本（agent）
- `src/predict.py` 命令行：
  `python src/predict.py 图片路径... [--model simplecnn|resnet18|vgg11bn|all] [--backend torch|onnx] [--roi X1 Y1 X2 Y2] [--topk 3]`
  不写 `--model` 时用 `manifest.json` 里的默认模型。输出每张图每个模型的前 k 名类别（中文名、英文名、置信度）。
- 预处理：
  - 图片路径位于 `dataset/GTSRB/` 下，且在 `Train.csv` 或 `Test.csv` 中，则自动取该图的 ROI 裁剪，与训练一致。
  - 其他图片没有 ROI，用整张图；可用 `--roi` 指定。外部照片应先大致裁出标志，文档里写明这一点。
  - 裁剪、缩放、归一化必须调用与 `prepare_data.py` 同一个函数。
- `--backend torch` 才导入 torch；`--backend onnx` 不得导入 torch（在 Step 6 验收）。
- 像素一致性检查：随机取 50 张验证样本，用 `predict.py` 的预处理得到的 uint8 数组，必须与缓存 `gtsrb32.npz` 中对应样本逐像素相同。不同就停下排查，不得放宽。
- 验收：对 5 张验证图运行，输出格式正确，top-1 与 Step 3 的推理一致。

### Step 5：导出 ONNX 并核对（agent，需要联网权限）
- 先向用户申请权限，安装 `onnx` 和 `onnxruntime`，把依赖记录进 `requirements.txt` 和 `docs/environment.md`。
- `src/export_onnx.py`：导出到 `models/<模型名>.onnx`，批大小为动态维，opset 17，使用 fp32，模型置于 eval 模式。
- 一致性核对：在完整验证集上比较 PyTorch（fp32，CPU）和 onnxruntime 的输出。要求：
  - 最大 logit 绝对差小于 1e-3。
  - top-1 预测一致的比例不低于 99.9%。
  - 两个后端各自的验证准确率与记录值的差不超过 0.3 个百分点。
  - 不满足就停下报告，不得自行放宽阈值。
- 结果写入 `experiments/summary/onnx_check.json`。核对只用验证集，不用测试集。
- 记录每个 ONNX 文件的大小，以及 onnxruntime 在 CPU 上单张推理的中位耗时（预热 20 次，计时 200 次）。耗时受机器状态影响，只作参考，文档里要这样写明。

### Step 6：脱离 PyTorch 的部署验证（agent）
- 在 `/tmp/deploy-check` 建一个只装 `numpy`、`pillow`、`onnxruntime` 的新虚拟环境。
- 用该环境运行 `predict.py --backend onnx --model all`，对 5 张验证图预测，结果与 Step 5 的 onnxruntime 输出一致。
- 验收：运行成功，没有 `import torch`。验证完后可以保留该环境，不要删除，由用户决定。

### Step 7：外部照片（🧑 节点 N2）
- 🧑 用户把 5 到 10 张外部照片放入 `demo/`，建议先裁出标志。可选地写 `demo/labels.csv`（列：`file,class_id`）。没有标签就只展示预测。
- agent 不得自己下载图片或造图片。

### Step 8：并排预测图（agent）
- 生成 `docs/figures/demo_compare.png`：随机种子 42 抽 20 张测试图，加 `demo/` 下的全部外部照片。每张图显示三个模型各自的 top-1 类别名和置信度。测试图额外显示真实类别。图中文字用英文，类别名用英文名。
- 这一步只做推理，不写 `test_log.jsonl`，不计算也不记录准确率。
- 若 `labels.csv` 存在，外部照片用对错标记，并在文档里单独列一小节写“n 张中对 m 张”，注明样本很少，仅作定性参考。

### Step 9：对比表与跨模型图（agent）
- `src/compare.py` 生成 `docs/comparison.md` 中的两张表和三张图，见第 6 节。
- 取舍分析和文献对照见第 6 节，只能写表和图能支持的内容。

### Step 10：验收（🧑 节点 N3）
用户按第 8 节清单检查。通过后 agent 填写第 9 节。

## 6. `docs/comparison.md` 的内容

**表 1：全部配置（25 行，验证集）。** 每个配置一行。列：模型、配置 ID、优化器、学习率、权重衰减、激活函数、结构变化（宽度、卷积块数、首层）、参数量、种子数、最佳 epoch（各种子的中位数）、验证 accuracy（均值 ± 标准差，种子数为 1 时不写标准差）、验证宏平均 precision（均值）、验证宏平均 recall（均值）、训练耗时（均值）。SimpleCNN 12 行（S00 到 S11），ResNet18 7 行（R00 到 R06），VGG11-BN 6 行（V00 到 V05）。ResNet18 和 VGG11-BN 每行 3 个种子。SimpleCNN 的 S00 用种子 0、1、2（S00、F1、F2），其余 11 行只有种子 0，种子数标 1；S11 与 S00 配置相同，种子 0 的结果与 S00 逐位一致，在表注里写明。

**表 2：三个最佳配置（测试集）。** 列：模型、最佳配置（优化器、学习率、其他超参）、参数量、3 个种子的测试 accuracy、宏平均 precision、宏平均 recall、加权平均 precision、加权平均 recall（均为均值 ± 标准差）、验证 accuracy 均值、单个 epoch 耗时、ONNX 文件大小、CPU 单张推理中位耗时。

**跨模型图**（`docs/figures/compare_*.png`，图中文字用英文）：
1. `compare_optim`：三个模型在 Adam、AdamW、SGD 下的验证准确率分组柱状图。ResNet18 和 VGG11-BN 每种优化器取其学习率档位中 3 个种子验证均值最高者，画均值和误差条。SimpleCNN 每种优化器只有一个学习率，且只有种子 0（S00、S04、S03），不画误差条。图注写明这些区别。
2. `compare_cost`：左图为测试 accuracy 对参数量，右图为测试 accuracy 对单个 epoch 耗时。横轴用对数刻度。
3. `compare_perclass`：三个模型 × 43 类的测试 recall 热力图（3 个种子取均值）。

**正文：**
- 选模型的规则（Step 2）和结果，包括默认模型。验证集与测试集排名不一致时如实写明。
- 取舍分析：精度、参数量、训练耗时、ONNX 体积、推理耗时，只描述数据里看得到的差异，每条结论注明对应的表或图。
- 文献对照，只引用这三个数字，来源写明：GTSRB 官方最终评测中人类平均 98.84%、最佳个人 99.22%、IDSIA 25 网络委员会 99.46%（Stallkamp 等，《Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition》，Neural Networks，2012）。说明本项目是单模型从头训练，与委员会不同。
- `predict.py` 的使用方法和示例输出。
- 对 ResNet18 和 VGG11-BN：各配置按验证均值的排名与按测试均值的排名是否一致，如实写出（数字来自各模型的 `results.md`）。SimpleCNN 只有最佳配置有测试结果，不参与这项比较。
- 局限：不保持宽高比的缩放、SimpleCNN 的调参配置只有一个种子（ResNet18 和 VGG11-BN 每个配置 3 个种子，三个模型的调参严谨度不同）、外部照片样本少，各一句话。

## 7. 产出文件

`models/{simplecnn,resnet18,vgg11bn}.{pt,onnx,json}`、`models/manifest.json`、`src/{compare,export_onnx,predict}.py`、`experiments/summary/{selection.json,onnx_check.json,frozen_hashes.txt}`、`docs/comparison.md`、`docs/figures/{compare_optim,compare_cost,compare_perclass,demo_compare}.png`、`demo/`。

## 8. 人工验收清单

- [x] N1：每个模型选中的种子和默认模型符合验证集结果。
- [x] 验证集与测试集排名不一致时，文档里有如实说明。
- [x] `test_log.jsonl` 在本阶段没有新增记录，sha256 核对一致。
- [x] 表 1 有 25 行，表 2 有 3 行，随机抽 5 个数字核对与结果 JSON 一致。ResNet18、VGG11-BN 的每行是 3 个种子的均值 ± 标准差，SimpleCNN 单种子的行标注了种子数 1。
- [x] 三张跨模型图可读，图注和坐标清楚。
- [x] ONNX 核对三项全部通过，`onnx_check.json` 的数字合理。
- [x] 在没有 torch 的环境里，`predict.py --backend onnx --model all` 能正常运行。
- [x] 用 `predict.py` 手动预测 3 张任选的 GTSRB 图片，结果合理。
- [x] N2：外部照片已放入 `demo/`，`demo_compare.png` 里三个模型的结果并排可见。
- [x] 外部照片的结果单独成节，没有混进测试集成绩。
- [x] 需求对照表（下表）每一行都已在文档中找到对应位置。

| 项目要求 | 在哪里满足 |
|---|---|
| 随便一张 GTSRB 图片预测准确率高 | 表 2 的测试集结果，`predict.py` |
| 至少 2 个卷积网络 | 3 个：SimpleCNN、ResNet18、VGG11-BN |
| 学习率、优化器、层数宽度、激活函数共 10 次以上尝试 | 表 1，共 25 个配置（53 次训练：SimpleCNN 14，ResNet18 21，VGG11-BN 18） |
| 图表展示实验结果 | `docs/figures/` |
| 数据集文档 | `docs/dataset.md` |
| 每个模型一个文件夹，含结构、超参、过程、耗时、结构改动 | `docs/model/<模型名>/README.md` |
| 对比表：模型、优化器、超参、precision、recall | 表 1 和表 2 |

## 9. 完成记录（agent 在完成后填写）

- 修改和新增的文件：
  - 脚本：`src/preprocess.py`（从 `prepare_data.py` 抽出的裁剪缩放函数，只依赖 numpy 和 pillow；`prepare_data.py` 改为导入它，用新函数重新生成的缓存与原缓存逐元素相同）、`src/compare.py`、`src/package_models.py`、`src/export_onnx.py`、`src/predict.py`、`src/demo_compare.py`。
  - 产出：`models/{simplecnn,resnet18,vgg11bn}.{pt,onnx,json}`、`models/manifest.json`、`experiments/summary/{selection.json,onnx_check.json,frozen_hashes.txt}`、`docs/comparison.md`、`docs/demo_results.md`、`docs/figures/{compare_optim,compare_cost,compare_perclass,demo_compare}.png`、`demo/`（14 张外部照片，文件名为 `序号_类别.png`，另有 `labels.csv`、`original_names.csv`）。
  - 追加依赖：`onnx==1.23.2`、`onnxruntime==1.23.2`（`requirements.txt`、`docs/environment.md`）。
  - 没有修改：`experiments/` 下已有的结果文件、`protocol.json`、`split.csv`、训练缓存。
- 实测数据：
  - 默认模型：**ResNet18**（验证均值最高；其余两个模型都与它相差超过 0.1 个百分点，没有参数量更少的候选）。
  - 三个模型（测试集数字为最佳配置 3 个种子的均值 ± 标准差，仅用于报告）：
    - SimpleCNN（S00，交付 S00）：测试 accuracy 0.9887 ± 0.0020，宏平均 recall 0.9842 ± 0.0034；ONNX 2.5 MB，CPU 单张中位 0.08 毫秒；ONNX 与 PyTorch 最大 logit 差 3.8e-05，top-1 一致率 100%
    - ResNet18（R01，交付 R01_s1）：测试 accuracy 0.9904 ± 0.0022，宏平均 recall 0.9828 ± 0.0071；ONNX 44.8 MB，CPU 单张中位 5.75 毫秒；ONNX 与 PyTorch 最大 logit 差 1.1e-05，top-1 一致率 100%
    - VGG11-BN（V04，交付 V04_s2）：测试 accuracy 0.9861 ± 0.0015，宏平均 recall 0.9802 ± 0.0025；ONNX 37.5 MB，CPU 单张中位 3.01 毫秒；ONNX 与 PyTorch 最大 logit 差 1.5e-05，top-1 一致率 100%
  - 验证排名 ResNet18 > VGG11-BN > SimpleCNN，测试排名 ResNet18 > SimpleCNN > VGG11-BN，两者不一致，已写入 `docs/comparison.md`。三个模型测试 accuracy 的差距与各自的标准差同量级，文档没有据此排名。
  - 交付权重是 3 个种子里验证最高的，不是测试最好的：ResNet18 的 R01_s1 测试 0.9880，低于该模型 3 个种子的均值，文档里已写明对外报告以均值为准。
  - 外部照片 14 张（标签为人工目视判断，没有独立核对；其中 12_41.png 的底色是青蓝色，与 GTSRB 类 41 的灰白底不同，标签依据图案）：SimpleCNN 14 张中对 12 张；ResNet18 14 张中对 13 张；VGG11-BN 14 张中对 12 张。分歧集中在两张：11_32（标签类 32）SimpleCNN 和 VGG11-BN 预测成类 41，ResNet18 预测对；12_41（标签类 41）三个模型都错且预测各不相同（类 37、38、40，置信度 52.7% 到 76.8%）。同样是类 41 的灰白底照片 14_41 三个模型都对（99% 以上）。两张图案相同、底色不同，没有做控制实验，不能说底色就是原因。样本少，只作定性参考，没有混入测试集成绩。
  - `test_log.jsonl` 全程 42 条（3 + 21 + 18），本阶段没有新增。
- 遇到的问题和用户的决定：
  - 用户决定：预处理函数移到 `src/preprocess.py`（Q1 A）；`onnx`、`onnxruntime` 和 `/tmp/deploy-check` 环境由用户自己用阿里云镜像安装（Q2 B）；外部照片到 Step 7 再由用户准备（Q3 B）；N1 确认默认模型 ResNet18；外部照片的标签由 agent 目视判断，用户确认（B）。
  - 环境：`torch.onnx.export` 默认的新导出器需要 `onnxscript`，没有装，改用 `dynamo=False`。
  - 我自己犯的错：`demo_compare.py` 第一版有转义错误（语法错误，换行写成字面 `\n`），并排图最后一行被画布裁掉，都在交付前发现并修正。
  - 文献对照里的三个数字取自本 spec，没有在写作时核对原文，文档里已写明。
