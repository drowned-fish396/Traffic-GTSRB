# SimpleCNN

验证集选优：**S00**。共 12 个配置、14 次训练，累计 370.9 秒。

## 最佳配置的网络结构

输入：3×32×32。输出：43 类。可训练参数：629,291。

按模块统计（不含函数式操作）：Conv2d × 3、BatchNorm2d × 3、ReLU × 4、MaxPool2d × 3、Flatten × 1、Linear × 2、Dropout × 1

| 模块路径 | 类型与参数 |
|---|---|
| `features.0` | `Conv2d(3, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))` |
| `features.1` | `BatchNorm2d(32, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `features.2` | `ReLU(inplace=True)` |
| `features.3` | `MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)` |
| `features.4` | `Conv2d(32, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))` |
| `features.5` | `BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `features.6` | `ReLU(inplace=True)` |
| `features.7` | `MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)` |
| `features.8` | `Conv2d(64, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))` |
| `features.9` | `BatchNorm2d(128, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `features.10` | `ReLU(inplace=True)` |
| `features.11` | `MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)` |
| `classifier.0` | `Flatten(start_dim=1, end_dim=-1)` |
| `classifier.1` | `Linear(in_features=2048, out_features=256, bias=True)` |
| `classifier.2` | `ReLU(inplace=True)` |
| `classifier.3` | `Dropout(p=0.5, inplace=False)` |
| `classifier.4` | `Linear(in_features=256, out_features=43, bias=True)` |

## 超参数与训练

模型可调参数（3 个）：`{'activation': 'relu', 'width_mult': 1.0, 'blocks': 3}`。优化器：adam，学习率：0.001。
批大小 128，训练 20 轮，损失：cross_entropy, no class weights；调度：cosine annealing to 0, no warmup。每轮验证，保留验证准确率最高的最早一轮。

[指标表](results.md) · [配置汇总](results.csv) · [各次训练与时长](results_runs.csv)

## 图表

![history](../../figures/simplecnn_history.png)

![validation](../../figures/simplecnn_validation.png)

![test_confusion](../../figures/simplecnn_test_confusion.png)

![test_recall](../../figures/simplecnn_test_recall.png)

[结构修改、实验分析与局限](analysis.md)

## 复现

```bash
traffic run --model simplecnn
traffic evaluate --model simplecnn
traffic report --model simplecnn
```
