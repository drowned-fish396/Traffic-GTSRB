# VGG11-BN

验证集选优：**V04**。共 6 个配置、18 次训练，累计 1637.4 秒。

## 最佳配置的网络结构

输入：3×32×32。输出：43 类。可训练参数：9,368,363。

按模块统计（不含函数式操作）：Conv2d × 8、BatchNorm2d × 8、ReLU × 9、MaxPool2d × 5、Flatten × 1、Linear × 2、Dropout × 1

| 模块路径 | 类型与参数 |
|---|---|
| `0.0` | `Conv2d(3, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))` |
| `0.1` | `BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `0.2` | `ReLU(inplace=True)` |
| `0.3` | `MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)` |
| `0.4` | `Conv2d(64, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))` |
| `0.5` | `BatchNorm2d(128, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `0.6` | `ReLU(inplace=True)` |
| `0.7` | `MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)` |
| `0.8` | `Conv2d(128, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))` |
| `0.9` | `BatchNorm2d(256, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `0.10` | `ReLU(inplace=True)` |
| `0.11` | `Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))` |
| `0.12` | `BatchNorm2d(256, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `0.13` | `ReLU(inplace=True)` |
| `0.14` | `MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)` |
| `0.15` | `Conv2d(256, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))` |
| `0.16` | `BatchNorm2d(512, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `0.17` | `ReLU(inplace=True)` |
| `0.18` | `Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))` |
| `0.19` | `BatchNorm2d(512, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `0.20` | `ReLU(inplace=True)` |
| `0.21` | `MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)` |
| `0.22` | `Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))` |
| `0.23` | `BatchNorm2d(512, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `0.24` | `ReLU(inplace=True)` |
| `0.25` | `Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))` |
| `0.26` | `BatchNorm2d(512, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `0.27` | `ReLU(inplace=True)` |
| `0.28` | `MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)` |
| `1` | `Flatten(start_dim=1, end_dim=-1)` |
| `2` | `Linear(in_features=512, out_features=256, bias=True)` |
| `3` | `ReLU(inplace=True)` |
| `4` | `Dropout(p=0.5, inplace=False)` |
| `5` | `Linear(in_features=256, out_features=43, bias=True)` |

## 超参数与训练

模型可调参数（0 个）：`{}`。优化器：sgd，学习率：0.05。
批大小 128，训练 20 轮，损失：cross_entropy, no class weights；调度：cosine annealing to 0, no warmup。每轮验证，保留验证准确率最高的最早一轮。

[指标表](results.md) · [配置汇总](results.csv) · [各次训练与时长](results_runs.csv)

## 图表

![history](../../figures/vgg11bn_history.png)

![validation](../../figures/vgg11bn_validation.png)

![test_confusion](../../figures/vgg11bn_test_confusion.png)

![test_recall](../../figures/vgg11bn_test_recall.png)

[结构修改、实验分析与局限](analysis.md)

## 复现

```bash
traffic run --model vgg11bn
traffic evaluate --model vgg11bn
traffic report --model vgg11bn
```
