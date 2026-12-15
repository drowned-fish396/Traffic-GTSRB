# ResNet18

验证集选优：**R01**。共 7 个配置、21 次训练，累计 3877.8 秒。

## 最佳配置的网络结构

输入：3×32×32。输出：43 类。可训练参数：11,190,891。

按模块统计（不含函数式操作）：Conv2d × 20、BatchNorm2d × 20、ReLU × 9、Identity × 1、AdaptiveAvgPool2d × 1、Linear × 1

| 模块路径 | 类型与参数 |
|---|---|
| `conv1` | `Conv2d(3, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)` |
| `bn1` | `BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `relu` | `ReLU(inplace=True)` |
| `maxpool` | `Identity()` |
| `layer1.0.conv1` | `Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)` |
| `layer1.0.bn1` | `BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `layer1.0.relu` | `ReLU(inplace=True)` |
| `layer1.0.conv2` | `Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)` |
| `layer1.0.bn2` | `BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `layer1.1.conv1` | `Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)` |
| `layer1.1.bn1` | `BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `layer1.1.relu` | `ReLU(inplace=True)` |
| `layer1.1.conv2` | `Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)` |
| `layer1.1.bn2` | `BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `layer2.0.conv1` | `Conv2d(64, 128, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False)` |
| `layer2.0.bn1` | `BatchNorm2d(128, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `layer2.0.relu` | `ReLU(inplace=True)` |
| `layer2.0.conv2` | `Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)` |
| `layer2.0.bn2` | `BatchNorm2d(128, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `layer2.0.downsample.0` | `Conv2d(64, 128, kernel_size=(1, 1), stride=(2, 2), bias=False)` |
| `layer2.0.downsample.1` | `BatchNorm2d(128, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `layer2.1.conv1` | `Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)` |
| `layer2.1.bn1` | `BatchNorm2d(128, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `layer2.1.relu` | `ReLU(inplace=True)` |
| `layer2.1.conv2` | `Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)` |
| `layer2.1.bn2` | `BatchNorm2d(128, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `layer3.0.conv1` | `Conv2d(128, 256, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False)` |
| `layer3.0.bn1` | `BatchNorm2d(256, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `layer3.0.relu` | `ReLU(inplace=True)` |
| `layer3.0.conv2` | `Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)` |
| `layer3.0.bn2` | `BatchNorm2d(256, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `layer3.0.downsample.0` | `Conv2d(128, 256, kernel_size=(1, 1), stride=(2, 2), bias=False)` |
| `layer3.0.downsample.1` | `BatchNorm2d(256, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `layer3.1.conv1` | `Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)` |
| `layer3.1.bn1` | `BatchNorm2d(256, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `layer3.1.relu` | `ReLU(inplace=True)` |
| `layer3.1.conv2` | `Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)` |
| `layer3.1.bn2` | `BatchNorm2d(256, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `layer4.0.conv1` | `Conv2d(256, 512, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False)` |
| `layer4.0.bn1` | `BatchNorm2d(512, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `layer4.0.relu` | `ReLU(inplace=True)` |
| `layer4.0.conv2` | `Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)` |
| `layer4.0.bn2` | `BatchNorm2d(512, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `layer4.0.downsample.0` | `Conv2d(256, 512, kernel_size=(1, 1), stride=(2, 2), bias=False)` |
| `layer4.0.downsample.1` | `BatchNorm2d(512, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `layer4.1.conv1` | `Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)` |
| `layer4.1.bn1` | `BatchNorm2d(512, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `layer4.1.relu` | `ReLU(inplace=True)` |
| `layer4.1.conv2` | `Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)` |
| `layer4.1.bn2` | `BatchNorm2d(512, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)` |
| `avgpool` | `AdaptiveAvgPool2d(output_size=(1, 1))` |
| `fc` | `Linear(in_features=512, out_features=43, bias=True)` |

## 超参数与训练

模型可调参数（1 个）：`{'stem': 'cifar'}`。优化器：adam，学习率：0.001。
批大小 128，训练 20 轮，损失：cross_entropy, no class weights；调度：cosine annealing to 0, no warmup。每轮验证，保留验证准确率最高的最早一轮。

[指标表](results.md) · [配置汇总](results.csv) · [各次训练与时长](results_runs.csv)

## 图表

![history](../../figures/resnet18_history.png)

![validation](../../figures/resnet18_validation.png)

![test_confusion](../../figures/resnet18_test_confusion.png)

![test_recall](../../figures/resnet18_test_recall.png)

[结构修改、实验分析与局限](analysis.md)

## 复现

```bash
traffic run --model resnet18
traffic evaluate --model resnet18
traffic report --model resnet18
```
