# 验证集结果

多种子显示均值 ± 样本标准差。发散配置不参与选优。

| 模型 | 配置 | 优化器 | 学习率 | 超参数 | 种子数 | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|---|---|---|---|---|
| resnet18 | R00 | adam | 0.001 | weight_decay=0.0, epochs=20, batch_size=128, stem=orig | 3 | 0.9867 ± 0.0019 | 0.9855 ± 0.0029 | 0.9739 ± 0.0034 | 0.9772 ± 0.0033 |
| resnet18 | R01 | adam | 0.001 | weight_decay=0.0, epochs=20, batch_size=128, stem=cifar | 3 | 0.9983 ± 0.0006 | 0.9983 ± 0.0002 | 0.9964 ± 0.0007 | 0.9973 ± 0.0004 |
| resnet18 | R02 | adam | 0.0003 | weight_decay=0.0, epochs=20, batch_size=128, stem=cifar | 3 | 0.9966 ± 0.0009 | 0.9954 ± 0.0025 | 0.9913 ± 0.0027 | 0.9930 ± 0.0027 |
| resnet18 | R03 | adamw | 0.001 | weight_decay=0.01, epochs=20, batch_size=128, stem=cifar | 3 | 0.9980 ± 0.0007 | 0.9983 ± 0.0007 | 0.9957 ± 0.0010 | 0.9969 ± 0.0009 |
| resnet18 | R04 | adamw | 0.0003 | weight_decay=0.01, epochs=20, batch_size=128, stem=cifar | 3 | 0.9969 ± 0.0017 | 0.9955 ± 0.0032 | 0.9925 ± 0.0048 | 0.9937 ± 0.0042 |
| resnet18 | R05 | sgd | 0.05 | weight_decay=0.0005, momentum=0.9, epochs=20, batch_size=128, stem=cifar | 3 | 0.9968 ± 0.0001 | 0.9972 ± 0.0005 | 0.9908 ± 0.0007 | 0.9936 ± 0.0006 |
| resnet18 | R06 | sgd | 0.01 | weight_decay=0.0005, momentum=0.9, epochs=20, batch_size=128, stem=cifar | 3 | 0.9918 ± 0.0004 | 0.9914 ± 0.0017 | 0.9784 ± 0.0008 | 0.9826 ± 0.0013 |

## 测试集结果（仅展示已有记录）

| 模型 | 配置 | 优化器 | 学习率 | 超参数 | 种子数 | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|---|---|---|---|---|
| resnet18 | R00 | adam | 0.001 | weight_decay=0.0, epochs=20, batch_size=128, stem=orig | 3 | 0.9703 ± 0.0044 | 0.9489 ± 0.0098 | 0.9486 ± 0.0068 | 0.9461 ± 0.0047 |
| resnet18 | R01 | adam | 0.001 | weight_decay=0.0, epochs=20, batch_size=128, stem=cifar | 3 | 0.9904 ± 0.0022 | 0.9854 ± 0.0053 | 0.9828 ± 0.0071 | 0.9836 ± 0.0062 |
| resnet18 | R02 | adam | 0.0003 | weight_decay=0.0, epochs=20, batch_size=128, stem=cifar | 3 | 0.9876 ± 0.0013 | 0.9826 ± 0.0036 | 0.9769 ± 0.0048 | 0.9790 ± 0.0044 |
| resnet18 | R03 | adamw | 0.001 | weight_decay=0.01, epochs=20, batch_size=128, stem=cifar | 3 | 0.9904 ± 0.0015 | 0.9869 ± 0.0016 | 0.9861 ± 0.0006 | 0.9858 ± 0.0012 |
| resnet18 | R04 | adamw | 0.0003 | weight_decay=0.01, epochs=20, batch_size=128, stem=cifar | 3 | 0.9879 ± 0.0014 | 0.9845 ± 0.0019 | 0.9784 ± 0.0002 | 0.9805 ± 0.0004 |
| resnet18 | R05 | sgd | 0.05 | weight_decay=0.0005, momentum=0.9, epochs=20, batch_size=128, stem=cifar | 3 | 0.9868 ± 0.0028 | 0.9771 ± 0.0041 | 0.9780 ± 0.0070 | 0.9768 ± 0.0057 |
| resnet18 | R06 | sgd | 0.01 | weight_decay=0.0005, momentum=0.9, epochs=20, batch_size=128, stem=cifar | 3 | 0.9776 ± 0.0061 | 0.9663 ± 0.0089 | 0.9628 ± 0.0073 | 0.9633 ± 0.0083 |
