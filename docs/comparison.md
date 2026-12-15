# 模型对比

默认模型：**resnet18**。只按验证集选优，验证均值距最高值不超过 0.1 个百分点时优先参数更少的模型。

## 全部配置（验证集）

按实际种子统计均值和样本标准差；历史补跑计入展示，不参与首次选优。

| 模型 | 配置 | 优化器 | 学习率 | 超参数 | 种子数 | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|---|---|---|---|---|
| simplecnn | S00 | adam | 0.001 | weight_decay=0.0, epochs=20, batch_size=128, width_mult=1.0, blocks=3, activation=relu | 3 | 0.9939 ± 0.0010 | 0.9940 ± 0.0005 | 0.9855 ± 0.0026 | 0.9885 ± 0.0017 |
| simplecnn | S01 | adam | 0.01 | weight_decay=0.0, epochs=20, batch_size=128, width_mult=1.0, blocks=3, activation=relu | 1 | 0.9038 | 0.7777 | 0.7709 | 0.7604 |
| simplecnn | S02 | adam | 0.0001 | weight_decay=0.0, epochs=20, batch_size=128, width_mult=1.0, blocks=3, activation=relu | 1 | 0.9812 | 0.9852 | 0.9656 | 0.9722 |
| simplecnn | S03 | sgd | 0.05 | weight_decay=0.0005, momentum=0.9, epochs=20, batch_size=128, width_mult=1.0, blocks=3, activation=relu | 1 | 0.9946 | 0.9920 | 0.9866 | 0.9874 |
| simplecnn | S04 | adamw | 0.001 | weight_decay=0.01, epochs=20, batch_size=128, width_mult=1.0, blocks=3, activation=relu | 1 | 0.9949 | 0.9955 | 0.9886 | 0.9913 |
| simplecnn | S05 | adam | 0.001 | weight_decay=0.0, epochs=20, batch_size=128, width_mult=1.0, blocks=3, activation=leakyrelu | 1 | 0.9935 | 0.9946 | 0.9833 | 0.9871 |
| simplecnn | S06 | adam | 0.001 | weight_decay=0.0, epochs=20, batch_size=128, width_mult=1.0, blocks=3, activation=gelu | 1 | 0.9912 | 0.9907 | 0.9799 | 0.9837 |
| simplecnn | S07 | adam | 0.001 | weight_decay=0.0, epochs=20, batch_size=128, width_mult=0.5, blocks=3, activation=relu | 1 | 0.9890 | 0.9907 | 0.9740 | 0.9798 |
| simplecnn | S08 | adam | 0.001 | weight_decay=0.0, epochs=20, batch_size=128, width_mult=2.0, blocks=3, activation=relu | 1 | 0.9934 | 0.9927 | 0.9809 | 0.9843 |
| simplecnn | S09 | adam | 0.001 | weight_decay=0.0, epochs=20, batch_size=128, width_mult=1.0, blocks=2, activation=relu | 1 | 0.9858 | 0.9887 | 0.9738 | 0.9798 |
| simplecnn | S10 | adam | 0.001 | weight_decay=0.0, epochs=20, batch_size=128, width_mult=1.0, blocks=4, activation=relu | 1 | 0.9941 | 0.9946 | 0.9851 | 0.9879 |
| simplecnn | S11 | adam | 0.001 | weight_decay=0.0, epochs=20, batch_size=128, width_mult=1.0, blocks=3, activation=relu | 1 | 0.9949 | 0.9936 | 0.9876 | 0.9899 |
| resnet18 | R00 | adam | 0.001 | weight_decay=0.0, epochs=20, batch_size=128, stem=orig | 3 | 0.9867 ± 0.0019 | 0.9855 ± 0.0029 | 0.9739 ± 0.0034 | 0.9772 ± 0.0033 |
| resnet18 | R01 | adam | 0.001 | weight_decay=0.0, epochs=20, batch_size=128, stem=cifar | 3 | 0.9983 ± 0.0006 | 0.9983 ± 0.0002 | 0.9964 ± 0.0007 | 0.9973 ± 0.0004 |
| resnet18 | R02 | adam | 0.0003 | weight_decay=0.0, epochs=20, batch_size=128, stem=cifar | 3 | 0.9966 ± 0.0009 | 0.9954 ± 0.0025 | 0.9913 ± 0.0027 | 0.9930 ± 0.0027 |
| resnet18 | R03 | adamw | 0.001 | weight_decay=0.01, epochs=20, batch_size=128, stem=cifar | 3 | 0.9980 ± 0.0007 | 0.9983 ± 0.0007 | 0.9957 ± 0.0010 | 0.9969 ± 0.0009 |
| resnet18 | R04 | adamw | 0.0003 | weight_decay=0.01, epochs=20, batch_size=128, stem=cifar | 3 | 0.9969 ± 0.0017 | 0.9955 ± 0.0032 | 0.9925 ± 0.0048 | 0.9937 ± 0.0042 |
| resnet18 | R05 | sgd | 0.05 | weight_decay=0.0005, momentum=0.9, epochs=20, batch_size=128, stem=cifar | 3 | 0.9968 ± 0.0001 | 0.9972 ± 0.0005 | 0.9908 ± 0.0007 | 0.9936 ± 0.0006 |
| resnet18 | R06 | sgd | 0.01 | weight_decay=0.0005, momentum=0.9, epochs=20, batch_size=128, stem=cifar | 3 | 0.9918 ± 0.0004 | 0.9914 ± 0.0017 | 0.9784 ± 0.0008 | 0.9826 ± 0.0013 |
| vgg11bn | V00 | adam | 0.001 | weight_decay=0.0, epochs=20, batch_size=128 | 3 | 0.9939 ± 0.0006 | 0.9932 ± 0.0023 | 0.9878 ± 0.0014 | 0.9897 ± 0.0021 |
| vgg11bn | V01 | adam | 0.0003 | weight_decay=0.0, epochs=20, batch_size=128 | 3 | 0.9919 ± 0.0019 | 0.9928 ± 0.0022 | 0.9821 ± 0.0043 | 0.9861 ± 0.0033 |
| vgg11bn | V02 | adamw | 0.001 | weight_decay=0.01, epochs=20, batch_size=128 | 3 | 0.9925 ± 0.0012 | 0.9932 ± 0.0015 | 0.9860 ± 0.0022 | 0.9888 ± 0.0021 |
| vgg11bn | V03 | adamw | 0.0003 | weight_decay=0.01, epochs=20, batch_size=128 | 3 | 0.9929 ± 0.0012 | 0.9939 ± 0.0001 | 0.9846 ± 0.0035 | 0.9881 ± 0.0025 |
| vgg11bn | V04 | sgd | 0.05 | weight_decay=0.0005, momentum=0.9, epochs=20, batch_size=128 | 3 | 0.9945 ± 0.0006 | 0.9939 ± 0.0002 | 0.9889 ± 0.0015 | 0.9909 ± 0.0010 |
| vgg11bn | V05 | sgd | 0.01 | weight_decay=0.0005, momentum=0.9, epochs=20, batch_size=128 | 3 | 0.9910 ± 0.0007 | 0.9921 ± 0.0009 | 0.9791 ± 0.0015 | 0.9836 ± 0.0013 |

## 最佳配置（已有测试结果）

| 模型 | 配置 | 优化器 | 学习率 | 超参数 | 种子数 | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|---|---|---|---|---|
| simplecnn | S00 | adam | 0.001 | weight_decay=0.0, epochs=20, batch_size=128, width_mult=1.0, blocks=3, activation=relu | 3 | 0.9887 ± 0.0020 | 0.9852 ± 0.0019 | 0.9842 ± 0.0034 | 0.9842 ± 0.0029 |
| resnet18 | R01 | adam | 0.001 | weight_decay=0.0, epochs=20, batch_size=128, stem=cifar | 3 | 0.9904 ± 0.0022 | 0.9854 ± 0.0053 | 0.9828 ± 0.0071 | 0.9836 ± 0.0062 |
| vgg11bn | V04 | sgd | 0.05 | weight_decay=0.0005, momentum=0.9, epochs=20, batch_size=128 | 3 | 0.9861 ± 0.0015 | 0.9734 ± 0.0022 | 0.9802 ± 0.0025 | 0.9758 ± 0.0018 |

![验证准确率与参数量](figures/validation_cost.png)

[原始三模型实验的取舍、文献与演示分析](comparison_analysis.md)
