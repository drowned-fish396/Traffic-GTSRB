# 验证集结果

多种子显示均值 ± 样本标准差。发散配置不参与选优。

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

## 测试集结果（仅展示已有记录）

| 模型 | 配置 | 优化器 | 学习率 | 超参数 | 种子数 | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|---|---|---|---|---|
| simplecnn | S00 | adam | 0.001 | weight_decay=0.0, epochs=20, batch_size=128, width_mult=1.0, blocks=3, activation=relu | 3 | 0.9887 ± 0.0020 | 0.9852 ± 0.0019 | 0.9842 ± 0.0034 | 0.9842 ± 0.0029 |
