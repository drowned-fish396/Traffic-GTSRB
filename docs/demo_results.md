# 外部照片的预测（定性参考）

`demo/` 里 14 张照片，标签由人工目视判断得到（`demo/labels.csv`，没有经过独立核对）。这只是展示，**不是准确率**：样本太少，而且照片不在 GTSRB 里，不能和测试集成绩混在一起。照片只做了「整张图缩放到 32×32」，没有 ROI。

| 照片 | 标签 | SimpleCNN | ResNet18 | VGG11-BN |
|---|---|---|---|---|
| 01_18.png | 18 General caution | ✔ 18 General caution（100.0%） | ✔ 18 General caution（100.0%） | ✔ 18 General caution（100.0%） |
| 02_17.png | 17 No entry | ✔ 17 No entry（100.0%） | ✔ 17 No entry（100.0%） | ✔ 17 No entry（100.0%） |
| 03_07.png | 7 Speed limit 100 km/h | ✔ 7 Speed limit 100 km/h（99.3%） | ✔ 7 Speed limit 100 km/h（100.0%） | ✔ 7 Speed limit 100 km/h（99.9%） |
| 04_35.png | 35 Ahead only | ✔ 35 Ahead only（100.0%） | ✔ 35 Ahead only（100.0%） | ✔ 35 Ahead only（100.0%） |
| 05_27.png | 27 Pedestrians | ✔ 27 Pedestrians（100.0%） | ✔ 27 Pedestrians（100.0%） | ✔ 27 Pedestrians（100.0%） |
| 06_01.png | 1 Speed limit 30 km/h | ✔ 1 Speed limit 30 km/h（100.0%） | ✔ 1 Speed limit 30 km/h（100.0%） | ✔ 1 Speed limit 30 km/h（100.0%） |
| 07_22.png | 22 Bumpy road | ✔ 22 Bumpy road（100.0%） | ✔ 22 Bumpy road（100.0%） | ✔ 22 Bumpy road（100.0%） |
| 08_04.png | 4 Speed limit 70 km/h | ✔ 4 Speed limit 70 km/h（100.0%） | ✔ 4 Speed limit 70 km/h（100.0%） | ✔ 4 Speed limit 70 km/h（99.6%） |
| 09_13.png | 13 Yield | ✔ 13 Yield（100.0%） | ✔ 13 Yield（100.0%） | ✔ 13 Yield（100.0%） |
| 10_09.png | 9 No passing | ✔ 9 No passing（100.0%） | ✔ 9 No passing（100.0%） | ✔ 9 No passing（100.0%） |
| 11_32.png | 32 End of all speed and passing limits | ✘ 41 End of no passing（97.6%） | ✔ 32 End of all speed and passing limits（73.6%） | ✘ 41 End of no passing（77.7%） |
| 12_41.png | 41 End of no passing | ✘ 37 Go straight or left（60.1%） | ✘ 38 Keep right（52.7%） | ✘ 40 Roundabout mandatory（76.8%） |
| 13_42.png | 42 End of no passing by vehicles over 3.5 tons | ✔ 42 End of no passing by vehicles over 3.5 tons（100.0%） | ✔ 42 End of no passing by vehicles over 3.5 tons（94.5%） | ✔ 42 End of no passing by vehicles over 3.5 tons（99.9%） |
| 14_41.png | 41 End of no passing | ✔ 41 End of no passing（99.3%） | ✔ 41 End of no passing（99.8%） | ✔ 41 End of no passing（99.8%） |

**统计（仅作定性参考，样本很少）：** SimpleCNN 14 张中对 12 张；ResNet18 14 张中对 13 张；VGG11-BN 14 张中对 12 张。

**答错的情况（只列事实，不推测原因）：**
- SimpleCNN 把 11_32.png（标签 32 End of all speed and passing limits）预测成 41 End of no passing，置信度 97.6%。
- VGG11-BN 把 11_32.png（标签 32 End of all speed and passing limits）预测成 41 End of no passing，置信度 77.7%。
- SimpleCNN 把 12_41.png（标签 41 End of no passing）预测成 37 Go straight or left，置信度 60.1%。
- ResNet18 把 12_41.png（标签 41 End of no passing）预测成 38 Keep right，置信度 52.7%。
- VGG11-BN 把 12_41.png（标签 41 End of no passing）预测成 40 Roundabout mandatory，置信度 76.8%。
