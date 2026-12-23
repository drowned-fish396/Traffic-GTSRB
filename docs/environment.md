# 运行环境

本文记录原始 PyTorch 实验和已有 ONNX 模型的实际运行环境。当前 PaddlePaddle 迁移源码的安装说明见[根目录 README](../README.md#实验环境与目录)。

| 项 | 值 |
|---|---|
| 系统 | WSL2 (Linux 6.18, x86_64) |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，驱动支持 CUDA 13.1 |
| Python | 3.10.12 |
| 虚拟环境 | `~/envs/ai-traffic`（`uv venv ~/envs/ai-traffic --python 3.10`） |
| torch | 2.14.1+cu130 |
| torchvision | 0.29.1+cu130 |
| PyTorch 编译的 CUDA | 13.0 |

其余依赖的版本见 `pyproject.toml`。

## 安装命令

标准来源是 PyTorch 官方 cu130 索引（CUDA 13.0 低于驱动上限 13.1；cu132、cu134 超过上限，未采用）：

```bash
source ~/envs/ai-traffic/bin/activate
uv pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install -e ".[train,report,export,test]"
```

本次实际安装时，官方源下载速度约 0.4 MB/s，且 `pypi.nvidia.com` 多次超时，改用阿里云镜像加速，包版本与官方一致：

```bash
uv pip install torch==2.14.1 torchvision==0.29.1 \
  --index-url https://mirrors.aliyun.com/pytorch-wheels/cu130/ \
  --extra-index-url https://mirrors.aliyun.com/pypi/simple/ \
  --index-strategy unsafe-best-match
uv pip install -e ".[train,report,export,test]" -i https://mirrors.aliyun.com/pypi/simple/
```

## 验收

```bash
python -c "import torch,torchvision;print(torch.__version__, torchvision.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

实际输出：`2.14.1+cu130 0.29.1+cu130 13.0 True NVIDIA GeForce RTX 4060 Laptop GPU`

## ONNX 导出与部署依赖（04 阶段追加）

| 包 | 版本 | 用途 |
|---|---|---|
| onnx | 1.23.2 | 导出和检查 ONNX 模型 |
| onnxruntime | 1.23.2 | 在 CPU 上推理 ONNX 模型（`traffic predict --backend onnx`） |

随它们一起装入的依赖：protobuf 7.36.2、flatbuffers 25.12.19、coloredlogs 15.0.1、humanfriendly 10.1、ml-dtypes 0.7.0。numpy 保持 2.2.6，没有被升级。

安装命令（用阿里云 PyPI 镜像加速，版本与官方一致）：

```bash
source ~/envs/ai-traffic/bin/activate
uv pip install onnx onnxruntime -i https://mirrors.aliyun.com/pypi/simple/
```

在 WSL 里导入 onnxruntime 会打印一条 `GPU device discovery failed ... /sys/class/drm/...` 的警告，是 onnxruntime 找不到显卡设备文件，只影响设备探测，CPU 推理不受影响。

## 课程展示网页

从项目目录启动本地服务：

```bash
source ~/envs/ai-traffic/bin/activate
traffic web
```

终端显示「演示已就绪」后，在浏览器打开 `http://127.0.0.1:8000`。选择一张以单个交通标志为主体的 JPG、PNG 或 WebP（最大 10 MB），也可以在页面上按 `Ctrl+V`（Mac 上按 `⌘+V`）粘贴图片。预览后点击「开始识别」。三行结果来自 SimpleCNN、ResNet-18 和 VGG11-BN 对同一张图的 CPU 推理。展开每行可见第 2、3 名，展开「模型信息」可见训练配置。

页面下方的「43 类交通标志速查」按类别编号展示中英文名称和 `dataset/GTSRB/Meta/` 中对应的参考图。

网页使用已有的 ONNX 推理依赖、`models/` 中的模型和 `experiments/` 中对应的训练记录。依赖准备完成后可以离线运行。在终端按 `Ctrl+C` 停止服务。
