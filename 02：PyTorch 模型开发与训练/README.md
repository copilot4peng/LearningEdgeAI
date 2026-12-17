# 02　PyTorch 模型开发与训练

先拿一个像素索引追到真实内存，再拿一张图片追到类别、检测框和部署预算。最终应能回答三个问题：模型究竟学到了什么？证据来自哪些独立样本？换一块板子还需要测什么？

## 第一次上机

在 Linux 仓库根目录执行。本章使用中文全名目录，后文所有相对命令以此目录为起点。推荐在独立的 Python 3.12 虚拟环境执行，避免改动其他工程。

```bash
cd "/home/cs/Code/LearningEdgeAI/02：PyTorch 模型开发与训练"
python3 -m venv .venv
source .venv/bin/activate
# RTX 3090 工作站，驱动须支持对应 CUDA 运行时
python3 -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
# 纯 CPU 主机用下面一行替换上面的安装行
# python3 -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -r requirements.txt
python3 scripts/environment.py
python3 experiments/basics/01_tensor.py
```

若系统缺少 venv，Ubuntu 先安装与解释器对应的 python3-venv 包。无桌面机器若导入 cv2 提示 libGL.so.1，安装系统 libgl1。用 `python3 -m pip check` 排查包冲突。安装组合是可复现起点，实验范围见[交付与检查说明](FILES.txt)。已有可用环境可直接自检。NMS 应返回 [0]。驱动可见、PyTorch 构建带 CUDA、当前进程可访问设备是三个不同条件。nvcc 是编译工具，运行预编译轮子通常无需本机编译工具链。用 `CUDA_VISIBLE_DEVICES="" python3 脚本路径` 强制做 CPU 对照。

## 学习顺序与验收

|阶段|动手前先预测|留下的证据|
|---|---|---|
|02.01 张量到一次更新|一次转置会复制像素吗？|手算梯度、更新前后权重、重载输出|
|02.02 训练流程|冻结参数后验证结果还会漂移吗？|分组清单、迁移对照、损失曲线、续训结果|
|02.03 YOLOv8n 检测|640 正方形输入为什么有 8400 个位置？|各层形状、分配与解码、尺度预算|
|02.04 评估|哪一个重复框会拉低 AP？|逐框匹配、PR、延迟分位数、错例分类|
|02.05 项目|数据、模型、阈值各改变了什么？|分类权重、检测 ONNX、可复核的评估报告|

每节先遮住结果，写下形状、单位或数值，再跑文件。练习时一次只改变一个变量，把反例和解释一起留下。基础和评估小实验可离线做，数据与输出放在 runs/。综合项目先跑 A，再用 B 的验证结果驱动 C。独立练习 C 时可以生成明确标记为模拟的输入。

## 设备边界

- 3090 有独立显存。先用 FP32 和小批次建立基线，再用自动混合精度（AMP）比较吞吐、峰值、梯度和验证误差。安培架构的 Tensor Core 可加速合适的矩阵运算。FP16 指数范围小，训练常配梯度缩放，BF16 指数范围接近 FP32、有效位更少，需检查硬件和算子支持。仅转换 dtype 不保证启用高效内核。
- Xavier NX 16 GB 与 Orin NX 都要把系统、相机缓冲和推理算入共享内存预算。分别核对 JetPack、TensorRT 和目标精度，按实际功耗模式预热再测。不要照搬 x86 的 wheel 或 3090 上构建的引擎。FP16 推理不需要训练用的梯度缩放。
- RK3588 的 NPU 走 RKNN 转换与运行时。ONNX 是交换图，仍需验证算子、布局、颜色顺序、动态维、量化与后处理。INT8 校准用代表性训练分布，测试集封存；比较逐层误差及小目标召回。PyTorch 的 CUDA 路径不能直接调用该 NPU。
- 后续按仓库第 03、05、06、07、08 章把同一张图的输入数组、解码前张量、最终框作为对齐样本。跨平台验收同时记录运行时、批次、分辨率、精度、功耗模式、预处理与 NMS。

## 工程入口

```text
scripts/             自选环境检查、教材静态检查和考核辅助
experiments/
  basics/            10 个独立 Python 文件
  training/          数据、迁移与训练诊断
  yolo/              固定 Ultralytics 8.3.242 的 YOLOv8 检测
  metrics/           可手算的样本和测量程序
  demo_a/            图像分类
  demo_b/            检测训练、推理与导出
  demo_c/            评估数据到 Markdown
runs/                本机生成的缓存、数据和运行结果，不加入版本控制
```

官方核对入口：[PyTorch 安装组合](https://pytorch.org/get-started/previous-versions/) · [AMP](https://docs.pytorch.org/docs/stable/amp.html) · [Ampere](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html) · [TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/latest/) · [RKNN](https://github.com/airockchip/rknn-toolkit2) · [YOLOv8](https://docs.ultralytics.com/models/yolov8/)。

## 逐课索引

### 02.01 PyTorch 基础

- [02.01.01 Tensor 张量](<02.01 PyTorch 基础/02.01.01 Tensor 张量.md>)
- [02.01.02 Tensor Shape、Dtype、Device](<02.01 PyTorch 基础/02.01.02 Tensor Shape、Dtype、Device.md>)
- [02.01.03 CPU Tensor 与 CUDA Tensor](<02.01 PyTorch 基础/02.01.03 CPU Tensor 与 CUDA Tensor.md>)
- [02.01.04 Tensor 运算](<02.01 PyTorch 基础/02.01.04 Tensor 运算.md>)
- [02.01.05 自动求导 Autograd](<02.01 PyTorch 基础/02.01.05 自动求导 Autograd.md>)
- [02.01.06 torch.nn.Module](<02.01 PyTorch 基础/02.01.06 torch.nn.Module.md>)
- [02.01.07 forward() 与计算图](<02.01 PyTorch 基础/02.01.07 forward() 与计算图.md>)
- [02.01.08 Dataset 与 DataLoader](<02.01 PyTorch 基础/02.01.08 Dataset 与 DataLoader.md>)
- [02.01.09 Optimizer 与 Scheduler](<02.01 PyTorch 基础/02.01.09 Optimizer 与 Scheduler.md>)
- [02.01.10 Checkpoint 与模型权重](<02.01 PyTorch 基础/02.01.10 Checkpoint 与模型权重.md>)

### 02.02 模型训练流程

- [02.02.01 数据集准备](<02.02 模型训练流程/02.02.01 数据集准备.md>)
- [02.02.02 数据标注格式](<02.02 模型训练流程/02.02.02 数据标注格式.md>)
- [02.02.03 数据增强](<02.02 模型训练流程/02.02.03 数据增强.md>)
- [02.02.04 模型加载](<02.02 模型训练流程/02.02.04 模型加载.md>)
- [02.02.05 冻结与解冻网络层](<02.02 模型训练流程/02.02.05 冻结与解冻网络层.md>)
- [02.02.06 迁移学习](<02.02 模型训练流程/02.02.06 迁移学习.md>)
- [02.02.07 Fine-tuning](<02.02 模型训练流程/02.02.07 Fine-tuning.md>)
- [02.02.08 训练日志与 Loss 曲线](<02.02 模型训练流程/02.02.08 训练日志与 Loss 曲线.md>)
- [02.02.09 验证集评估](<02.02 模型训练流程/02.02.09 验证集评估.md>)
- [02.02.10 模型保存与恢复](<02.02 模型训练流程/02.02.10 模型保存与恢复.md>)

### 02.03 YOLO 深入学习

- [02.03.01 YOLO 网络结构](<02.03 YOLO 深入学习/02.03.01 YOLO 网络结构.md>)
- [02.03.02 Backbone](<02.03 YOLO 深入学习/02.03.02 Backbone.md>)
- [02.03.03 Neck](<02.03 YOLO 深入学习/02.03.03 Neck.md>)
- [02.03.04 Head](<02.03 YOLO 深入学习/02.03.04 Head.md>)
- [02.03.05 检测损失函数](<02.03 YOLO 深入学习/02.03.05 检测损失函数.md>)
- [02.03.06 标签格式与数据配置](<02.03 YOLO 深入学习/02.03.06 标签格式与数据配置.md>)
- [02.03.07 训练参数配置](<02.03 YOLO 深入学习/02.03.07 训练参数配置.md>)
- [02.03.08 模型大小与计算量](<02.03 YOLO 深入学习/02.03.08 模型大小与计算量.md>)
- [02.03.09 不同输入分辨率的影响](<02.03 YOLO 深入学习/02.03.09 不同输入分辨率的影响.md>)
- [02.03.10 小目标检测问题](<02.03 YOLO 深入学习/02.03.10 小目标检测问题.md>)

### 02.04 模型评估

- [02.04.01 训练集与测试集划分](<02.04 模型评估/02.04.01 训练集与测试集划分.md>)
- [02.04.02 混淆矩阵](<02.04 模型评估/02.04.02 混淆矩阵.md>)
- [02.04.03 PR 曲线](<02.04 模型评估/02.04.03 PR 曲线.md>)
- [02.04.04 mAP 计算](<02.04 模型评估/02.04.04 mAP 计算.md>)
- [02.04.05 模型精度与速度权衡](<02.04 模型评估/02.04.05 模型精度与速度权衡.md>)
- [02.04.06 错误样本分析](<02.04 模型评估/02.04.06 错误样本分析.md>)
- [02.04.07 数据集质量分析](<02.04 模型评估/02.04.07 数据集质量分析.md>)

### 02.05 实验项目

- [Demo A 训练自己的图像分类模型](<02.05 实验项目/Demo A 训练自己的图像分类模型.md>)
- [Demo B 训练自己的 YOLO 模型](<02.05 实验项目/Demo B 训练自己的 YOLO 模型.md>)
- [Demo C 模型评估报告生成器](<02.05 实验项目/Demo C 模型评估报告生成器.md>)

完成后按[阶段考核](阶段考核.md)复核证据，参见[交付文件清单](FILES.txt)。
