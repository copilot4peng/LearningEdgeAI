# 03　模型格式、ONNX 与推理基础

当训练程序退出后，留在磁盘里的数字能不能完整重现当时的预测？这一章从同一批输入出发，把模型从 Python 交给 ONNX，再交给 ONNX Runtime（ORT）的 Python 和 C++ 接口。最后你将自己制作模型转换、后端对比、精度验证三个工具，并用证据定位输出差异。

**起点**　读过 [第 02 章](<../02：PyTorch 模型开发与训练/README.md>) 的张量、模块、计算图和检查点即可。手头没有训练好的权重也可以开始。例子全部使用本地生成的数组和图像，综合项目还可以接入上一章 Demo A 的 Tiny 分类模型。

## 一、第一次学习路线

|学习轮次|阅读和操作|可以独立回答的问题|
|---|---|---|
|先读懂文件|03.01 画出计算过程，比较两种权重解释|文件名能告诉我输入怎么准备吗？|
|把计算写成图|03.02 构造、导出、检查、精简|图合法为什么仍不能在设备上跑？|
|把图交给运行时|03.03 选择执行提供程序，切换 Python/C++|哪些节点真的用到了 GPU？|
|证明结果可用|03.04 比较输入、原始输出、决策与指标|数值相近为何会得到不同框？|
|形成自己的工具|03.05 转换 → 多后端比较 → 一致性报告|怎样交付给下一位部署工程师？|

每次学习只做一节。先遮住输出段，用纸笔画图或算数。再逐行读代码，运行原样例。随后只改一个变量，记录预测与实测不一致的地方。自测题答案折叠在每篇末尾。只想快速看一次转换，可先做 03.01.01、03.02.05、03.03.06、03.04.01 和 Demo A，再补足其余内容。

## 二、准备独立的 Linux 学习目录

下面是本章采用的**教学版本组合**，避免后台 API 默认值随版本改变。它不是当前电脑的探测结果。建议 Python 3.11 或 3.12，Linux x86-64。先选择一种运行时组合。同一环境不要同时安装 onnxruntime 与 onnxruntime-gpu，两者占用相同的 Python 导入名。

```bash
cd "/home/cs/Code/LearningEdgeAI/03：模型格式、ONNX 与推理基础"
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
# 选择一组安装。以下为工作站 CUDA 12 系列示例，需要匹配的 NVIDIA 驱动、CUDA 和 cuDNN
python3 -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python3 -m pip install onnxruntime-gpu==1.22.0
```

纯 CPU 学习时用以下两行**替换**上面最后两行。GPU 版 ORT 也提供 CPU EP。CUDA 分支是否能用还要看运行环境及实际建会话结果。

```bash
python3 -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install onnxruntime==1.22.0
```

所有命令都在本章根目录运行。`python3 -m` 从该目录查找 experiments 中的模块。若把某个实验复制到别处，请一同保留它导入的公共文件。实验默认不下载数据。输出存放在 runs/，覆盖的是相应练习的输出，保留对照时换目录。

```bash
python3 -m experiments.files.lab01_weights
python3 -m experiments.common
```

第一条命令比较同一组权重的两种解释。第二条生成 runs/common/two.onnx，供 C++ 和图查看器练习。C++ 另需与架构匹配的 ONNX Runtime 头文件和动态库，安装与编译命令见 03.03.07。TensorRT EP 还有 TensorRT 的动态库依赖，缺少时按讲义用 CPU 做对照。

## 三、反复出现的两列小模型

每一行是一个样本，每个样本有两个特征。先把输入行向量与权重矩阵相乘，每个输出再加一个偏置，最后用 ReLU 把负数截到 0。这个极小的网络没有业务标签，两个输出是特征分数。下面所有数都能手算，便于分辨究竟是哪一步算错。

```text
X = [[ 2, 1],     W = [[1,-1],     b = [0.5,-0.5]
     [-1, 3]]          [2, 1]]

x ─── MatMul(x,w) ─── mm ─── Add(mm,b) ─── z ─── Relu ─── y
        ↑                       ↑
        w                       b
mm = [[4,-1],[5,4]]    z = [[4.5,-1.5],[5.5,3.5]]    y = [[4.5,0],[5.5,3.5]]
```

取第一行手算。第一个输出用 W 的第一列，2×1+1×2=4。第二个输出用第二列，2×(−1)+1×1=−1。加 b 再经过 ReLU 得 [4.5,0]。注意这里定义的是 x@W，PyTorch 的 nn.Linear 内部则是 x@weight.T。输入和输出恰好都是两列时，漏掉转置可能完全不会报形状错。

### 四层接口，遇到问题按顺序检查

|层次|它负责什么|保留的对照|
|---|---|---|
|数据|读取、颜色、尺寸、布局、归一化|原图、输入数组和尺寸记录|
|模型|结构、权重、算子语义和输出名|权重摘要、ONNX、opset|
|运行时|图优化、内核、设备和内存|ORT 版本、实际 EP、性能记录|
|应用|阈值、NMS、类别表和业务决策|分数、框、最终告警或统计|

对分类先比较 logits，再看类别。对检测先比较解码前后约定一致的张量，再比较最终框。相同形状不证明颜色、坐标系和语义一致。数值差很小也可能在决策边界翻转类别。

## 四、目录与后续章节

```text
experiments/
  common.py        手工构图、基准输入和参考输出
  torch_model.py   同一算法的 PyTorch 模型和显式 dynamo 导出
  files/           模型文件、权重、形状、批次与类型
  onnx_graph/      ONNX 模型结构和变换
  runtime/         ORT、设备、线程、Python 和 C++
  alignment/       数据管线、误差统计和分段定位
  demo_a/          模型转换与元数据
  demo_b/          同输入多后端测量
  demo_c/          对照报告与容差判断
scripts/           静态教材检查与阶段考核
```

工作站 RTX 3090 可作为 FP32 与 CUDA EP 对照平台。Jetson Xavier NX、Orin NX 按各自 JetPack 的架构和软件组合选库，先测 FP32，再检查 FP16 误差与共享内存压力。不要复制 x86 动态库或直接搬用工作站 TensorRT 引擎。RK3588 可用适配的 ARM64 CPU 运行时建立基线。调用其 NPU 需要 RKNN 工具链和目标运行时，安装 CUDA EP 并不能驱动它。第 04、05、06 章分别继续研究 CUDA、TensorRT、RKNN。

[PyTorch 安装版本](https://pytorch.org/get-started/previous-versions/) · [ONNX IR 规范](https://onnx.ai/onnx/repo-docs/IR.html) · [ORT 兼容表](https://onnxruntime.ai/docs/reference/compatibility.html) · [CUDA EP 依赖](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) · [RKNN 工具](https://github.com/airockchip/rknn-toolkit2)

## 五、逐课导航

### 03.01 模型文件的本质

- [03.01.01 模型结构与模型权重](<03.01 模型文件的本质/03.01.01 模型结构与模型权重.md>)
- [03.01.02 .pt、.pth、.onnx 的区别](<03.01 模型文件的本质/03.01.02 .pt、.pth、.onnx 的区别.md>)
- [03.01.03 模型参数与计算图](<03.01 模型文件的本质/03.01.03 模型参数与计算图.md>)
- [03.01.04 算子 Operator](<03.01 模型文件的本质/03.01.04 算子 Operator.md>)
- [03.01.05 输入输出 Tensor](<03.01 模型文件的本质/03.01.05 输入输出 Tensor.md>)
- [03.01.06 静态 Shape 与动态 Shape](<03.01 模型文件的本质/03.01.06 静态 Shape 与动态 Shape.md>)
- [03.01.07 Batch 维度](<03.01 模型文件的本质/03.01.07 Batch 维度.md>)
- [03.01.08 模型精度与数值类型](<03.01 模型文件的本质/03.01.08 模型精度与数值类型.md>)

### 03.02 ONNX 深入学习

- [03.02.01 ONNX 的设计目标](<03.02 ONNX 深入学习/03.02.01 ONNX 的设计目标.md>)
- [03.02.02 ONNX Graph](<03.02 ONNX 深入学习/03.02.02 ONNX Graph.md>)
- [03.02.03 Node、Initializer、ValueInfo](<03.02 ONNX 深入学习/03.02.03 Node、Initializer、ValueInfo.md>)
- [03.02.04 ONNX Opset](<03.02 ONNX 深入学习/03.02.04 ONNX Opset.md>)
- [03.02.05 PyTorch 导出 ONNX](<03.02 ONNX 深入学习/03.02.05 PyTorch 导出 ONNX.md>)
- [03.02.06 ONNX 模型检查](<03.02 ONNX 深入学习/03.02.06 ONNX 模型检查.md>)
- [03.02.07 动态输入尺寸](<03.02 ONNX 深入学习/03.02.07 动态输入尺寸.md>)
- [03.02.08 不支持算子问题](<03.02 ONNX 深入学习/03.02.08 不支持算子问题.md>)
- [03.02.09 图优化与算子融合](<03.02 ONNX 深入学习/03.02.09 图优化与算子融合.md>)
- [03.02.10 ONNX 模型简化](<03.02 ONNX 深入学习/03.02.10 ONNX 模型简化.md>)

### 03.03 ONNX Runtime

- [03.03.01 ONNX Runtime 架构](<03.03 ONNX Runtime/03.03.01 ONNX Runtime 架构.md>)
- [03.03.02 Execution Provider](<03.03 ONNX Runtime/03.03.02 Execution Provider.md>)
- [03.03.03 CPUExecutionProvider](<03.03 ONNX Runtime/03.03.03 CPUExecutionProvider.md>)
- [03.03.04 CUDAExecutionProvider](<03.03 ONNX Runtime/03.03.04 CUDAExecutionProvider.md>)
- [03.03.05 TensorRT Execution Provider](<03.03 ONNX Runtime/03.03.05 TensorRT Execution Provider.md>)
- [03.03.06 Session 与 Tensor 输入输出](<03.03 ONNX Runtime/03.03.06 Session 与 Tensor 输入输出.md>)
- [03.03.07 C++ API](<03.03 ONNX Runtime/03.03.07 C++ API.md>)
- [03.03.08 Python API](<03.03 ONNX Runtime/03.03.08 Python API.md>)
- [03.03.09 算子回退与性能问题](<03.03 ONNX Runtime/03.03.09 算子回退与性能问题.md>)

### 03.04 模型转换与精度验证

- [03.04.01 PyTorch 与 ONNX 输出对齐](<03.04 模型转换与精度验证/03.04.01 PyTorch 与 ONNX 输出对齐.md>)
- [03.04.02 预处理一致性](<03.04 模型转换与精度验证/03.04.02 预处理一致性.md>)
- [03.04.03 后处理一致性](<03.04 模型转换与精度验证/03.04.03 后处理一致性.md>)
- [03.04.04 数值误差](<03.04 模型转换与精度验证/03.04.04 数值误差.md>)
- [03.04.05 最大绝对误差](<03.04 模型转换与精度验证/03.04.05 最大绝对误差.md>)
- [03.04.06 平均绝对误差](<03.04 模型转换与精度验证/03.04.06 平均绝对误差.md>)
- [03.04.07 不同精度模型对比](<03.04 模型转换与精度验证/03.04.07 不同精度模型对比.md>)
- [03.04.08 转换失败问题定位](<03.04 模型转换与精度验证/03.04.08 转换失败问题定位.md>)

### 03.05 实验项目

- [Demo A 模型格式转换工具](<03.05 实验项目/Demo A 模型格式转换工具.md>)
- [Demo B 多后端推理对比](<03.05 实验项目/Demo B 多后端推理对比.md>)
- [Demo C 模型精度一致性测试工具](<03.05 实验项目/Demo C 模型精度一致性测试工具.md>)

完成三个项目后进入[阶段考核](阶段考核.md)。[文件清单与检查范围](FILES.txt)列出了对应文件。

## 附录　两份公共源码

文件 [`experiments/common.py`](experiments/common.py)

```python
"""全章公共样例。构图用 ONNX helper，推理时才导入运行时。"""
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

X = np.array([[2, 1], [-1, 3]], dtype=np.float32)
W = np.array([[1, -1], [2, 1]], dtype=np.float32)
B = np.array([0.5, -0.5], dtype=np.float32)


def build(batch="N", expose=False) -> onnx.ModelProto:
    """固定两列，批次可选。名称为 z 的中间结果可提升为输出。"""
    def info(name):
        return h.make_tensor_value_info(name, T.FLOAT, [batch, 2])

    nodes = [h.make_node("MatMul", ["x", "w"], ["mm"], name="product"),
             h.make_node("Add", ["mm", "b"], ["z"], name="bias"),
             h.make_node("Relu", ["z"], ["y"], name="positive")]
    graph = h.make_graph(nodes, "two_features", [info("x")],
                         [info("y")] + ([info("z")] if expose else []),
                         [nh.from_array(W, "w"), nh.from_array(B, "b")])
    # 手工图只使用 IR 10 的特性，独立指定标准域算子集
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=10)


def reference(x: np.ndarray) -> np.ndarray:
    return np.maximum(x @ W + B, 0)


def make_session(model=None, providers=None, options=None):
    import onnxruntime as ort
    graph = build() if model is None else model
    return ort.InferenceSession(graph.SerializeToString(), sess_options=options,
                                providers=providers or ["CPUExecutionProvider"])


def folder(name: str) -> Path:
    path = Path("runs") / name
    path.mkdir(parents=True, exist_ok=True)
    return path


if __name__ == "__main__":
    model = build()
    onnx.checker.check_model(model)
    dest = folder("common") / "two.onnx"
    onnx.save(model, dest)
    print("模型", dest, "参考输出", reference(X))
```

文件 [`experiments/torch_model.py`](experiments/torch_model.py)

```python
"""与 common.py 同参数、同运算的 PyTorch 基线。"""
import torch
from torch import nn
from experiments.common import W, B


class PairNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.from_numpy(W.copy()))
        self.b = nn.Parameter(torch.from_numpy(B.copy()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x @ self.w + self.b)


def export_pair(net: nn.Module, output, dynamic: bool = True) -> None:
    # 用批次 2 捕获。0 和 1 可能被导出器特殊化。
    example = torch.ones(2, 2, dtype=torch.float32)
    shapes = {"x": {0: torch.export.Dim("batch", min=1, max=16)}} if dynamic else None
    torch.onnx.export(net.cpu().eval(), (example,), str(output), dynamo=True,
                      input_names=["x"], output_names=["y"], opset_version=18,
                      dynamic_shapes=shapes, external_data=False)
```
