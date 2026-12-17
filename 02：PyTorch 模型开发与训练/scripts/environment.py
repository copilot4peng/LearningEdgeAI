"""本章环境自检。不需要模型、数据或网络。"""
import importlib
import platform
import shutil
import subprocess


def inspect_environment() -> None:
    print("Python", platform.python_version(), platform.machine())
    for name in ("torch", "torchvision", "numpy", "PIL", "matplotlib", "yaml",
                 "cv2", "ultralytics", "onnx", "onnxruntime"):
        try:
            module = importlib.import_module(name)
            print(name, module.__version__)
        except Exception as exc:
            print(f"{name} 导入失败：{exc}")
    for cmd in (["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"],
                ["nvcc", "--version"]):
        if shutil.which(cmd[0]):
            subprocess.run(cmd, check=False)
        else:
            print("找不到", cmd[0])
    import torch
    import torchvision

    print("PyTorch 构建所用 CUDA", torch.version.cuda, "cuDNN", torch.backends.cudnn.version())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(),
              "BF16 支持", torch.cuda.is_bf16_supported())
    # 用实际算子检查 C++ 扩展和设备兼容性。
    boxes = torch.tensor([[0., 0., 2., 2.]], device=device)
    print("设备", device, "NMS 保留", torchvision.ops.nms(boxes, boxes[:, 2], 0.5).tolist())


if __name__ == "__main__":
    inspect_environment()
