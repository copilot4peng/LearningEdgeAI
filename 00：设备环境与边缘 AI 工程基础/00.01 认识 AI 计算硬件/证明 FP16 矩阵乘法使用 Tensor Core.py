import logging

import torch
from torch.profiler import ProfilerActivity, profile


logger = logging.getLogger("tensor_core_demo")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger.info("开始验证：FP16 矩阵乘法是否选择 Tensor Core 内核。")
    logger.info("说明：仅查看输出形状和数据类型不足以证明 Tensor Core 被使用。")

    if not torch.cuda.is_available():
        logger.error("未检测到可用的 CUDA GPU，请检查 PyTorch CUDA 版本和显卡驱动。")
        raise RuntimeError("需要 CUDA-enabled PyTorch 和可用的 NVIDIA GPU。")

    device = torch.device("cuda")
    properties = torch.cuda.get_device_properties(device)
    capability = torch.cuda.get_device_capability(device)
    logger.info("PyTorch 版本：%s；PyTorch CUDA 版本：%s", torch.__version__, torch.version.cuda)
    logger.info(
        "设备：%s（CUDA 设备编号：%d，计算能力：%d.%d，显存：%.2f GiB）",
        properties.name,
        device.index or 0,
        capability[0],
        capability[1],
        properties.total_memory / (1024**3),
    )

    if capability < (7, 0):
        logger.error("当前计算能力低于 7.0，不满足 Tensor Core 硬件条件。")
        raise RuntimeError("Tensor Core 需要计算能力 7.0 或更新的 GPU。")

    shape = (1024, 1024)
    logger.info("正在创建测试输入：A、B 的形状均为 %s，数据类型为 FP16，设备为 CUDA。", shape)
    a = torch.randn(shape, device=device, dtype=torch.float16)
    b = torch.randn_like(a)

    warmup_iterations = 5
    logger.info("开始预热矩阵乘法，共 %d 次。", warmup_iterations)
    for _ in range(warmup_iterations):
        torch.mm(a, b)
    torch.cuda.synchronize()
    logger.info("预热完成，CUDA 工作已同步。")

    logger.info("开始使用 PyTorch Profiler 采集单次 FP16 矩阵乘法的 CUDA 内核。")
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
        with torch.autograd.profiler.record_function("FP16 矩阵乘法"):
            result = torch.mm(a, b)
            torch.cuda.synchronize()
    logger.info("Profiler 采集完成。")

    if result.shape != shape or result.dtype != torch.float16:
        logger.error("结果校验失败：形状=%s，数据类型=%s。", result.shape, result.dtype)
        raise RuntimeError(f"矩阵乘法结果不符合预期：shape={result.shape}, dtype={result.dtype}")

    logger.info(
        "结果校验通过：形状=%s，数据类型=%s，设备=%s。",
        tuple(result.shape),
        result.dtype,
        result.device,
    )
    cuda_kernel_names = [
        event.name
        for event in profiler.events()
        if event.device_type.name == "CUDA" and "FP16 矩阵乘法" not in event.name
    ]

    if not cuda_kernel_names:
        logger.error("Profiler 没有捕获到 CUDA 内核，无法判断实际执行路径。")
        raise RuntimeError("Profiler 未捕获到 CUDA 内核。")

    logger.info("Profiler 捕获到 %d 个 CUDA 内核事件：", len(cuda_kernel_names))
    for index, name in enumerate(cuda_kernel_names, start=1):
        logger.info("  内核 %d：%s", index, name)

    tensorop_kernels = [name for name in cuda_kernel_names if "tensorop" in name.lower()]
    if tensorop_kernels:
        logger.info(
            "验证结论：捕获到名称包含 tensorop 的 CUDA 内核，当前 PyTorch 为该 FP16 矩阵乘法选择了 TensorOp 内核。"
        )
        logger.info("这比输出形状或 dtype 更能证明实际选择的执行内核；内核名称仍取决于硬件和软件版本。")
    else:
        logger.warning(
            "未在内核名称中发现 tensorop 标记。不同硬件和软件版本的命名可能不同；"
            "如需确认 Tensor Core 指令执行情况，请使用 Nsight Compute 检查硬件计数器。"
        )


if __name__ == "__main__":
    main()
