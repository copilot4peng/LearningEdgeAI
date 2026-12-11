import argparse
import logging
import statistics
import sys
from collections.abc import Callable

import torch


logger = logging.getLogger("matmul_benchmark")


def parse_arguments(
    parser: argparse.ArgumentParser,
    argv: list[str] | None = None,
) -> argparse.Namespace:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if argv is None and "ipykernel" in sys.modules:
        filtered_arguments = []
        index = 0
        ignored_connection_arguments = False
        while index < len(arguments):
            argument = arguments[index]
            if argument.startswith("--f="):
                ignored_connection_arguments = True
                index += 1
                continue
            if argument == "-f" and index + 1 < len(arguments):
                ignored_connection_arguments = True
                index += 2
                continue
            filtered_arguments.append(argument)
            index += 1
        arguments = filtered_arguments
        if ignored_connection_arguments:
            logger.info("检测到 Jupyter 内核连接参数，已忽略该参数并继续使用默认/显式测试配置。")

    return parser.parse_args(arguments)


def benchmark(
    name: str,
    left: torch.Tensor,
    right: torch.Tensor,
    matmul: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    expected_dtype: torch.dtype,
    warmup: int,
    iterations: int,
    trials: int,
) -> tuple[float, float]:
    expected_shape = (left.shape[0], right.shape[1])
    logger.info(
        "开始测试 %s：输入形状=%s x %s，输入 dtype=%s，预期输出 dtype=%s，预热=%d 次。",
        name,
        tuple(left.shape),
        tuple(right.shape),
        left.dtype,
        expected_dtype,
        warmup,
    )

    for _ in range(warmup):
        result = matmul(left, right)
    torch.cuda.synchronize()

    if result.shape != expected_shape:
        raise RuntimeError(
            f"{name} 输出形状不符合预期：得到 {result.shape}，预期 {expected_shape}"
        )
    if result.dtype != expected_dtype:
        raise RuntimeError(
            f"{name} 输出 dtype 不符合预期：得到 {result.dtype}，预期 {expected_dtype}"
        )

    trial_averages_ms = []
    for trial in range(1, trials + 1):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()
        for _ in range(iterations):
            result = matmul(left, right)
        end.record()
        end.synchronize()

        average_ms = start.elapsed_time(end) / iterations
        trial_averages_ms.append(average_ms)
        logger.info(
            "%s 第 %d/%d 轮：%d 次运算平均 %.4f ms/次。",
            name,
            trial,
            trials,
            iterations,
            average_ms,
        )

    return statistics.mean(trial_averages_ms), statistics.pstdev(trial_averages_ms)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    parser = argparse.ArgumentParser(
        description="在同一 CUDA GPU 上比较 FP32、FP16、BF16 和 INT8 矩阵乘法耗时。"
    )
    parser.add_argument("--size", type=int, default=2048, help="方阵边长，必须是 8 的倍数")
    parser.add_argument("--warmup", type=int, default=20, help="每种 dtype 的预热次数")
    parser.add_argument("--iterations", type=int, default=100, help="每轮计时的矩阵乘法次数")
    parser.add_argument("--trials", type=int, default=5, help="重复计时轮数")
    args = parse_arguments(parser, argv)
    logger.info("开始同一 GPU 上的矩阵乘法精度性能对比。")

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA GPU；本测试必须在 NVIDIA GPU 上运行。")
    if args.size <= 0 or args.size % 8 != 0:
        raise ValueError("--size 必须是大于 0 且能被 8 整除的整数。")
    if args.warmup <= 0 or args.iterations <= 0 or args.trials <= 0:
        raise ValueError("--warmup、--iterations 和 --trials 都必须大于 0。")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("当前 GPU 或 PyTorch CUDA 环境不支持 BF16，无法完成四种精度对比。")
    if not hasattr(torch, "_int_mm"):
        raise RuntimeError("当前 PyTorch 不提供 torch._int_mm，无法运行 INT8 矩阵乘法。")

    device = torch.device("cuda")
    properties = torch.cuda.get_device_properties(device)
    capability = torch.cuda.get_device_capability(device)
    logger.info(
        "GPU：%s；计算能力：%d.%d；PyTorch：%s；CUDA：%s。",
        properties.name,
        capability[0],
        capability[1],
        torch.__version__,
        torch.version.cuda,
    )
    logger.info(
        "测试配置：%d x %d 方阵；预热 %d 次；每轮计时 %d 次；共 %d 轮。",
        args.size,
        args.size,
        args.warmup,
        args.iterations,
        args.trials,
    )
    logger.info("FP32 测试关闭 TF32，避免将 TF32 计算误记为严格 FP32。")
    torch.backends.cuda.matmul.allow_tf32 = False

    results: dict[str, tuple[float, float]] = {}
    cases = (
        ("INT8", torch.int8, torch._int_mm, torch.int32),
        ("FP32", torch.float32, torch.mm, torch.float32),
        ("FP16", torch.float16, torch.mm, torch.float16),
        ("BF16", torch.bfloat16, torch.mm, torch.bfloat16),
    )

    logger.info("INT8 使用 torch._int_mm，输出为 INT32 累加结果；普通 torch.mm 在当前环境不支持 CUDA INT8。")
    for name, dtype, operation, output_dtype in cases:
        if dtype == torch.int8:
            left = torch.randint(
                -8, 8, (args.size, args.size), device=device, dtype=torch.int8
            )
            right = torch.randint_like(left, -8, 8)
        else:
            left = torch.randn((args.size, args.size), device=device, dtype=dtype)
            right = torch.randn_like(left)
        results[name] = benchmark(
            name,
            left,
            right,
            operation,
            output_dtype,
            args.warmup,
            args.iterations,
            args.trials,
        )

    fp32_average_ms = results["FP32"][0]
    logger.info("测试汇总（均值 ± 不同计时轮次的标准差）：")
    for name in ("INT8", "FP32", "FP16", "BF16"):
        average_ms, deviation_ms = results[name]
        logger.info(
            "%s：%.4f ± %.4f ms/次（相对 FP32 加速比：%.2fx）。",
            name,
            average_ms,
            deviation_ms,
            fp32_average_ms / average_ms,
        )
    logger.info("计时使用 CUDA Event；结果是当前设备和软件栈下的实测值，不代表所有 GPU。")


if __name__ == "__main__":
    main()
