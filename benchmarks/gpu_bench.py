"""Замер реальной производительности устройства: TFLOPS на матричном умножении и ПСП памяти.

Запуск:
    python -m benchmarks.gpu_bench                 # авто: cuda, если доступна
    python -m benchmarks.gpu_bench --device cpu
"""
import argparse
import json
import os
import platform
import time

import torch


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def device_info(device):
    info = {"device": str(device), "torch": torch.__version__, "python": platform.python_version()}
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        info.update({
            "gpu_name": p.name,
            "vram_gb": round(p.total_memory / 1024 ** 3, 1),
            "sm_count": p.multi_processor_count,
            "compute_capability": f"{p.major}.{p.minor}",
            "cuda": torch.version.cuda,
        })
    else:
        info["cpu"] = platform.processor() or platform.machine()
        info["threads"] = torch.get_num_threads()
    return info


def matmul_tflops(device, n=8192, dtype=torch.float32, iters=20, warmup=3):
    """Пиковые TFLOPS на квадратном GEMM n×n×n. Возвращает лучшее из измерений."""
    if device.type == "cpu" and n > 4096:
        n = 2048
        iters = max(5, iters // 4)
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)
    flops = 2 * n ** 3
    for _ in range(warmup):
        a @ b
    if device.type == "cuda":
        torch.cuda.synchronize()
    best = float("inf")
    for _ in range(iters):
        start = time.perf_counter()
        a @ b
        if device.type == "cuda":
            torch.cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    del a, b
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return flops / best / 1e12, n


def memory_bandwidth(device, size_mb=1024, iters=30):
    """Пропускная способность памяти на операции копирования: ГБ/с."""
    n = size_mb * 1024 * 1024 // 4
    x = torch.empty(n, device=device, dtype=torch.float32)
    y = torch.empty_like(x)
    for _ in range(3):
        y.copy_(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        y.copy_(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - start
    del x, y
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return (2 * n * 4 * iters) / dt / 1e9  # чтение + запись


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--out", default=None, help="куда сохранить JSON с результатами")
    args = ap.parse_args(argv)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA недоступна: запусти с --device cpu")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    results = {"info": device_info(device)}

    log(f"устройство: {results['info']}")
    print()
    print(f"{'операция':<34}{'значение':>14}")
    print("-" * 48)

    size = 8192 if device.type == "cuda" else 2048
    fp32, n = matmul_tflops(device, n=size, dtype=torch.float32)
    results["fp32_tflops"] = round(fp32, 2)
    print(f"{f'FP32/TF32 GEMM {n}×{n}':<34}{fp32:>11.2f} TFLOP/s")

    if device.type == "cuda":
        # честный FP32: тензорные ядра TF32 отключены
        torch.backends.cuda.matmul.allow_tf32 = False
        fp32_true, _ = matmul_tflops(device, n=size, dtype=torch.float32)
        torch.backends.cuda.matmul.allow_tf32 = True
        results["fp32_true_tflops"] = round(fp32_true, 2)
        print(f"{'FP32 GEMM (без TF32)':<34}{fp32_true:>11.2f} TFLOP/s")

        tf32, _ = matmul_tflops(device, n=size, dtype=torch.float32)
        bf16, _ = matmul_tflops(device, n=size, dtype=torch.bfloat16)
        fp16, _ = matmul_tflops(device, n=size, dtype=torch.float16)
        results["tf32_tflops"] = round(tf32, 2)
        results["bf16_tflops"] = round(bf16, 2)
        results["fp16_tflops"] = round(fp16, 2)
        print(f"{'TF32 GEMM (тензорные ядра)':<34}{tf32:>11.2f} TFLOP/s")
        print(f"{'BF16 GEMM (тензорные ядра)':<34}{bf16:>11.2f} TFLOP/s")
        print(f"{'FP16 GEMM (тензорные ядра)':<34}{fp16:>11.2f} TFLOP/s")

    bw = memory_bandwidth(device, size_mb=512 if device.type == "cuda" else 128)
    results["memory_gbps"] = round(bw, 1)
    print(f"{'память (копирование)':<34}{bw:>11.1f} ГБ/с")

    if device.type == "cuda":
        params = 10 ** 7
        tokens = 10 ** 9
        seconds = 6 * params * tokens / (bf16 * 1e12 * 0.35)
        results["1e7_params_1e9_tokens_hours"] = round(seconds / 3600, 2)
        print()
        print(f"прогноз по замеру (35% утилизации): 10 млн параметров × 1 млрд токенов "
              f"≈ {seconds/3600:.2f} ч")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        log(f"результаты сохранены в {args.out}")
    return results


if __name__ == "__main__":
    main()
