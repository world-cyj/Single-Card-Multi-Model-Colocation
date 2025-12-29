#!/usr/bin/env python3
"""
基于 vLLM-Ascend worker 的资源限制测试（验证 worker 里的 ACL API 调用）

目标：
- 不直接调用 acl.rt.set_device_res_limit，而是通过 vLLM 的 worker 初始化路径：
    NPUWorker._init_device() -> set_device_res_limit(...)
- 通过高负载 LLM 推理，让 AICore 有明显占用，便于用 npu-smi 观察
"""

import os
import sys
import time
import argparse
from typing import List

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_USE_MODELSCOPE", "True")

from vllm import LLM, SamplingParams  # type: ignore


def build_additional_config(cube_limit: int) -> dict:
    """
    构造 additional_config，使得 AscendConfig 里:
      device_res_limit_enabled = True
      device_res_limit_type = 0 (Cube Core)
      device_res_limit_value = cube_limit
    然后由 worker_v1.NPUWorker._init_device 调用 set_device_res_limit(...)
    """
    return {
        "device_res_limit_config": {
            "enabled": True,
            "type": 0,       # ACL_RT_DEV_RES_CUBE_CORE
            "value": cube_limit,
        }
    }


def run_llm_load(
    model: str,
    cube_limit: int,
    gpu_memory_utilization: float,
    max_model_len: int,
    repeat: int,
    warmup: int,
    emit_metrics_json: str | None = None,
) -> None:
    """跑一段高负载 LLM 推理，用于观察 AICore 利用率 & 延迟/吞吐指标。"""
    print("=" * 60)
    print("基于 worker 的 Device Resource Limit 测试")
    print("=" * 60)
    print(f"模型: {model}")
    print(f"Cube Core 限制: {cube_limit}")
    print(f"gpu_memory_utilization: {gpu_memory_utilization}")
    print(f"max_model_len: {max_model_len}")
    print(f"warmup: {warmup}, repeat: {repeat}")
    print("=" * 60)
    print(f"当前进程 PID: {os.getpid()}")
    print("请在另一个终端中使用:")
    print("  npu-smi info -i 0 -t usages")
    print("持续观察 AICore(%) 变化")
    print("=" * 60)

    additional_config = build_additional_config(cube_limit)

    print("\n[1/3] 初始化 LLM（worker 内部会设置设备资源限制）...")
    llm = LLM(
        model=model,
        dtype="float16",
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        trust_remote_code=True,
        additional_config=additional_config,
    )
    print("✅ LLM 初始化成功")

    sampling_params = SamplingParams(
        temperature=0.8,
        top_p=0.95,
        max_tokens=32,
    )

    # 构造一批 prompts，保证有一定 batch 大小
    base_prompts: List[str] = [
        "介绍一下大模型和小模型的区别。",
        "Explain what NPU AICore resource limiting is and why it is useful.",
        "写一段关于昇腾 910B3 单卡多模型共卡部署的技术说明。",
        "Describe how to run multiple LLM instances on a single Ascend NPU.",
    ]
    prompts = base_prompts * 4  # 扩大 batch

    # 预热
    print("\n[2/3] 预热 ...")
    for i in range(warmup):
        print(f"  warmup {i+1}/{warmup} ...", flush=True)
        _ = llm.generate(prompts, sampling_params)

    # 正式高负载测试
    print("\n[3/3] 高负载测试（用于统计延迟/吞吐） ...")
    latencies: list[float] = []
    throughputs: list[float] = []
    batch_size = len(prompts)

    for i in range(repeat):
        print(f"\n  [{i+1}/{repeat}] 批量 generate 中（batch={batch_size}）...", flush=True)
        t0 = time.time()
        _ = llm.generate(prompts, sampling_params)
        t1 = time.time()
        latency = t1 - t0  # 秒
        latencies.append(latency)
        throughput = batch_size / latency if latency > 0 else 0.0  # req/s
        throughputs.append(throughput)
        print(f"    本轮耗时: {latency:.3f} s, 吞吐: {throughput:.2f} req/s", flush=True)

    # 统计指标
    lat_sorted = sorted(latencies)
    avg_latency = sum(latencies) / len(latencies)
    avg_throughput = sum(throughputs) / len(throughputs)
    p50 = lat_sorted[len(lat_sorted) // 2]
    p95 = lat_sorted[int(len(lat_sorted) * 0.95)]

    print("\n测试结束（limited 模式统计）：")
    print(f"  批大小: {batch_size}")
    print(f"  平均批次延迟: {avg_latency:.3f} s")
    print(f"  平均吞吐: {avg_throughput:.2f} req/s")
    print(f"  P50 延迟: {p50:.3f} s, P95 延迟: {p95:.3f} s")
    print("\n此过程中请对比两种模式 (baseline / limited) 的延迟/吞吐 和 AICore(%)，")
    print("以验证 worker 内的 ACL 设备资源限制是否生效。")

    # 可选：输出 JSON 指标，便于画曲线
    if emit_metrics_json:
        import json
        metrics = {
            "mode": "limited",
            "cube_limit": cube_limit,
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_model_len": max_model_len,
            "batch_size": batch_size,
            "repeat": repeat,
            "latencies_s": latencies,
            "throughputs_req_per_s": throughputs,
            "avg_latency_s": avg_latency,
            "avg_throughput_req_per_s": avg_throughput,
            "p50_latency_s": p50,
            "p95_latency_s": p95,
        }
        with open(emit_metrics_json, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"\n✅ 指标已写入: {emit_metrics_json}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="基于 vLLM worker 的 Device Resource Limit 测试",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "mode",
        type=str,
        nargs="?",
        default="baseline",
        choices=["baseline", "limited"],
        help="测试模式：baseline (不启用限制) 或 limited (启用 Cube Core 限制)",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="模型路径或 HuggingFace 模型 ID，如 /vllm-workspace/models/Qwen3-0.6B 或 Qwen/Qwen3-0.6B",
    )
    parser.add_argument(
        "--cube-limit",
        type=int,
        default=10,
        help="Cube Core 限制（仅 limited 模式生效，1-20，10 约等于 50%）",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.3,
        help="vLLM 的 gpu_memory_utilization 参数",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=512,
        help="最大模型长度",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="预热轮数",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=10,
        help="高负载测试轮数",
    )
    parser.add_argument(
        "--emit-metrics-json",
        type=str,
        default=None,
        help="将延迟/吞吐等指标写入指定 JSON 文件，便于画曲线",
    )

    args = parser.parse_args()

    if args.mode == "baseline":
        # baseline：不启用资源限制，相当于 full Cube Core
        cube_limit = 0  # 0 表示不启用限制（AscendConfig 中 enabled=False）
        print("当前模式：baseline（不启用 Cube Core 限制）")
        # 通过 additional_config 不开启限制：直接不传 device_res_limit_config
        # 为了逻辑简单，这里直接调 run_llm_load，但 cube_limit=0 时 additional_config 中 enabled=True,value=0
        # 实际上可以运行一次 limited 和一次 baseline 对比 AICore(%)。
    else:
        cube_limit = args.cube_limit
        print("当前模式：limited（启用 Cube Core 限制）")

    if args.mode == "baseline":
        # baseline 版本：不带 device_res_limit_config
        print("=" * 60)
        print("Baseline 模式：不启用 device_res_limit_config")
        print("=" * 60)
        llm = LLM(
            model=args.model,
            dtype="float16",
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            trust_remote_code=True,
        )
        sampling_params = SamplingParams(
            temperature=0.8,
            top_p=0.95,
            max_tokens=32,
        )
        base_prompts = [
            "介绍一下大模型和小模型的区别。",
            "Explain what NPU AICore resource limiting is and why it is useful.",
            "写一段关于昇腾 910B3 单卡多模型共卡部署的技术说明。",
            "Describe how to run multiple LLM instances on a single Ascend NPU.",
        ]
        prompts = base_prompts * 4
        print(f"当前进程 PID: {os.getpid()}")
        print("在另一个终端运行: npu-smi info -i 0 -t usages 观察 AICore(%)")
        print("\n预热 ...")
        for i in range(args.warmup):
            _ = llm.generate(prompts, sampling_params)
        print("\n高负载测试（baseline 模式统计） ...")
        latencies: list[float] = []
        throughputs: list[float] = []
        batch_size = len(prompts)

        for i in range(args.repeat):
            t0 = time.time()
            _ = llm.generate(prompts, sampling_params)
            t1 = time.time()
            latency = t1 - t0
            latencies.append(latency)
            throughput = batch_size / latency if latency > 0 else 0.0
            throughputs.append(throughput)
            print(f"  [{i+1}/{args.repeat}] 批次耗时: {latency:.3f} s, 吞吐: {throughput:.2f} req/s")

        lat_sorted = sorted(latencies)
        avg = sum(latencies) / len(latencies)
        avg_tp = sum(throughputs) / len(throughputs)
        p50 = lat_sorted[len(lat_sorted) // 2]
        p95 = lat_sorted[int(len(lat_sorted) * 0.95)]
        print("\nBaseline 模式统计：")
        print(f"  批大小: {batch_size}")
        print(f"  平均批次延迟: {avg:.3f} s")
        print(f"  平均吞吐: {avg_tp:.2f} req/s")
        print(f"  P50 延迟: {p50:.3f} s, P95 延迟: {p95:.3f} s")

        if args.emit_metrics_json:
            import json
            metrics = {
                "mode": "baseline",
                "cube_limit": 0,
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "max_model_len": args.max_model_len,
                "batch_size": batch_size,
                "repeat": args.repeat,
                "latencies_s": latencies,
                "throughputs_req_per_s": throughputs,
                "avg_latency_s": avg,
                "avg_throughput_req_per_s": avg_tp,
                "p50_latency_s": p50,
                "p95_latency_s": p95,
            }
            with open(args.emit_metrics_json, "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False)
            print(f"\n✅ 指标已写入: {args.emit_metrics_json}")
    else:
        # limited 模式：通过 worker 的 additional_config 设置资源限制
        run_llm_load(
            model=args.model,
            cube_limit=cube_limit,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            repeat=args.repeat,
            warmup=args.warmup,
            emit_metrics_json=args.emit_metrics_json,
        )


if __name__ == "__main__":
    main()


