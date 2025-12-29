#!/usr/bin/env python3
"""
双模型运行脚本 - 支持 AI Core 数量限制和显存控制

用法：
  python3 run_dual_model.py \
    --model /vllm-workspace/models/Qwen3-0.6B \
    --cube-core-limit-1 10 \
    --vector-core-limit-1 20 \
    --cube-core-limit-2 10 \
    --vector-core-limit-2 20 \
    --gpu-memory-utilization-1 0.25 \
    --gpu-memory-utilization-2 0.25 \
    --enable-profiling \
    --output-dir results/raw_data
"""

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

# 添加父目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    import torch_npu
    TORCH_NPU_AVAILABLE = True
except ImportError:
    TORCH_NPU_AVAILABLE = False

from vllm import LLM, SamplingParams


def parse_args():
    parser = argparse.ArgumentParser(description="双模型 AI Core 限制和显存竞争实验")
    parser.add_argument("--model", type=str, required=True, help="模型路径")
    
    # 模型1配置
    parser.add_argument("--cube-core-limit-1", type=int, default=10,
                       help="模型1 Cube Core 数量限制 (1-20)")
    parser.add_argument("--vector-core-limit-1", type=int, default=20,
                       help="模型1 Vector Core 数量限制 (1-40)")
    parser.add_argument("--gpu-memory-utilization-1", type=float, default=0.25,
                       help="模型1 GPU 内存使用率")
    
    # 模型2配置
    parser.add_argument("--cube-core-limit-2", type=int, default=10,
                       help="模型2 Cube Core 数量限制 (1-20)")
    parser.add_argument("--vector-core-limit-2", type=int, default=20,
                       help="模型2 Vector Core 数量限制 (1-40)")
    parser.add_argument("--gpu-memory-utilization-2", type=float, default=0.25,
                       help="模型2 GPU 内存使用率")
    
    # 通用配置
    parser.add_argument("--max-model-len", type=int, default=512,
                       help="最大序列长度")
    parser.add_argument("--prompt-1", type=str, nargs="+",
                       default=["Hello, my name is", "The future of AI is"],
                       help="模型1测试 prompt 列表")
    parser.add_argument("--prompt-2", type=str, nargs="+",
                       default=["What is machine learning?", "Explain quantum computing"],
                       help="模型2测试 prompt 列表")
    parser.add_argument("--max-new-tokens", type=int, default=16,
                       help="最大生成 token 数")
    parser.add_argument("--repeat", type=int, default=10,
                       help="重复次数（用于统计）")
    parser.add_argument("--warmup", type=int, default=2,
                       help="预热次数")
    parser.add_argument("--enable-profiling", action="store_true",
                       help="启用 profiling 数据采集")
    parser.add_argument("--output-dir", type=str, default="results/raw_data",
                       help="输出目录")
    parser.add_argument("--experiment-id", type=str, default=None,
                       help="实验 ID（用于标识）")
    return parser.parse_args()


def generate_experiment_id(cube1, vector1, mem1, cube2, vector2, mem2):
    """生成实验 ID"""
    return f"m1_cube{cube1}_vec{vector1}_mem{mem1:.2f}_m2_cube{cube2}_vec{vector2}_mem{mem2:.2f}"


def cleanup_memory(device_id: int = 0, wait_seconds: int = 5):
    """
    清理显存
    
    Args:
        device_id: NPU 设备 ID
        wait_seconds: 等待时间（秒），用于等待worker进程退出
    """
    if TORCH_NPU_AVAILABLE:
        try:
            torch_npu.npu.set_device(device_id)
            torch_npu.npu.empty_cache()
            torch_npu.npu.reset_peak_memory_stats()
            gc.collect()
            
            # 等待一段时间，让worker进程有时间退出
            if wait_seconds > 0:
                print(f"  等待 {wait_seconds} 秒，确保worker进程退出...")
                time.sleep(wait_seconds)
                
                # 再次清理
                torch_npu.npu.empty_cache()
                gc.collect()
                
                # 检查可用显存
                free_mem, total_mem = torch_npu.npu.mem_get_info(device_id)
                free_gb = free_mem / (1024 ** 3)
                total_gb = total_mem / (1024 ** 3)
                print(f"  当前可用显存: {free_gb:.2f} GB / {total_gb:.2f} GB ({free_gb/total_gb*100:.1f}%)")
        except Exception as e:
            print(f"⚠️  清理显存时出现异常: {e}")


def run_single_llm(args, model_id, cube_limit, vector_limit, mem_util, prompts):
    """运行单个 LLM 实例"""
    # 环境变量设置
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_USE_MODELSCOPE", "True")
    
    # 清理显存（确保有足够的可用显存）
    if model_id > 1:
        print(f"\n[模型{model_id}] 清理显存...")
        cleanup_memory(wait_seconds=0)  # 不等待，因为已经在模型1清理时等待过了
    
    # 配置资源限制
    additional_config = {
        "device_res_limit_config": {
            "enabled": True,
            "type": 0,  # Cube Core
            "value": cube_limit,
        }
    }
    
    print(f"\n[模型{model_id}] 初始化 LLM ...")
    print(f"  Cube Core 限制: {cube_limit}")
    print(f"  Vector Core 限制: {vector_limit}")
    print(f"  显存使用率: {mem_util}")
    
    llm = LLM(
        model=args.model,
        dtype="float16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=mem_util,
        trust_remote_code=True,
        additional_config=additional_config,
    )
    
    sampling_params = SamplingParams(
        temperature=0.8,
        top_p=0.95,
        max_tokens=args.max_new_tokens,
    )
    
    # 预热
    print(f"[模型{model_id}] 预热 ({args.warmup} 次) ...")
    for i in range(args.warmup):
        llm.generate(prompts, sampling_params)
    
    # 正式测试
    print(f"[模型{model_id}] 正式测试 ({args.repeat} 次) ...")
    latencies = []
    throughputs = []
    
    for i in range(args.repeat):
        t0 = time.time()
        outputs = llm.generate(prompts, sampling_params)
        t1 = time.time()
        
        latency = t1 - t0
        throughput = len(prompts) / latency if latency > 0 else 0.0
        
        latencies.append(latency)
        throughputs.append(throughput)
        
        print(f"  [{i+1}/{args.repeat}] latency={latency:.3f}s, throughput={throughput:.2f} req/s")
    
    # 统计结果
    avg_latency = sum(latencies) / len(latencies)
    avg_throughput = sum(throughputs) / len(throughputs)
    min_latency = min(latencies)
    max_latency = max(latencies)
    p50_latency = sorted(latencies)[len(latencies) // 2]
    p95_latency = sorted(latencies)[int(len(latencies) * 0.95)]
    p99_latency = sorted(latencies)[int(len(latencies) * 0.99)]
    
    return {
        "model_id": model_id,
        "cube_core_limit": cube_limit,
        "vector_core_limit": vector_limit,
        "gpu_memory_utilization": mem_util,
        "metrics": {
            "avg_latency_s": avg_latency,
            "avg_throughput_req_per_sec": avg_throughput,
            "min_latency_s": min_latency,
            "max_latency_s": max_latency,
            "p50_latency_s": p50_latency,
            "p95_latency_s": p95_latency,
            "p99_latency_s": p99_latency,
            "latencies_s": latencies,
            "throughputs_req_per_sec": throughputs,
        },
    }
    
    # 返回LLM实例，但不在结果中保存（避免序列化问题）
    return result, llm


def main():
    args = parse_args()
    
    # 生成实验 ID
    exp_id = args.experiment_id or generate_experiment_id(
        args.cube_core_limit_1, args.vector_core_limit_1, args.gpu_memory_utilization_1,
        args.cube_core_limit_2, args.vector_core_limit_2, args.gpu_memory_utilization_2
    )
    
    print("=" * 60)
    print(f"实验 ID: {exp_id}")
    print("=" * 60)
    print("模型1配置:")
    print(f"  Cube Core: {args.cube_core_limit_1}, Vector Core: {args.vector_core_limit_1}")
    print(f"  显存使用率: {args.gpu_memory_utilization_1}")
    print("模型2配置:")
    print(f"  Cube Core: {args.cube_core_limit_2}, Vector Core: {args.vector_core_limit_2}")
    print(f"  显存使用率: {args.gpu_memory_utilization_2}")
    total_mem_util = args.gpu_memory_utilization_1 + args.gpu_memory_utilization_2
    print(f"总显存使用率: {total_mem_util:.2f}")
    print("=" * 60)
    
    # 检查显存使用率是否合理
    if total_mem_util > 0.8:
        print("\n⚠️  警告：总显存使用率较高，可能导致第二个模型启动失败。")
        print("   建议：")
        print(f"   1. 降低每个模型的显存使用率（当前: {args.gpu_memory_utilization_1} + {args.gpu_memory_utilization_2}）")
        print("   2. 使用 controller_dual.py 脚本进行真正的并行运行")
        print("   3. 使用显存管理API预先分配显存，限制每个模型的可用显存\n")
    
    # 注意：由于 vLLM 的架构，两个 LLM 实例需要在不同的进程中运行
    # 这里我们顺序运行，实际的双模型并行需要通过 controller 脚本实现
    # 本脚本主要用于单次测试，批量实验请使用 controller_dual.py
    
    print("\n⚠️  注意：本脚本顺序运行两个模型。")
    print("   对于真正的并行执行，请使用 controller_dual.py 脚本。")
    print("   本脚本主要用于验证配置和单次测试。\n")
    
    # 运行模型1
    print("\n" + "=" * 60)
    print("运行模型1")
    print("=" * 60)
    result1, llm1 = run_single_llm(
        args, 1,
        args.cube_core_limit_1, args.vector_core_limit_1, args.gpu_memory_utilization_1,
        args.prompt_1
    )
    
    # 清理模型1的显存
    print("\n[模型1] 释放显存...")
    try:
        # 删除LLM实例，这会触发worker进程退出
        del llm1
        gc.collect()
        
        # 清理显存并等待worker进程完全退出
        cleanup_memory(wait_seconds=8)  # 等待8秒，确保worker进程完全退出
        print("[模型1] ✅ 显存已释放")
    except Exception as e:
        print(f"[模型1] ⚠️  释放显存时出现异常: {e}")
        import traceback
        traceback.print_exc()
    
    # 运行模型2（在模型1之后）
    print("\n" + "=" * 60)
    print("运行模型2")
    print("=" * 60)
    result2, llm2 = run_single_llm(
        args, 2,
        args.cube_core_limit_2, args.vector_core_limit_2, args.gpu_memory_utilization_2,
        args.prompt_2
    )
    
    # 清理模型2的显存
    print("\n[模型2] 释放显存...")
    try:
        del llm2
        cleanup_memory()
        print("[模型2] ✅ 显存已释放")
    except Exception as e:
        print(f"[模型2] ⚠️  释放显存时出现异常: {e}")
    
    # 保存结果
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    result = {
        "experiment_id": exp_id,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model1": {
            "cube_core_limit": args.cube_core_limit_1,
            "vector_core_limit": args.vector_core_limit_1,
            "gpu_memory_utilization": args.gpu_memory_utilization_1,
            "metrics": result1["metrics"],
        },
        "model2": {
            "cube_core_limit": args.cube_core_limit_2,
            "vector_core_limit": args.vector_core_limit_2,
            "gpu_memory_utilization": args.gpu_memory_utilization_2,
            "metrics": result2["metrics"],
        },
        "total_memory_utilization": args.gpu_memory_utilization_1 + args.gpu_memory_utilization_2,
    }
    
    output_file = output_dir / f"{exp_id}.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    print("\n" + "=" * 60)
    print("实验结果汇总")
    print("=" * 60)
    print(f"模型1 - 平均延迟: {result1['metrics']['avg_latency_s']:.3f}s, "
          f"吞吐量: {result1['metrics']['avg_throughput_req_per_sec']:.2f} req/s")
    print(f"模型2 - 平均延迟: {result2['metrics']['avg_latency_s']:.3f}s, "
          f"吞吐量: {result2['metrics']['avg_throughput_req_per_sec']:.2f} req/s")
    print(f"\n✅ 结果已保存到: {output_file}")


if __name__ == "__main__":
    main()

