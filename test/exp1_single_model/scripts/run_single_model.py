#!/usr/bin/env python3
"""
单模型运行脚本 - 支持 AI Core 数量限制和 Profiling

用法：
  python3 run_single_model.py \
    --model /vllm-workspace/models/Qwen3-0.6B \
    --cube-core-limit 10 \
    --vector-core-limit 20 \
    --enable-profiling \
    --output-dir results/raw_data
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

# 添加父目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from vllm import LLM, SamplingParams

# 导入显存管理工具
from memory_manager import MemoryManager, allocate_memory_for_experiment

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def parse_args():
    parser = argparse.ArgumentParser(description="单模型 AI Core 限制实验")
    parser.add_argument("--model", type=str, required=True, help="模型路径")
    parser.add_argument("--cube-core-limit", type=int, default=20,
                       help="Cube Core 数量限制 (1-20)")
    parser.add_argument("--vector-core-limit", type=int, default=40,
                       help="Vector Core 数量限制 (1-40)")
    parser.add_argument("--max-model-len", type=int, default=512,
                       help="最大序列长度")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.3,
                       help="GPU 内存使用率")
    parser.add_argument("--reserve-memory-gb", type=float, default=0.0,
                       help="预分配显存大小（GB），用于控制显存容量")
    parser.add_argument("--memory-chunk-size-gb", type=float, default=1.0,
                       help="显存分配块大小（GB），默认 1GB")
    parser.add_argument("--prompt", type=str, nargs="+",
                       default=["Hello, my name is", "The future of AI is"],
                       help="测试 prompt 列表")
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


def generate_experiment_id(cube_limit, vector_limit):
    """生成实验 ID"""
    return f"cube{cube_limit}_vector{vector_limit}"


def main():
    args = parse_args()
    
    # 环境变量设置
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_USE_MODELSCOPE", "True")
    
    # 生成实验 ID
    exp_id = args.experiment_id or generate_experiment_id(
        args.cube_core_limit, args.vector_core_limit
    )
    
    print("=" * 60)
    print(f"实验 ID: {exp_id}")
    print(f"Cube Core 限制: {args.cube_core_limit}")
    print(f"Vector Core 限制: {args.vector_core_limit}")
    if args.reserve_memory_gb > 0:
        print(f"预分配显存: {args.reserve_memory_gb} GB")
    print("=" * 60)
    
    # 预分配显存（如果指定）
    memory_manager = None
    if args.reserve_memory_gb > 0:
        print(f"\n[0/4] 预分配显存 {args.reserve_memory_gb} GB ...")
        try:
            memory_manager = allocate_memory_for_experiment(
                args.reserve_memory_gb,
                device_id=0,
                chunk_size_gb=args.memory_chunk_size_gb
            )
            if memory_manager:
                stats = memory_manager.get_stats()
                print(f"✅ 显存分配成功: {stats['total_allocated_gb']:.2f} GB "
                      f"({stats['allocated_chunks']} 块)")
            else:
                print("⚠️  显存分配失败，继续执行实验")
        except Exception as e:
            print(f"⚠️  显存分配异常: {e}，继续执行实验")
    
    # 配置资源限制
    additional_config = {
        "device_res_limit_config": {
            "enabled": True,
            "type": 0,  # Cube Core
            "value": args.cube_core_limit,
        }
    }
    
    # 注意：当前 vLLM-Ascend 只支持设置一种资源类型
    # Vector Core 限制需要单独设置，这里先设置 Cube Core
    # 如果需要 Vector Core，需要修改实现或使用其他方式
    
    # 初始化 LLM
    print("\n[1/4] 初始化 LLM ...")
    llm = LLM(
        model=args.model,
        dtype="float16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
        additional_config=additional_config,
    )
    
    # 采样参数
    sampling_params = SamplingParams(
        temperature=0.8,
        top_p=0.95,
        max_tokens=args.max_new_tokens,
    )
    
    prompts = args.prompt
    
    # 预热
    print(f"\n[2/4] 预热 ({args.warmup} 次) ...")
    for i in range(args.warmup):
        llm.generate(prompts, sampling_params)
    
    # 正式测试
    print(f"\n[3/4] 正式测试 ({args.repeat} 次) ...")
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
    
    print("\n[4/4] 结果统计 ...")
    print(f"平均延迟: {avg_latency:.3f}s")
    print(f"平均吞吐: {avg_throughput:.2f} req/s")
    print(f"延迟范围: {min_latency:.3f}s - {max_latency:.3f}s")
    print(f"P50 延迟: {p50_latency:.3f}s")
    print(f"P95 延迟: {p95_latency:.3f}s")
    print(f"P99 延迟: {p99_latency:.3f}s")
    
    # 保存结果
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    result = {
        "experiment_id": exp_id,
        "cube_core_limit": args.cube_core_limit,
        "vector_core_limit": args.vector_core_limit,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "prompts_count": len(prompts),
        "repeat": args.repeat,
        "warmup": args.warmup,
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
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    
    output_file = output_dir / f"{exp_id}.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ 结果已保存到: {output_file}")
    
    # 释放预分配的显存
    if memory_manager:
        print("\n释放预分配的显存...")
        freed_count = memory_manager.free_all()
        print(f"✅ 已释放 {freed_count} 个内存块")
    
    # 输出 JSON 格式（用于批量脚本解析）
    result_json = {
        "experiment_id": exp_id,
        "cube_core_limit": args.cube_core_limit,
        "vector_core_limit": args.vector_core_limit,
        "avg_latency_s": avg_latency,
        "avg_throughput_req_per_sec": avg_throughput,
        "p50_latency_s": p50_latency,
        "p95_latency_s": p95_latency,
        "p99_latency_s": p99_latency,
    }
    if memory_manager:
        result_json["reserved_memory_gb"] = args.reserve_memory_gb
    
    print("\nMETRIC_JSON", json.dumps(result_json, ensure_ascii=False))


if __name__ == "__main__":
    main()

