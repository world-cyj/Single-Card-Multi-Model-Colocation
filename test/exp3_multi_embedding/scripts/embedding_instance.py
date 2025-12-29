#!/usr/bin/env python3
"""
单个 Embedding 模型实例运行脚本

参考 vLLM Production Stack 设计理念：
- 每个实例分配部分 GPU 资源（requestGPU）
- 每个实例使用部分显存（gpuMemoryUtilization）
- 支持 AI Core 限制和显存预分配
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

# 添加父目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from vllm import LLM

# 导入显存管理工具
# 添加 exp1_single_model/scripts 到路径以导入 memory_manager
_base_path = Path(__file__).resolve().parent.parent.parent
_memory_manager_path = _base_path / "exp1_single_model" / "scripts"
if _memory_manager_path.exists():
    sys.path.insert(0, str(_memory_manager_path))
try:
    from memory_manager import allocate_memory_for_experiment  # type: ignore
    MEMORY_MANAGER_AVAILABLE = True
except ImportError as e:
    MEMORY_MANAGER_AVAILABLE = False
    logging.warning(f"memory_manager not available: {e}, memory reservation disabled")

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def parse_args():
    parser = argparse.ArgumentParser(description="单个 Embedding 模型实例")
    parser.add_argument("--instance-id", type=int, required=True,
                       help="实例 ID（用于标识）")
    parser.add_argument("--model", type=str, required=True,
                       help="模型路径")
    
    # 资源限制配置
    parser.add_argument("--cube-core-limit", type=int, default=5,
                       help="Cube Core 数量限制 (1-20)")
    parser.add_argument("--vector-core-limit", type=int, default=10,
                       help="Vector Core 数量限制 (1-40)")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.15,
                       help="GPU 显存使用率 (0-1)")
    parser.add_argument("--reserve-memory-gb", type=float, default=0.0,
                       help="预分配显存大小（GB）")
    parser.add_argument("--memory-chunk-size-gb", type=float, default=1.0,
                       help="显存分配块大小（GB）")
    
    # 模型配置
    parser.add_argument("--max-model-len", type=int, default=8192,
                       help="最大序列长度")
    parser.add_argument("--dtype", type=str, default="float16",
                       help="数据类型")
    
    # 测试配置
    parser.add_argument("--test-prompts", type=str, nargs="+",
                       default=["What is machine learning?", "Explain quantum computing"],
                       help="测试 prompt 列表")
    parser.add_argument("--repeat", type=int, default=10,
                       help="重复测试次数")
    parser.add_argument("--warmup", type=int, default=2,
                       help="预热次数")
    
    # 输出配置
    parser.add_argument("--output-file", type=str, required=True,
                       help="结果输出文件路径")
    parser.add_argument("--port", type=int, default=None,
                       help="服务端口（如果启用服务模式）")
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 环境变量设置
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_USE_MODELSCOPE", "True")
    
    instance_id = args.instance_id
    
    print("=" * 60)
    print(f"Embedding 模型实例 #{instance_id}")
    print("=" * 60)
    print(f"模型路径: {args.model}")
    print(f"Cube Core 限制: {args.cube_core_limit}")
    print(f"Vector Core 限制: {args.vector_core_limit}")
    print(f"显存使用率: {args.gpu_memory_utilization}")
    if args.reserve_memory_gb > 0:
        print(f"预分配显存: {args.reserve_memory_gb} GB")
    print("=" * 60)
    
    # 预分配显存（如果指定）
    memory_manager = None
    if args.reserve_memory_gb > 0 and MEMORY_MANAGER_AVAILABLE:
        print(f"\n[实例 #{instance_id}] 预分配显存 {args.reserve_memory_gb} GB ...")
        try:
            memory_manager = allocate_memory_for_experiment(
                args.reserve_memory_gb,
                device_id=0,
                chunk_size_gb=args.memory_chunk_size_gb
            )
            if memory_manager:
                stats = memory_manager.get_stats()
                print(f"[实例 #{instance_id}] ✅ 显存分配成功: "
                      f"{stats['total_allocated_gb']:.2f} GB ({stats['allocated_chunks']} 块)")
            else:
                print(f"[实例 #{instance_id}] ⚠️  显存分配失败")
        except Exception as e:
            print(f"[实例 #{instance_id}] ⚠️  显存分配异常: {e}")
    
    # 配置资源限制
    additional_config = {
        "device_res_limit_config": {
            "enabled": True,
            "type": 0,  # Cube Core
            "value": args.cube_core_limit,
        }
    }
    
    # 初始化 LLM（Embedding 模式）
    print(f"\n[实例 #{instance_id}] 初始化 Embedding 模型 ...")
    try:
        # 构建 LLM 初始化参数
        # 注意：vLLM 可能对本地路径有验证限制
        # 建议优先使用 HuggingFace 模型 ID（如 'Qwen/Qwen3-Embedding-0.6B'）
        # 如果使用本地路径遇到验证错误，请参考 TROUBLESHOOTING.md
        
        # 不使用 runner 参数，让 vLLM 自动检测（对于 Embedding 模型会自动使用 pooling）
        llm = LLM(
            model=args.model,
            dtype=args.dtype,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            trust_remote_code=True,
            additional_config=additional_config,
        )
        print(f"[实例 #{instance_id}] ✅ 模型初始化成功")
    except Exception as e:
        error_msg = str(e)
        print(f"[实例 #{instance_id}] ❌ 模型初始化失败: {error_msg}")
        
        # 如果错误是关于路径验证的，提供建议
        if "Repo id must be" in error_msg or "repo_name" in error_msg:
            print(f"\n⚠️  提示: 如果使用本地模型路径遇到验证错误，请尝试:")
            print(f"   1. 使用 HuggingFace 模型 ID（如 'Qwen/Qwen3-Embedding-0.6B'）")
            print(f"   2. 确保模型已正确下载到本地")
            print(f"   3. 检查模型路径是否正确")
        
        import traceback
        traceback.print_exc()
        if memory_manager:
            memory_manager.free_all()
        sys.exit(1)
    
    # 预热
    print(f"\n[实例 #{instance_id}] 预热 ({args.warmup} 次) ...")
    prompts = args.test_prompts
    try:
        for i in range(args.warmup):
            embeddings = llm.embed(prompts)
            print(f"  [{i+1}/{args.warmup}] 预热完成，生成 {len(embeddings)} 个 embedding")
    except Exception as e:
        print(f"[实例 #{instance_id}] ⚠️  预热失败: {e}")
    
    # 正式测试
    print(f"\n[实例 #{instance_id}] 正式测试 ({args.repeat} 次) ...")
    latencies = []
    throughputs = []
    embedding_sizes = []
    
    for i in range(args.repeat):
        t0 = time.time()
        try:
            embeddings = llm.embed(prompts)
            t1 = time.time()
            
            latency = t1 - t0
            throughput = len(prompts) / latency if latency > 0 else 0.0
            
            latencies.append(latency)
            throughputs.append(throughput)
            
            # 记录 embedding 维度
            if embeddings and len(embeddings) > 0:
                emb_dim = len(embeddings[0].embedding) if hasattr(embeddings[0], 'embedding') else 0
                embedding_sizes.append(emb_dim)
            
            print(f"  [{i+1}/{args.repeat}] latency={latency:.3f}s, "
                  f"throughput={throughput:.2f} req/s, "
                  f"embeddings={len(embeddings)}")
        except Exception as e:
            print(f"  [{i+1}/{args.repeat}] ❌ 失败: {e}")
            latencies.append(0)
            throughputs.append(0)
    
    # 统计结果
    valid_latencies = [l for l in latencies if l > 0]
    valid_throughputs = [t for t in throughputs if t > 0]
    
    if valid_latencies:
        avg_latency = sum(valid_latencies) / len(valid_latencies)
        avg_throughput = sum(valid_throughputs) / len(valid_throughputs) if valid_throughputs else 0.0
        min_latency = min(valid_latencies)
        max_latency = max(valid_latencies)
        p50_latency = sorted(valid_latencies)[len(valid_latencies) // 2]
        p95_latency = sorted(valid_latencies)[int(len(valid_latencies) * 0.95)]
        p99_latency = sorted(valid_latencies)[int(len(valid_latencies) * 0.99)]
    else:
        avg_latency = 0.0
        avg_throughput = 0.0
        min_latency = 0.0
        max_latency = 0.0
        p50_latency = 0.0
        p95_latency = 0.0
        p99_latency = 0.0
    
    avg_embedding_size = sum(embedding_sizes) / len(embedding_sizes) if embedding_sizes else 0
    
    print(f"\n[实例 #{instance_id}] 结果统计:")
    print(f"  平均延迟: {avg_latency:.3f}s")
    print(f"  平均吞吐: {avg_throughput:.2f} req/s")
    print(f"  延迟范围: {min_latency:.3f}s - {max_latency:.3f}s")
    print(f"  P50 延迟: {p50_latency:.3f}s")
    print(f"  P95 延迟: {p95_latency:.3f}s")
    print(f"  P99 延迟: {p99_latency:.3f}s")
    print(f"  平均 Embedding 维度: {avg_embedding_size:.0f}")
    
    # 保存结果
    result = {
        "instance_id": instance_id,
        "model": args.model,
        "cube_core_limit": args.cube_core_limit,
        "vector_core_limit": args.vector_core_limit,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "reserve_memory_gb": args.reserve_memory_gb,
        "max_model_len": args.max_model_len,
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
            "avg_embedding_size": avg_embedding_size,
        },
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    
    output_file = Path(args.output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    print(f"\n[实例 #{instance_id}] ✅ 结果已保存到: {output_file}")
    
    # 输出 JSON 格式（用于批量脚本解析）
    print("\nMETRIC_JSON", json.dumps({
        "instance_id": instance_id,
        "cube_core_limit": args.cube_core_limit,
        "vector_core_limit": args.vector_core_limit,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "avg_latency_s": avg_latency,
        "avg_throughput_req_per_sec": avg_throughput,
        "p50_latency_s": p50_latency,
        "p95_latency_s": p95_latency,
        "p99_latency_s": p99_latency,
    }, ensure_ascii=False))
    
    # 释放预分配的显存
    if memory_manager:
        print(f"\n[实例 #{instance_id}] 释放预分配的显存...")
        freed_count = memory_manager.free_all()
        print(f"[实例 #{instance_id}] ✅ 已释放 {freed_count} 个内存块")


if __name__ == "__main__":
    main()

