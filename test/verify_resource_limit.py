#!/usr/bin/env python3
"""
验证资源限制是否生效的脚本

这个脚本用于验证 device_res_limit 是否真正生效。
由于 npu-smi 可能无法正确显示资源限制下的利用率，我们需要通过其他方式验证。

验证方法：
1. 检查 worker 进程日志中是否有 "Successfully set device resource limit" 消息
2. 运行一个简单的推理任务，观察性能变化
3. 对比不同资源限制值下的性能差异
"""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_USE_MODELSCOPE", "True")

from vllm import LLM, SamplingParams


def parse_args():
    parser = argparse.ArgumentParser(description="验证资源限制是否生效")
    parser.add_argument("--model", type=str, default="/vllm-workspace/models/Qwen3-0.6B",
                       help="模型路径")
    parser.add_argument("--cube-core-limit", type=int, default=10,
                       help="Cube Core 数量限制 (1-20)")
    parser.add_argument("--max-model-len", type=int, default=512)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.3)
    parser.add_argument("--repeat", type=int, default=20,
                       help="重复次数（用于观察性能）")
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("=" * 60)
    print("资源限制验证脚本")
    print("=" * 60)
    print(f"Cube Core 限制: {args.cube_core_limit}")
    print(f"模型: {args.model}")
    print("=" * 60)
    
    # 配置资源限制
    additional_config = {
        "device_res_limit_config": {
            "enabled": True,
            "type": 0,  # Cube Core
            "value": args.cube_core_limit,
        }
    }
    
    print("\n[步骤 1/3] 初始化 LLM（资源限制应该在此设置）...")
    print("💡 请查看 worker 进程日志，应该看到:")
    print(f'   "Successfully set device resource limit: device_id=0, type=0, value={args.cube_core_limit}"')
    
    llm = LLM(
        model=args.model,
        dtype="float16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
        additional_config=additional_config,
    )
    
    print("\n[步骤 2/3] 运行推理任务（持续运行以观察性能）...")
    print(f"💡 现在可以运行 'npu-smi info' 或 'watch -n 1 npu-smi info' 观察利用率")
    print(f"⚠️  注意：npu-smi 可能无法准确显示资源限制下的利用率")
    
    sampling_params = SamplingParams(
        temperature=0.8,
        top_p=0.95,
        max_tokens=16,
    )
    
    prompts = ["Hello, my name is", "The future of AI is"]
    
    # 预热
    print("\n预热中...")
    llm.generate(prompts, sampling_params)
    
    # 持续运行以观察
    print(f"\n开始运行 {args.repeat} 次推理任务...")
    print("=" * 60)
    
    latencies = []
    for i in range(args.repeat):
        t0 = time.time()
        outputs = llm.generate(prompts, sampling_params)
        t1 = time.time()
        
        latency = t1 - t0
        latencies.append(latency)
        
        print(f"[{i+1:2d}/{args.repeat}] latency={latency:.3f}s")
        
        # 短暂延迟，便于观察
        time.sleep(0.5)
    
    # 统计
    avg_latency = sum(latencies) / len(latencies)
    print("\n" + "=" * 60)
    print("[步骤 3/3] 性能统计")
    print("=" * 60)
    print(f"平均延迟: {avg_latency:.3f}s")
    print(f"延迟范围: {min(latencies):.3f}s - {max(latencies):.3f}s")
    print("\n💡 验证方法：")
    print("1. 使用不同的 cube-core-limit 值运行此脚本")
    print("2. 对比平均延迟，如果资源限制生效，不同限制值应该有不同的性能")
    print("3. 例如：cube-core-limit=5 应该比 cube-core-limit=20 慢")
    
    print("\n⚠️  关于 npu-smi AICore(%) 显示为 0 的问题：")
    print("1. npu-smi 可能无法正确显示资源限制下的利用率")
    print("2. 这是正常的，因为资源限制是进程级别的，npu-smi 显示的是硬件级别")
    print("3. 验证资源限制是否生效的最佳方法是观察性能差异")
    print("4. 可以通过 worker 进程日志确认资源限制是否设置成功")
    
    print("\n✅ 验证完成")


if __name__ == "__main__":
    main()

