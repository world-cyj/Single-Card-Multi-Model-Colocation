#!/usr/bin/env python3
"""
双模型并行控制器 - 同时启动两个模型实例

用法：
  python3 controller_dual.py \
    --model /vllm-workspace/models/Qwen3-0.6B \
    --cube-core-limit-1 10 \
    --vector-core-limit-1 20 \
    --cube-core-limit-2 10 \
    --vector-core-limit-2 20 \
    --gpu-memory-utilization-1 0.25 \
    --gpu-memory-utilization-2 0.25 \
    --repeat 10 \
    --output-dir results/raw_data
"""

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def parse_args():
    parser = argparse.ArgumentParser(description="双模型并行控制器")
    parser.add_argument("--model", type=str, required=True, help="模型路径")
    
    # 模型1配置
    parser.add_argument("--cube-core-limit-1", type=int, default=10,
                       help="模型1 Cube Core 数量限制")
    parser.add_argument("--vector-core-limit-1", type=int, default=20,
                       help="模型1 Vector Core 数量限制")
    parser.add_argument("--gpu-memory-utilization-1", type=float, default=0.25,
                       help="模型1 GPU 内存使用率")
    
    # 模型2配置
    parser.add_argument("--cube-core-limit-2", type=int, default=10,
                       help="模型2 Cube Core 数量限制")
    parser.add_argument("--vector-core-limit-2", type=int, default=20,
                       help="模型2 Vector Core 数量限制")
    parser.add_argument("--gpu-memory-utilization-2", type=float, default=0.25,
                       help="模型2 GPU 内存使用率")
    
    # 通用配置
    parser.add_argument("--max-model-len", type=int, default=512)
    parser.add_argument("--prompt-1", type=str, nargs="+",
                       default=["Hello, my name is", "The future of AI is"],
                       help="模型1测试 prompt")
    parser.add_argument("--prompt-2", type=str, nargs="+",
                       default=["What is machine learning?", "Explain quantum computing"],
                       help="模型2测试 prompt")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--output-dir", type=str, default="results/raw_data")
    parser.add_argument("--experiment-id", type=str, default=None)
    parser.add_argument("--duration", type=int, default=None,
                       help="运行时长（秒），None 表示运行到完成")
    return parser.parse_args()


def generate_experiment_id(cube1, vector1, mem1, cube2, vector2, mem2):
    """生成实验 ID"""
    return f"m1_cube{cube1}_vec{vector1}_mem{mem1:.2f}_m2_cube{cube2}_vec{vector2}_mem{mem2:.2f}"


def create_model_script(args, model_id, cube_limit, vector_limit, mem_util, prompts, output_file, reserve_memory_gb=0.0):
    """创建临时模型运行脚本"""
    # 添加显存管理代码（如果需要）
    memory_init_code = ""
    memory_cleanup_code = ""
    if reserve_memory_gb > 0:
        memory_init_code = f'''
    # 预分配显存
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent / "exp1_single_model" / "scripts"))
    from memory_manager import allocate_memory_for_experiment
    
    print("[模型{model_id}] 预分配显存 {reserve_memory_gb} GB ...")
    memory_manager = None
    try:
        memory_manager = allocate_memory_for_experiment(
            {reserve_memory_gb},
            device_id=0,
            chunk_size_gb={args.memory_chunk_size_gb}
        )
        if memory_manager:
            stats = memory_manager.get_stats()
            print(f"[模型{model_id}] ✅ 显存分配成功: {{stats['total_allocated_gb']:.2f}} GB")
        else:
            print(f"[模型{model_id}] ⚠️  显存分配失败")
    except Exception as e:
        print(f"[模型{model_id}] ⚠️  显存分配异常: {{e}}")
'''
        memory_cleanup_code = f'''
    # 释放预分配的显存
    if memory_manager:
        print(f"[模型{model_id}] 释放预分配的显存...")
        freed_count = memory_manager.free_all()
        print(f"[模型{model_id}] ✅ 已释放 {{freed_count}} 个内存块")
'''
    
    script_content = f'''#!/usr/bin/env python3
import os
import sys
import json
import time

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_USE_MODELSCOPE", "True")

if __name__ == "__main__":
    from vllm import LLM, SamplingParams
{memory_init_code}
    # 配置资源限制
    additional_config = {{
        "device_res_limit_config": {{
            "enabled": True,
            "type": 0,  # Cube Core
            "value": {cube_limit},
        }}
    }}

    # 初始化 LLM
    llm = LLM(
        model="{args.model}",
        dtype="float16",
        max_model_len={args.max_model_len},
        gpu_memory_utilization={mem_util},
        trust_remote_code=True,
        additional_config=additional_config,
    )

    sampling_params = SamplingParams(
        temperature=0.8,
        top_p=0.95,
        max_tokens={args.max_new_tokens},
    )

    prompts = {prompts}

    # 预热
    for i in range({args.warmup}):
        llm.generate(prompts, sampling_params)

    # 正式测试
    latencies = []
    throughputs = []

    for i in range({args.repeat}):
        t0 = time.time()
        outputs = llm.generate(prompts, sampling_params)
        t1 = time.time()
        
        latency = t1 - t0
        throughput = len(prompts) / latency if latency > 0 else 0.0
        
        latencies.append(latency)
        throughputs.append(throughput)
        print(f"[模型{model_id}] {{i+1}}/{args.repeat} latency={{latency:.3f}}s, throughput={{throughput:.2f}} req/s")

    # 统计结果
    avg_latency = sum(latencies) / len(latencies)
    avg_throughput = sum(throughputs) / len(throughputs)
    min_latency = min(latencies)
    max_latency = max(latencies)
    p50_latency = sorted(latencies)[len(latencies) // 2]
    p95_latency = sorted(latencies)[int(len(latencies) * 0.95)]
    p99_latency = sorted(latencies)[int(len(latencies) * 0.99)]

    result = {{
        "model_id": {model_id},
        "cube_core_limit": {cube_limit},
        "vector_core_limit": {vector_limit},
        "gpu_memory_utilization": {mem_util},
        "metrics": {{
            "avg_latency_s": avg_latency,
            "avg_throughput_req_per_sec": avg_throughput,
            "min_latency_s": min_latency,
            "max_latency_s": max_latency,
            "p50_latency_s": p50_latency,
            "p95_latency_s": p95_latency,
            "p99_latency_s": p99_latency,
            "latencies_s": latencies,
            "throughputs_req_per_sec": throughputs,
        }}
    }}

    with open("{output_file}", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("METRIC_JSON", json.dumps(result, ensure_ascii=False))
{memory_cleanup_code}
'''
    
    script_path = Path(__file__).parent / f"temp_model_{model_id}.py"
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(script_content)
    script_path.chmod(0o755)
    return script_path


def main():
    args = parse_args()
    
    # 生成实验 ID
    exp_id = args.experiment_id or generate_experiment_id(
        args.cube_core_limit_1, args.vector_core_limit_1, args.gpu_memory_utilization_1,
        args.cube_core_limit_2, args.vector_core_limit_2, args.gpu_memory_utilization_2
    )
    
    print("=" * 60)
    print(f"双模型并行实验: {exp_id}")
    print("=" * 60)
    print("模型1配置:")
    print(f"  Cube Core: {args.cube_core_limit_1}, Vector Core: {args.vector_core_limit_1}")
    print(f"  显存使用率: {args.gpu_memory_utilization_1}")
    if args.reserve_memory_gb_1 > 0:
        print(f"  预分配显存: {args.reserve_memory_gb_1} GB")
    print("模型2配置:")
    print(f"  Cube Core: {args.cube_core_limit_2}, Vector Core: {args.vector_core_limit_2}")
    print(f"  显存使用率: {args.gpu_memory_utilization_2}")
    if args.reserve_memory_gb_2 > 0:
        print(f"  预分配显存: {args.reserve_memory_gb_2} GB")
    print(f"总显存使用率: {args.gpu_memory_utilization_1 + args.gpu_memory_utilization_2:.2f}")
    total_reserved = args.reserve_memory_gb_1 + args.reserve_memory_gb_2
    if total_reserved > 0:
        print(f"总预分配显存: {total_reserved} GB")
    print("=" * 60)
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建临时脚本
    output_file_1 = output_dir / f"{exp_id}_model1.json"
    output_file_2 = output_dir / f"{exp_id}_model2.json"
    
    script1 = create_model_script(
        args, 1,
        args.cube_core_limit_1, args.vector_core_limit_1, args.gpu_memory_utilization_1,
        args.prompt_1, output_file_1, args.reserve_memory_gb_1
    )
    script2 = create_model_script(
        args, 2,
        args.cube_core_limit_2, args.vector_core_limit_2, args.gpu_memory_utilization_2,
        args.prompt_2, output_file_2, args.reserve_memory_gb_2
    )
    
    # 并行启动两个模型
    print("\n启动两个模型实例（并行运行）...")
    proc1 = subprocess.Popen(
        [sys.executable, str(script1)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    proc2 = subprocess.Popen(
        [sys.executable, str(script2)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    
    print(f"模型1 PID: {proc1.pid}")
    print(f"模型2 PID: {proc2.pid}")
    
    # 等待完成或超时
    if args.duration:
        print(f"\n运行 {args.duration} 秒后停止...")
        time.sleep(args.duration)
        proc1.terminate()
        proc2.terminate()
    
    # 使用 communicate() 等待进程完成并读取输出
    print("\n等待两个模型完成...")
    stdout1, _ = proc1.communicate()
    stdout2, _ = proc2.communicate()
    
    print("\n模型1输出:")
    print(stdout1)
    print("\n模型2输出:")
    print(stdout2)
    
    # 合并结果
    try:
        with open(output_file_1, "r", encoding="utf-8") as f:
            result1 = json.load(f)
        with open(output_file_2, "r", encoding="utf-8") as f:
            result2 = json.load(f)
        
        combined_result = {
            "experiment_id": exp_id,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model1": result1,
            "model2": result2,
            "total_memory_utilization": args.gpu_memory_utilization_1 + args.gpu_memory_utilization_2,
        }
        
        output_file = output_dir / f"{exp_id}.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(combined_result, f, indent=2, ensure_ascii=False)
        
        print("\n" + "=" * 60)
        print("实验结果汇总")
        print("=" * 60)
        print(f"模型1 - 平均延迟: {result1['metrics']['avg_latency_s']:.3f}s, "
              f"吞吐量: {result1['metrics']['avg_throughput_req_per_sec']:.2f} req/s")
        print(f"模型2 - 平均延迟: {result2['metrics']['avg_latency_s']:.3f}s, "
              f"吞吐量: {result2['metrics']['avg_throughput_req_per_sec']:.2f} req/s")
        print(f"\n✅ 结果已保存到: {output_file}")
    except Exception as e:
        print(f"❌ 读取结果失败: {e}")
    
    # 清理临时脚本
    script1.unlink()
    script2.unlink()


if __name__ == "__main__":
    main()

