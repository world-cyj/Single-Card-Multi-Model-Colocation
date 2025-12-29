#!/usr/bin/env python3
"""
批量实验脚本 - 扫描不同的 AI Core 数量和显存配置

用法：
  # AI Core 扫描
  python3 run_sweep.py \
    --model /vllm-workspace/models/Qwen3-0.6B \
    --sweep-type cube \
    --cube-cores 1,2,4,6,8,10,12,15,18,20 \
    --vector-core-limit 20 \
    --gpu-memory-utilization-1 0.25 \
    --gpu-memory-utilization-2 0.25

  # 显存带宽竞争扫描
  python3 run_sweep.py \
    --model /vllm-workspace/models/Qwen3-0.6B \
    --sweep-type memory \
    --cube-core-limit 10 \
    --vector-core-limit 20 \
    --memory-utilizations 0.15,0.20,0.25,0.30
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="批量双模型实验")
    parser.add_argument("--model", type=str, required=True, help="模型路径")
    parser.add_argument("--sweep-type", type=str, choices=["cube", "vector", "memory", "both"],
                       required=True, help="扫描类型")
    
    # AI Core 配置
    parser.add_argument("--cube-cores", type=str, default="1,2,4,6,8,10,12,15,18,20",
                       help="Cube Core 值列表")
    parser.add_argument("--vector-cores", type=str, default="1,2,4,8,12,16,20,24,28,32,36,40",
                       help="Vector Core 值列表")
    parser.add_argument("--cube-core-limit", type=int, default=10,
                       help="固定 Cube Core 限制")
    parser.add_argument("--vector-core-limit", type=int, default=20,
                       help="固定 Vector Core 限制")
    
    # 显存配置
    parser.add_argument("--gpu-memory-utilization-1", type=float, default=0.25,
                       help="模型1显存使用率（固定）")
    parser.add_argument("--gpu-memory-utilization-2", type=float, default=0.25,
                       help="模型2显存使用率（固定）")
    parser.add_argument("--memory-utilizations", type=str, default="0.15,0.20,0.25,0.30",
                       help="显存使用率列表（用于 memory 扫描）")
    parser.add_argument("--reserve-memory-gb-1", type=float, default=0.0,
                       help="模型1预分配显存大小（GB）")
    parser.add_argument("--reserve-memory-gb-2", type=float, default=0.0,
                       help="模型2预分配显存大小（GB）")
    parser.add_argument("--memory-chunk-size-gb", type=float, default=1.0,
                       help="显存分配块大小（GB），默认 1GB")
    
    # 通用配置
    parser.add_argument("--max-model-len", type=int, default=512)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--output-dir", type=str, default="results/raw_data")
    parser.add_argument("--delay-between-runs", type=float, default=10.0,
                       help="每次运行之间的延迟（秒）")
    return parser.parse_args()


def run_single_experiment(args, cube1, vector1, mem1, cube2, vector2, mem2):
    """运行单次双模型实验"""
    script_path = Path(__file__).parent / "controller_dual.py"
    
    cmd = [
        sys.executable,
        str(script_path),
        "--model", args.model,
        "--cube-core-limit-1", str(cube1),
        "--vector-core-limit-1", str(vector1),
        "--gpu-memory-utilization-1", str(mem1),
        "--cube-core-limit-2", str(cube2),
        "--vector-core-limit-2", str(vector2),
        "--gpu-memory-utilization-2", str(mem2),
        "--max-model-len", str(args.max_model_len),
        "--repeat", str(args.repeat),
        "--warmup", str(args.warmup),
        "--output-dir", args.output_dir,
    ]
    
    if args.reserve_memory_gb_1 > 0 or args.reserve_memory_gb_2 > 0:
        cmd.extend([
            "--reserve-memory-gb-1", str(args.reserve_memory_gb_1),
            "--reserve-memory-gb-2", str(args.reserve_memory_gb_2),
            "--memory-chunk-size-gb", str(args.memory_chunk_size_gb),
        ])
    
    print(f"\n{'='*60}")
    print(f"运行实验:")
    print(f"  模型1: Cube={cube1}, Vector={vector1}, Mem={mem1:.2f}")
    print(f"  模型2: Cube={cube2}, Vector={vector2}, Mem={mem2:.2f}")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=False,
            text=True,
        )
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ 实验失败: {e}")
        return False


def main():
    args = parse_args()
    
    # 解析值列表
    cube_cores = [int(x.strip()) for x in args.cube_cores.split(",")]
    vector_cores = [int(x.strip()) for x in args.vector_cores.split(",")]
    memory_utils = [float(x.strip()) for x in args.memory_utilizations.split(",")]
    
    print("=" * 60)
    print("批量双模型实验配置")
    print("=" * 60)
    print(f"扫描类型: {args.sweep_type}")
    print(f"模型: {args.model}")
    print(f"Cube Core 列表: {cube_cores}")
    print(f"Vector Core 列表: {vector_cores}")
    print(f"显存使用率列表: {memory_utils}")
    print(f"输出目录: {args.output_dir}")
    print("=" * 60)
    
    total_experiments = 0
    successful = 0
    failed = 0
    
    start_time = time.time()
    
    if args.sweep_type in ["cube", "both"]:
        print(f"\n>>> 开始 Cube Core 扫描 ({len(cube_cores)} 个实验)")
        for cube_limit in cube_cores:
            total_experiments += 1
            if run_single_experiment(
                args,
                cube_limit, args.vector_core_limit, args.gpu_memory_utilization_1,
                cube_limit, args.vector_core_limit, args.gpu_memory_utilization_2
            ):
                successful += 1
            else:
                failed += 1
            
            if total_experiments < len(cube_cores) + len(vector_cores) + len(memory_utils):
                print(f"\n等待 {args.delay_between_runs} 秒后继续...")
                time.sleep(args.delay_between_runs)
    
    if args.sweep_type in ["vector", "both"]:
        print(f"\n>>> 开始 Vector Core 扫描 ({len(vector_cores)} 个实验)")
        for vector_limit in vector_cores:
            total_experiments += 1
            if run_single_experiment(
                args,
                args.cube_core_limit, vector_limit, args.gpu_memory_utilization_1,
                args.cube_core_limit, vector_limit, args.gpu_memory_utilization_2
            ):
                successful += 1
            else:
                failed += 1
            
            if total_experiments < len(cube_cores) + len(vector_cores) + len(memory_utils):
                print(f"\n等待 {args.delay_between_runs} 秒后继续...")
                time.sleep(args.delay_between_runs)
    
    if args.sweep_type in ["memory", "both"]:
        print(f"\n>>> 开始显存带宽竞争扫描 ({len(memory_utils)} 个实验)")
        for mem_util in memory_utils:
            total_experiments += 1
            if run_single_experiment(
                args,
                args.cube_core_limit, args.vector_core_limit, mem_util,
                args.cube_core_limit, args.vector_core_limit, mem_util
            ):
                successful += 1
            else:
                failed += 1
            
            if total_experiments < len(cube_cores) + len(vector_cores) + len(memory_utils):
                print(f"\n等待 {args.delay_between_runs} 秒后继续...")
                time.sleep(args.delay_between_runs)
    
    elapsed_time = time.time() - start_time
    
    print("\n" + "=" * 60)
    print("批量实验完成")
    print("=" * 60)
    print(f"总实验数: {total_experiments}")
    print(f"成功: {successful}")
    print(f"失败: {failed}")
    print(f"总耗时: {elapsed_time:.1f}s ({elapsed_time/60:.1f} 分钟)")
    print(f"结果目录: {args.output_dir}")
    print("=" * 60)
    
    print("\n💡 下一步：运行分析脚本生成曲线图")
    print(f"   python3 analyze.py --input-dir {args.output_dir}")


if __name__ == "__main__":
    main()

