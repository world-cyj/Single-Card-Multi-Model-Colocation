#!/usr/bin/env python3
"""
批量实验脚本 - 扫描不同的 AI Core 数量限制

用法：
  # Cube Core 扫描
  python3 run_sweep.py \
    --model /vllm-workspace/models/Qwen3-0.6B \
    --sweep-type cube \
    --cube-cores 1,2,4,6,8,10,12,15,18,20 \
    --vector-core-limit 20

  # Vector Core 扫描
  python3 run_sweep.py \
    --model /vllm-workspace/models/Qwen3-0.6B \
    --sweep-type vector \
    --cube-core-limit 10 \
    --vector-cores 1,2,4,8,12,16,20,24,28,32,36,40
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="批量 AI Core 限制实验")
    parser.add_argument("--model", type=str, required=True, help="模型路径")
    parser.add_argument("--sweep-type", type=str, choices=["cube", "vector", "both"],
                       required=True, help="扫描类型")
    parser.add_argument("--cube-cores", type=str, default="1,2,4,6,8,10,12,15,18,20",
                       help="Cube Core 值列表（逗号分隔）")
    parser.add_argument("--vector-cores", type=str, default="1,2,4,8,12,16,20,24,28,32,36,40",
                       help="Vector Core 值列表（逗号分隔）")
    parser.add_argument("--cube-core-limit", type=int, default=10,
                       help="固定 Cube Core 限制（当扫描 Vector Core 时）")
    parser.add_argument("--vector-core-limit", type=int, default=20,
                       help="固定 Vector Core 限制（当扫描 Cube Core 时）")
    parser.add_argument("--max-model-len", type=int, default=512)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.3)
    parser.add_argument("--reserve-memory-gb", type=float, default=0.0,
                       help="预分配显存大小（GB），用于控制显存容量")
    parser.add_argument("--memory-chunk-size-gb", type=float, default=1.0,
                       help="显存分配块大小（GB），默认 1GB")
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--output-dir", type=str, default="results/raw_data")
    parser.add_argument("--enable-profiling", action="store_true",
                       help="启用 profiling（使用 msprof）")
    parser.add_argument("--profiling-dir", type=str, default="profiling",
                       help="Profiling 数据输出目录")
    parser.add_argument("--msprof-path", type=str, default=None,
                       help="手动指定 msprof 路径")
    parser.add_argument("--storage-limit", type=str, default="1000MB",
                       help="Profiling 存储空间上限")
    parser.add_argument("--delay-between-runs", type=float, default=5.0,
                       help="每次运行之间的延迟（秒）")
    return parser.parse_args()


def run_single_experiment(args, cube_limit, vector_limit):
    """运行单次实验"""
    if args.enable_profiling:
        # 使用带 profiling 的脚本
        script_path = Path(__file__).parent / "run_with_profiling.py"
    else:
        script_path = Path(__file__).parent / "run_single_model.py"
    
    cmd = [
        sys.executable,
        str(script_path),
        "--model", args.model,
        "--cube-core-limit", str(cube_limit),
        "--vector-core-limit", str(vector_limit),
        "--max-model-len", str(args.max_model_len),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--repeat", str(args.repeat),
        "--warmup", str(args.warmup),
        "--output-dir", args.output_dir,
    ]
    
    if args.reserve_memory_gb > 0:
        cmd.extend([
            "--reserve-memory-gb", str(args.reserve_memory_gb),
            "--memory-chunk-size-gb", str(args.memory_chunk_size_gb),
        ])
    
    if args.enable_profiling:
        # 设置 profiling 相关参数
        exp_id = f"cube{cube_limit}_vector{vector_limit}"
        profiling_dir = f"{args.profiling_dir}/{exp_id}"
        cmd.extend(["--profiling-dir", profiling_dir])
        if args.msprof_path:
            cmd.extend(["--msprof-path", args.msprof_path])
        cmd.extend(["--storage-limit", args.storage_limit])
    
    print(f"\n{'='*60}")
    print(f"运行实验: Cube={cube_limit}, Vector={vector_limit}")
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
    
    # 解析 Core 值列表
    cube_cores = [int(x.strip()) for x in args.cube_cores.split(",")]
    vector_cores = [int(x.strip()) for x in args.vector_cores.split(",")]
    
    print("=" * 60)
    print("批量实验配置")
    print("=" * 60)
    print(f"扫描类型: {args.sweep_type}")
    print(f"模型: {args.model}")
    print(f"Cube Core 列表: {cube_cores}")
    print(f"Vector Core 列表: {vector_cores}")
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
            if run_single_experiment(args, cube_limit, args.vector_core_limit):
                successful += 1
            else:
                failed += 1
            
            if total_experiments < len(cube_cores) + (len(vector_cores) if args.sweep_type == "both" else 0):
                print(f"\n等待 {args.delay_between_runs} 秒后继续...")
                time.sleep(args.delay_between_runs)
    
    if args.sweep_type in ["vector", "both"]:
        print(f"\n>>> 开始 Vector Core 扫描 ({len(vector_cores)} 个实验)")
        for vector_limit in vector_cores:
            total_experiments += 1
            if run_single_experiment(args, args.cube_core_limit, vector_limit):
                successful += 1
            else:
                failed += 1
            
            if total_experiments < len(cube_cores) + len(vector_cores):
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

