#!/usr/bin/env python3
"""
带 Profiling 的单模型运行脚本

集成 msprof 采集性能数据。

用法：
  python3 run_with_profiling.py \
    --model /vllm-workspace/models/Qwen3-0.6B \
    --cube-core-limit 10 \
    --output-dir results/raw_data \
    --profiling-dir profiling/cube10
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

# 添加当前目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.run_single_model import parse_args as parse_run_args, main as run_main
from scripts.profile_collector import find_msprof


def parse_args():
    parser = argparse.ArgumentParser(description="带 Profiling 的单模型实验")
    
    # 继承 run_single_model.py 的参数
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--cube-core-limit", type=int, default=20)
    parser.add_argument("--vector-core-limit", type=int, default=40)
    parser.add_argument("--max-model-len", type=int, default=512)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.3)
    parser.add_argument("--prompt", type=str, nargs="+", default=["Hello, my name is"])
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--output-dir", type=str, default="results/raw_data")
    parser.add_argument("--experiment-id", type=str, default=None)
    
    # Profiling 相关参数
    parser.add_argument("--enable-profiling", action="store_true", default=True,
                       help="启用 profiling（默认启用）")
    parser.add_argument("--profiling-dir", type=str, default=None,
                       help="Profiling 数据输出目录（默认: profiling/{experiment_id}）")
    parser.add_argument("--skip-profiling", action="store_true",
                       help="跳过 profiling，只运行实验")
    parser.add_argument("--msprof-path", type=str, default=None,
                       help="手动指定 msprof 路径")
    parser.add_argument("--storage-limit", type=str, default="1000MB",
                       help="Profiling 存储空间上限")
    
    return parser.parse_args()


def build_application_command(args) -> str:
    """构建 application 命令字符串"""
    cmd_parts = [
        sys.executable,
        str(Path(__file__).parent / "run_single_model.py"),
        "--model", args.model,
        "--cube-core-limit", str(args.cube_core_limit),
        "--vector-core-limit", str(args.vector_core_limit),
        "--max-model-len", str(args.max_model_len),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--max-new-tokens", str(args.max_new_tokens),
        "--repeat", str(args.repeat),
        "--warmup", str(args.warmup),
        "--output-dir", args.output_dir,
    ]
    
    if args.prompt:
        cmd_parts.extend(["--prompt"] + args.prompt)
    
    if args.experiment_id:
        cmd_parts.extend(["--experiment-id", args.experiment_id])
    
    return " ".join(cmd_parts)


def main():
    args = parse_args()
    
    print("=" * 60)
    print("带 Profiling 的单模型实验")
    print("=" * 60)
    print(f"模型: {args.model}")
    print(f"Cube Core 限制: {args.cube_core_limit}")
    print(f"Profiling: {'启用' if args.enable_profiling and not args.skip_profiling else '禁用'}")
    print("=" * 60)
    
    if args.enable_profiling and not args.skip_profiling:
        # 检查 msprof 是否可用
        msprof_path = find_msprof()
        if not msprof_path and not args.msprof_path:
            print("⚠️  警告: 未找到 msprof 工具，将跳过 profiling")
            print("   可以:")
            print("   1. 安装 CANN 工具包")
            print("   2. 使用 --msprof-path 指定 msprof 路径")
            print("   3. 使用 --skip-profiling 跳过 profiling")
            print("\n继续运行实验（不采集 profiling）...\n")
            args.skip_profiling = True
        else:
            # 构建 application 命令
            app_cmd = build_application_command(args)
            
            # 确定 profiling 输出目录
            if args.profiling_dir:
                profiling_dir = args.profiling_dir
            else:
                exp_id = args.experiment_id or f"cube{args.cube_core_limit}_vector{args.vector_core_limit}"
                profiling_dir = f"profiling/{exp_id}"
            
            # 构建 msprof 命令
            msprof_cmd = [
                str(msprof_path) if msprof_path else args.msprof_path,
                "--application", app_cmd,
                "--output", profiling_dir,
                "--python-path", sys.executable,
                "--storage-limit", args.storage_limit,
            ]
            
            # 添加必要的环境变量
            env_vars = []
            if "VLLM_WORKER_MULTIPROC_METHOD" in os.environ:
                env_vars.append(f"VLLM_WORKER_MULTIPROC_METHOD={os.environ['VLLM_WORKER_MULTIPROC_METHOD']}")
            if "VLLM_USE_MODELSCOPE" in os.environ:
                env_vars.append(f"VLLM_USE_MODELSCOPE={os.environ['VLLM_USE_MODELSCOPE']}")
            
            if env_vars:
                msprof_cmd.extend(["--environment", ";".join(env_vars)])
            
            print(f"\n开始采集 Profiling 数据...")
            print(f"Profiling 输出目录: {profiling_dir}")
            print("=" * 60)
            
            # 执行 msprof
            result = subprocess.run(msprof_cmd, check=False)
            
            if result.returncode == 0:
                print(f"\n✅ Profiling 数据采集完成: {profiling_dir}")
                print("💡 可以使用 CANN Profiler 工具分析数据")
            else:
                print(f"\n⚠️  Profiling 采集可能失败（退出码: {result.returncode}）")
                print("   但实验可能已完成，请检查输出目录")
            
            return result.returncode
    else:
        # 直接运行实验（不采集 profiling）
        print("\n直接运行实验（不采集 profiling）...")
        
        # 构建参数字典
        run_args = argparse.Namespace(
            model=args.model,
            cube_core_limit=args.cube_core_limit,
            vector_core_limit=args.vector_core_limit,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            repeat=args.repeat,
            warmup=args.warmup,
            enable_profiling=False,
            output_dir=args.output_dir,
            experiment_id=args.experiment_id,
        )
        
        # 运行实验
        old_argv = sys.argv
        try:
            sys.argv = [sys.argv[0]]  # 重置 sys.argv
            run_main()
        finally:
            sys.argv = old_argv
        
        return 0


if __name__ == "__main__":
    sys.exit(main())

