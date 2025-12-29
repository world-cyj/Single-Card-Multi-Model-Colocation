#!/usr/bin/env python3
"""
多实例 Embedding 模型部署控制器

参考 vLLM Production Stack 设计理念：
- replicaCount: 4 - 启动4个模型实例副本
- requestGPU: 0.2 - 每个实例分配20%的GPU资源
- gpuMemoryUtilization: 0.15 - 每个实例使用15%的GPU显存

资源分配说明：
- GPU 使用率：4 × 20% = 80%，留有20%缓冲
- 显存分配：4 × 15% = 60%，确保不会显存溢出
- 并发处理：4个实例可同时处理不同的 Embedding 请求

用法：
  python3 multi_instance_controller.py \
    --model /vllm-workspace/models/Qwen3-Embedding-0.6B \
    --num-instances 4 \
    --gpu-per-instance 0.2 \
    --memory-per-instance 0.15 \
    --output-dir results/raw_data
"""

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def parse_args():
    parser = argparse.ArgumentParser(description="多实例 Embedding 模型部署控制器")
    parser.add_argument("--model", type=str, required=True,
                       help="模型路径")
    parser.add_argument("--num-instances", type=int, default=4,
                       help="实例数量（副本数）")
    
    # 资源分配配置（参考 vLLM Production Stack）
    parser.add_argument("--gpu-per-instance", type=float, default=0.2,
                       help="每个实例的 GPU 资源占比 (0-1)，对应 requestGPU")
    parser.add_argument("--memory-per-instance", type=float, default=0.15,
                       help="每个实例的显存使用率 (0-1)，对应 gpuMemoryUtilization")
    parser.add_argument("--reserve-memory-gb-per-instance", type=float, default=0.0,
                       help="每个实例预分配显存大小（GB）")
    parser.add_argument("--memory-chunk-size-gb", type=float, default=1.0,
                       help="显存分配块大小（GB）")
    
    # AI Core 分配策略
    parser.add_argument("--total-cube-cores", type=int, default=20,
                       help="总 Cube Core 数量")
    parser.add_argument("--total-vector-cores", type=int, default=40,
                       help="总 Vector Core 数量")
    parser.add_argument("--cube-core-allocation", type=str, default="equal",
                       choices=["equal", "proportional"],
                       help="Cube Core 分配策略：equal（均分）或 proportional（按比例）")
    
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
                       help="每个实例的重复测试次数")
    parser.add_argument("--warmup", type=int, default=2,
                       help="预热次数")
    
    # 启动配置
    parser.add_argument("--start-delay", type=float, default=5.0,
                       help="实例之间的启动延迟（秒），避免初始化竞争")
    parser.add_argument("--duration", type=int, default=None,
                       help="运行时长（秒），None 表示运行到完成")
    
    # 输出配置
    parser.add_argument("--output-dir", type=str, default="results/raw_data",
                       help="结果输出目录")
    parser.add_argument("--experiment-id", type=str, default=None,
                       help="实验 ID（用于标识）")
    
    return parser.parse_args()


def calculate_resource_allocation(args) -> List[Dict]:
    """
    计算每个实例的资源分配
    
    返回:
        List[Dict]: 每个实例的资源配置列表
    """
    instances = []
    num_instances = args.num_instances
    
    # 计算每个实例的 AI Core 分配
    if args.cube_core_allocation == "equal":
        # 均分策略
        cube_per_instance = args.total_cube_cores // num_instances
        vector_per_instance = args.total_vector_cores // num_instances
        cube_cores = [cube_per_instance] * num_instances
        vector_cores = [vector_per_instance] * num_instances
        
        # 处理余数，分配给前几个实例
        cube_remainder = args.total_cube_cores % num_instances
        vector_remainder = args.total_vector_cores % num_instances
        for i in range(cube_remainder):
            cube_cores[i] += 1
        for i in range(vector_remainder):
            vector_cores[i] += 1
    else:
        # 按比例分配（基于 gpu-per-instance）
        total_gpu = args.gpu_per_instance * num_instances
        cube_cores = []
        vector_cores = []
        for i in range(num_instances):
            cube_ratio = args.gpu_per_instance / total_gpu if total_gpu > 0 else 1.0 / num_instances
            vector_ratio = args.gpu_per_instance / total_gpu if total_gpu > 0 else 1.0 / num_instances
            cube_cores.append(max(1, int(args.total_cube_cores * cube_ratio)))
            vector_cores.append(max(1, int(args.total_vector_cores * vector_ratio)))
    
    # 生成实例配置
    for i in range(num_instances):
        instances.append({
            "instance_id": i + 1,
            "cube_core_limit": cube_cores[i],
            "vector_core_limit": vector_cores[i],
            "gpu_memory_utilization": args.memory_per_instance,
            "reserve_memory_gb": args.reserve_memory_gb_per_instance,
        })
    
    return instances


def create_instance_script(args, instance_config: Dict, output_file: Path) -> Path:
    """创建单个实例的运行脚本"""
    instance_id = instance_config["instance_id"]
    
    script_content = f'''#!/usr/bin/env python3
import os
import sys
from pathlib import Path

# 添加路径
_base_path = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_base_path))
_memory_manager_path = _base_path / "exp1_single_model" / "scripts"
if _memory_manager_path.exists():
    sys.path.insert(0, str(_memory_manager_path))

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_USE_MODELSCOPE", "True")

if __name__ == "__main__":
    from embedding_instance import main as instance_main
    import argparse
    
    # 构建参数
    instance_args = argparse.Namespace(
        instance_id={instance_id},
        model="{args.model}",
        cube_core_limit={instance_config["cube_core_limit"]},
        vector_core_limit={instance_config["vector_core_limit"]},
        gpu_memory_utilization={instance_config["gpu_memory_utilization"]},
        reserve_memory_gb={instance_config["reserve_memory_gb"]},
        memory_chunk_size_gb={args.memory_chunk_size_gb},
        max_model_len={args.max_model_len},
        dtype="{args.dtype}",
        test_prompts={args.test_prompts},
        repeat={args.repeat},
        warmup={args.warmup},
        output_file="{output_file}",
        port=None,
    )
    
    instance_main()
'''
    
    script_path = Path(__file__).parent / f"temp_instance_{instance_id}.py"
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(script_content)
    script_path.chmod(0o755)
    return script_path


def main():
    args = parse_args()
    
    # 生成实验 ID
    if args.experiment_id:
        exp_id = args.experiment_id
    else:
        exp_id = f"multi_embedding_{args.num_instances}inst_gpu{args.gpu_per_instance:.2f}_mem{args.memory_per_instance:.2f}"
    
    print("=" * 60)
    print(f"多实例 Embedding 模型部署")
    print(f"实验 ID: {exp_id}")
    print("=" * 60)
    print(f"模型路径: {args.model}")
    print(f"实例数量: {args.num_instances}")
    print(f"每个实例 GPU 资源: {args.gpu_per_instance * 100:.1f}%")
    print(f"每个实例显存使用率: {args.memory_per_instance * 100:.1f}%")
    print(f"总 GPU 使用率: {args.gpu_per_instance * args.num_instances * 100:.1f}%")
    print(f"总显存使用率: {args.memory_per_instance * args.num_instances * 100:.1f}%")
    print("=" * 60)
    
    # 计算资源分配
    instance_configs = calculate_resource_allocation(args)
    
    print("\n实例资源分配:")
    for config in instance_configs:
        print(f"  实例 #{config['instance_id']}: "
              f"Cube={config['cube_core_limit']}, "
              f"Vector={config['vector_core_limit']}, "
              f"Mem={config['gpu_memory_utilization']:.2f}")
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建实例脚本并启动
    processes = []
    scripts = []
    output_files = []
    
    print("\n启动实例...")
    for i, config in enumerate(instance_configs):
        instance_id = config["instance_id"]
        output_file = output_dir / f"{exp_id}_instance_{instance_id}.json"
        output_files.append(output_file)
        
        script = create_instance_script(args, config, output_file)
        scripts.append(script)
        
        # 设置环境变量（为每个实例设置不同的临时目录）
        env = os.environ.copy()
        env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        env.setdefault("VLLM_USE_MODELSCOPE", "True")
        temp_dir = tempfile.mkdtemp(prefix=f"vllm_instance_{instance_id}_")
        env["TMPDIR"] = temp_dir
        
        # 启动进程
        proc = subprocess.Popen(
            [sys.executable, str(script)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        processes.append((proc, instance_id, temp_dir))
        
        print(f"  实例 #{instance_id} 已启动 (PID: {proc.pid})")
        
        # 延迟启动，避免初始化竞争
        if i < len(instance_configs) - 1:
            time.sleep(args.start_delay)
    
    print(f"\n✅ 所有 {args.num_instances} 个实例已启动")
    
    # 等待完成或超时
    if args.duration:
        print(f"\n运行 {args.duration} 秒后停止...")
        time.sleep(args.duration)
        for proc, instance_id, _ in processes:
            proc.terminate()
    
    # 等待所有进程完成
    print("\n等待所有实例完成...")
    results = []
    for proc, instance_id, temp_dir in processes:
        stdout, _ = proc.communicate()
        
        # 读取结果
        output_file = output_dir / f"{exp_id}_instance_{instance_id}.json"
        if output_file.exists():
            try:
                with open(output_file, "r", encoding="utf-8") as f:
                    result = json.load(f)
                    results.append(result)
                    print(f"  实例 #{instance_id}: ✅ 完成")
            except Exception as e:
                print(f"  实例 #{instance_id}: ⚠️  读取结果失败: {e}")
        else:
            print(f"  实例 #{instance_id}: ⚠️  结果文件不存在")
        
        # 清理临时目录
        try:
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)
        except Exception:
            pass
    
    # 清理临时脚本
    for script in scripts:
        try:
            script.unlink()
        except Exception:
            pass
    
    # 合并结果
    if results:
        combined_result = {
            "experiment_id": exp_id,
            "num_instances": args.num_instances,
            "gpu_per_instance": args.gpu_per_instance,
            "memory_per_instance": args.memory_per_instance,
            "total_gpu_utilization": args.gpu_per_instance * args.num_instances,
            "total_memory_utilization": args.memory_per_instance * args.num_instances,
            "instances": results,
            "summary": {
                "total_throughput": sum(r["metrics"]["avg_throughput_req_per_sec"] for r in results),
                "avg_latency": sum(r["metrics"]["avg_latency_s"] for r in results) / len(results),
                "min_latency": min(r["metrics"]["min_latency_s"] for r in results),
                "max_latency": max(r["metrics"]["max_latency_s"] for r in results),
            },
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        
        combined_output_file = output_dir / f"{exp_id}_combined.json"
        with open(combined_output_file, "w", encoding="utf-8") as f:
            json.dump(combined_result, f, indent=2, ensure_ascii=False)
        
        print("\n" + "=" * 60)
        print("实验结果汇总")
        print("=" * 60)
        print(f"总吞吐量: {combined_result['summary']['total_throughput']:.2f} req/s")
        print(f"平均延迟: {combined_result['summary']['avg_latency']:.3f}s")
        print(f"延迟范围: {combined_result['summary']['min_latency']:.3f}s - "
              f"{combined_result['summary']['max_latency']:.3f}s")
        print(f"\n✅ 合并结果已保存到: {combined_output_file}")


if __name__ == "__main__":
    main()

