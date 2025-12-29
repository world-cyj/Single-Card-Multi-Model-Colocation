#!/usr/bin/env python3
"""
双模型性能分析和曲线绘制脚本

用法：
  python3 analyze.py \
    --input-dir results/raw_data \
    --output-dir results/plots
"""

import argparse
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="双模型性能分析和曲线绘制")
    parser.add_argument("--input-dir", type=str, default="results/raw_data",
                       help="输入数据目录")
    parser.add_argument("--output-dir", type=str, default="results/plots",
                       help="输出图片目录")
    parser.add_argument("--format", type=str, default="png", choices=["png", "pdf", "svg"],
                       help="图片格式")
    return parser.parse_args()


def load_experiment_data(input_dir):
    """加载所有实验数据"""
    input_path = Path(input_dir)
    data = []
    
    for json_file in input_path.glob("*.json"):
        # 跳过单个模型的中间结果文件
        if "_model1.json" in str(json_file) or "_model2.json" in str(json_file):
            continue
        
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                exp_data = json.load(f)
                data.append(exp_data)
        except Exception as e:
            print(f"⚠️  无法加载 {json_file}: {e}")
    
    return data


def plot_cube_core_curve(data, output_dir, format="png"):
    """绘制 Cube Core 数量 vs 性能曲线（双模型对比）"""
    cube_data = []
    for exp in data:
        if "cube" in exp.get("experiment_id", "").lower():
            cube_data.append(exp)
    
    if not cube_data:
        print("⚠️  未找到 Cube Core 扫描数据")
        return
    
    cube_data.sort(key=lambda x: x.get("model1", {}).get("cube_core_limit", 0))
    
    cube_limits = [x["model1"]["cube_core_limit"] for x in cube_data]
    m1_latencies = [x["model1"]["metrics"]["avg_latency_s"] for x in cube_data]
    m2_latencies = [x["model2"]["metrics"]["avg_latency_s"] for x in cube_data]
    m1_throughputs = [x["model1"]["metrics"]["avg_throughput_req_per_sec"] for x in cube_data]
    m2_throughputs = [x["model2"]["metrics"]["avg_throughput_req_per_sec"] for x in cube_data]
    
    # 创建图表
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # 延迟曲线
    ax1.plot(cube_limits, m1_latencies, 'o-', label='模型1 平均延迟', linewidth=2, markersize=8)
    ax1.plot(cube_limits, m2_latencies, 's--', label='模型2 平均延迟', linewidth=2, markersize=6)
    ax1.set_xlabel('Cube Core 数量限制', fontsize=12)
    ax1.set_ylabel('延迟 (秒)', fontsize=12)
    ax1.set_title('Cube Core 数量 vs 延迟（双模型）', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10)
    
    # 吞吐量曲线
    ax2.plot(cube_limits, m1_throughputs, 'o-', label='模型1 平均吞吐量', linewidth=2, markersize=8)
    ax2.plot(cube_limits, m2_throughputs, 's--', label='模型2 平均吞吐量', linewidth=2, markersize=6)
    ax2.set_xlabel('Cube Core 数量限制', fontsize=12)
    ax2.set_ylabel('吞吐量 (req/s)', fontsize=12)
    ax2.set_title('Cube Core 数量 vs 吞吐量（双模型）', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=10)
    
    plt.tight_layout()
    
    output_path = Path(output_dir) / f"dual_model_cube_core_performance.{format}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ 已保存: {output_path}")
    plt.close()


def plot_memory_bandwidth_curve(data, output_dir, format="png"):
    """绘制显存使用率 vs 性能曲线（带宽竞争影响）"""
    memory_data = []
    for exp in data:
        total_mem = exp.get("total_memory_utilization", 0)
        if total_mem > 0:
            memory_data.append(exp)
    
    if not memory_data:
        print("⚠️  未找到显存扫描数据")
        return
    
    memory_data.sort(key=lambda x: x.get("total_memory_utilization", 0))
    
    total_mems = [x["total_memory_utilization"] for x in memory_data]
    m1_latencies = [x["model1"]["metrics"]["avg_latency_s"] for x in memory_data]
    m2_latencies = [x["model2"]["metrics"]["avg_latency_s"] for x in memory_data]
    m1_throughputs = [x["model1"]["metrics"]["avg_throughput_req_per_sec"] for x in memory_data]
    m2_throughputs = [x["model2"]["metrics"]["avg_throughput_req_per_sec"] for x in memory_data]
    
    # 创建图表
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # 延迟曲线
    ax1.plot(total_mems, m1_latencies, 'o-', label='模型1 平均延迟', linewidth=2, markersize=8)
    ax1.plot(total_mems, m2_latencies, 's--', label='模型2 平均延迟', linewidth=2, markersize=6)
    ax1.set_xlabel('总显存使用率', fontsize=12)
    ax1.set_ylabel('延迟 (秒)', fontsize=12)
    ax1.set_title('显存带宽竞争 vs 延迟', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10)
    
    # 吞吐量曲线
    ax2.plot(total_mems, m1_throughputs, 'o-', label='模型1 平均吞吐量', linewidth=2, markersize=8)
    ax2.plot(total_mems, m2_throughputs, 's--', label='模型2 平均吞吐量', linewidth=2, markersize=6)
    ax2.set_xlabel('总显存使用率', fontsize=12)
    ax2.set_ylabel('吞吐量 (req/s)', fontsize=12)
    ax2.set_title('显存带宽竞争 vs 吞吐量', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=10)
    
    plt.tight_layout()
    
    output_path = Path(output_dir) / f"memory_bandwidth_performance.{format}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ 已保存: {output_path}")
    plt.close()


def generate_summary_csv(data, output_dir):
    """生成汇总 CSV 文件"""
    rows = []
    for exp in data:
        rows.append({
            "experiment_id": exp.get("experiment_id", ""),
            "model1_cube_core_limit": exp.get("model1", {}).get("cube_core_limit", 0),
            "model1_vector_core_limit": exp.get("model1", {}).get("vector_core_limit", 0),
            "model1_memory_utilization": exp.get("model1", {}).get("gpu_memory_utilization", 0),
            "model1_avg_latency_s": exp.get("model1", {}).get("metrics", {}).get("avg_latency_s", 0),
            "model1_avg_throughput_req_per_sec": exp.get("model1", {}).get("metrics", {}).get("avg_throughput_req_per_sec", 0),
            "model2_cube_core_limit": exp.get("model2", {}).get("cube_core_limit", 0),
            "model2_vector_core_limit": exp.get("model2", {}).get("vector_core_limit", 0),
            "model2_memory_utilization": exp.get("model2", {}).get("gpu_memory_utilization", 0),
            "model2_avg_latency_s": exp.get("model2", {}).get("metrics", {}).get("avg_latency_s", 0),
            "model2_avg_throughput_req_per_sec": exp.get("model2", {}).get("metrics", {}).get("avg_throughput_req_per_sec", 0),
            "total_memory_utilization": exp.get("total_memory_utilization", 0),
        })
    
    df = pd.DataFrame(rows)
    output_path = Path(output_dir) / "summary.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"✅ 已保存汇总 CSV: {output_path}")
    
    return df


def main():
    args = parse_args()
    
    print("=" * 60)
    print("双模型性能分析和曲线绘制")
    print("=" * 60)
    print(f"输入目录: {args.input_dir}")
    print(f"输出目录: {args.output_dir}")
    print("=" * 60)
    
    # 加载数据
    print("\n[1/4] 加载实验数据...")
    data = load_experiment_data(args.input_dir)
    print(f"✅ 加载了 {len(data)} 个实验的数据")
    
    if not data:
        print("❌ 未找到实验数据，请先运行实验脚本")
        return
    
    # 生成汇总 CSV
    print("\n[2/4] 生成汇总 CSV...")
    df = generate_summary_csv(data, args.output_dir)
    
    # 绘制 Cube Core 曲线
    print("\n[3/4] 绘制 Cube Core 性能曲线...")
    plot_cube_core_curve(data, args.output_dir, args.format)
    
    # 绘制显存带宽曲线
    print("\n[4/4] 绘制显存带宽竞争曲线...")
    plot_memory_bandwidth_curve(data, args.output_dir, args.format)
    
    print("\n" + "=" * 60)
    print("✅ 分析完成！")
    print("=" * 60)
    print(f"结果文件:")
    print(f"  - 汇总 CSV: {args.output_dir}/summary.csv")
    print(f"  - Cube Core 曲线: {args.output_dir}/dual_model_cube_core_performance.{args.format}")
    print(f"  - 显存带宽曲线: {args.output_dir}/memory_bandwidth_performance.{args.format}")


if __name__ == "__main__":
    main()

