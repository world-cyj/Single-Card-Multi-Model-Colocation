#!/usr/bin/env python3
"""
性能分析和曲线绘制脚本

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
    parser = argparse.ArgumentParser(description="性能分析和曲线绘制")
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
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                exp_data = json.load(f)
                data.append(exp_data)
        except Exception as e:
            print(f"⚠️  无法加载 {json_file}: {e}")
    
    return data


def plot_cube_core_curve(data, output_dir, format="png"):
    """绘制 Cube Core 数量 vs 性能曲线"""
    # 筛选 Cube Core 扫描数据（Vector Core 固定）
    cube_data = []
    for exp in data:
        if "cube" in exp.get("experiment_id", "").lower():
            cube_data.append(exp)
    
    if not cube_data:
        print("⚠️  未找到 Cube Core 扫描数据")
        return
    
    # 按 Cube Core 限制排序
    cube_data.sort(key=lambda x: x.get("cube_core_limit", 0))
    
    cube_limits = [x["cube_core_limit"] for x in cube_data]
    avg_latencies = [x["metrics"]["avg_latency_s"] for x in cube_data]
    avg_throughputs = [x["metrics"]["avg_throughput_req_per_sec"] for x in cube_data]
    p95_latencies = [x["metrics"]["p95_latency_s"] for x in cube_data]
    
    # 创建图表
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # 延迟曲线
    ax1.plot(cube_limits, avg_latencies, 'o-', label='平均延迟', linewidth=2, markersize=8)
    ax1.plot(cube_limits, p95_latencies, 's--', label='P95 延迟', linewidth=2, markersize=6)
    ax1.set_xlabel('Cube Core 数量限制', fontsize=12)
    ax1.set_ylabel('延迟 (秒)', fontsize=12)
    ax1.set_title('Cube Core 数量 vs 延迟', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10)
    
    # 吞吐量曲线
    ax2.plot(cube_limits, avg_throughputs, 'o-', label='平均吞吐量', linewidth=2, markersize=8, color='green')
    ax2.set_xlabel('Cube Core 数量限制', fontsize=12)
    ax2.set_ylabel('吞吐量 (req/s)', fontsize=12)
    ax2.set_title('Cube Core 数量 vs 吞吐量', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=10)
    
    plt.tight_layout()
    
    output_path = Path(output_dir) / f"cube_core_performance.{format}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ 已保存: {output_path}")
    plt.close()


def plot_vector_core_curve(data, output_dir, format="png"):
    """绘制 Vector Core 数量 vs 性能曲线"""
    # 筛选 Vector Core 扫描数据（Cube Core 固定）
    vector_data = []
    for exp in data:
        if "vector" in exp.get("experiment_id", "").lower():
            vector_data.append(exp)
    
    if not vector_data:
        print("⚠️  未找到 Vector Core 扫描数据")
        return
    
    # 按 Vector Core 限制排序
    vector_data.sort(key=lambda x: x.get("vector_core_limit", 0))
    
    vector_limits = [x["vector_core_limit"] for x in vector_data]
    avg_latencies = [x["metrics"]["avg_latency_s"] for x in vector_data]
    avg_throughputs = [x["metrics"]["avg_throughput_req_per_sec"] for x in vector_data]
    p95_latencies = [x["metrics"]["p95_latency_s"] for x in vector_data]
    
    # 创建图表
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # 延迟曲线
    ax1.plot(vector_limits, avg_latencies, 'o-', label='平均延迟', linewidth=2, markersize=8)
    ax1.plot(vector_limits, p95_latencies, 's--', label='P95 延迟', linewidth=2, markersize=6)
    ax1.set_xlabel('Vector Core 数量限制', fontsize=12)
    ax1.set_ylabel('延迟 (秒)', fontsize=12)
    ax1.set_title('Vector Core 数量 vs 延迟', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10)
    
    # 吞吐量曲线
    ax2.plot(vector_limits, avg_throughputs, 'o-', label='平均吞吐量', linewidth=2, markersize=8, color='green')
    ax2.set_xlabel('Vector Core 数量限制', fontsize=12)
    ax2.set_ylabel('吞吐量 (req/s)', fontsize=12)
    ax2.set_title('Vector Core 数量 vs 吞吐量', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=10)
    
    plt.tight_layout()
    
    output_path = Path(output_dir) / f"vector_core_performance.{format}"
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
            "cube_core_limit": exp.get("cube_core_limit", 0),
            "vector_core_limit": exp.get("vector_core_limit", 0),
            "avg_latency_s": exp["metrics"]["avg_latency_s"],
            "avg_throughput_req_per_sec": exp["metrics"]["avg_throughput_req_per_sec"],
            "p50_latency_s": exp["metrics"]["p50_latency_s"],
            "p95_latency_s": exp["metrics"]["p95_latency_s"],
            "p99_latency_s": exp["metrics"]["p99_latency_s"],
            "min_latency_s": exp["metrics"]["min_latency_s"],
            "max_latency_s": exp["metrics"]["max_latency_s"],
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
    print("性能分析和曲线绘制")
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
    
    # 绘制 Vector Core 曲线
    print("\n[4/4] 绘制 Vector Core 性能曲线...")
    plot_vector_core_curve(data, args.output_dir, args.format)
    
    print("\n" + "=" * 60)
    print("✅ 分析完成！")
    print("=" * 60)
    print(f"结果文件:")
    print(f"  - 汇总 CSV: {args.output_dir}/summary.csv")
    print(f"  - Cube Core 曲线: {args.output_dir}/cube_core_performance.{args.format}")
    print(f"  - Vector Core 曲线: {args.output_dir}/vector_core_performance.{args.format}")


if __name__ == "__main__":
    main()

