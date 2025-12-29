#!/bin/bash
# 实验一快速测试脚本

set -e

MODEL_PATH="/vllm-workspace/models/Qwen3-0.6B"
# SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# BASE_DIR="$(dirname "$SCRIPT_DIR")"
BASE_DIR="/vllm-workspace/test/exp1_single_model"
echo "=========================================="
echo "实验一：单模型 AI Core 限制测试"
echo "=========================================="

# 测试1: 单次运行
echo ""
echo "测试1: 单次运行（Cube Core=10, Vector Core=20）"
python3 "$BASE_DIR/scripts/run_single_model.py" \
  --model "$MODEL_PATH" \
  --cube-core-limit 10 \
  --vector-core-limit 20 \
  --repeat 5 \
  --warmup 1 \
  --output-dir "$BASE_DIR/results/raw_data"

# 测试2: 小范围扫描（快速测试）
echo ""
echo "测试2: 小范围 Cube Core 扫描（1, 5, 10, 15, 20）"
python3 "$BASE_DIR/scripts/run_sweep.py" \
  --model "$MODEL_PATH" \
  --sweep-type cube \
  --cube-cores "1,5,10,15,20" \
  --vector-core-limit 20 \
  --repeat 5 \
  --warmup 1 \
  --output-dir "$BASE_DIR/results/raw_data" \
  --delay-between-runs 3

# 测试3: 分析结果
echo ""
echo "测试3: 分析结果并生成曲线图"
python3 "$BASE_DIR/analyze.py" \
  --input-dir "$BASE_DIR/results/raw_data" \
  --output-dir "$BASE_DIR/results/plots"

echo ""
echo "=========================================="
echo "✅ 测试完成！"
echo "=========================================="
echo "结果文件："
echo "  - 原始数据: $BASE_DIR/results/raw_data/"
echo "  - 曲线图: $BASE_DIR/results/plots/"
echo "=========================================="

