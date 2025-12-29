#!/bin/bash
# 实验二快速测试脚本

set -e

MODEL_PATH="/vllm-workspace/models/Qwen3-0.6B"
# SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# BASE_DIR="$(dirname "$SCRIPT_DIR")"
BASE_DIR="/vllm-workspace/test/exp2_dual_model"

echo "=========================================="
echo "实验二：双模型 AI Core 限制和显存竞争测试"
echo "=========================================="

# 测试1: 单次双模型运行
echo ""
echo "测试1: 单次双模型运行"
python3 "$BASE_DIR/scripts/controller_dual.py" \
  --model "$MODEL_PATH" \
  --cube-core-limit-1 10 \
  --vector-core-limit-1 20 \
  --gpu-memory-utilization-1 0.25 \
  --cube-core-limit-2 10 \
  --vector-core-limit-2 20 \
  --gpu-memory-utilization-2 0.25 \
  --repeat 5 \
  --warmup 1 \
  --output-dir "$BASE_DIR/results/raw_data"

# 测试2: 小范围 Cube Core 扫描
echo ""
echo "测试2: 小范围 Cube Core 扫描（5, 10, 15）"
python3 "$BASE_DIR/scripts/run_sweep.py" \
  --model "$MODEL_PATH" \
  --sweep-type cube \
  --cube-cores "5,10,15" \
  --vector-core-limit 20 \
  --gpu-memory-utilization-1 0.20 \
  --gpu-memory-utilization-2 0.20 \
  --repeat 5 \
  --warmup 1 \
  --output-dir "$BASE_DIR/results/raw_data" \
  --delay-between-runs 5

# 测试3: 显存带宽竞争扫描
echo ""
echo "测试3: 显存带宽竞争扫描（0.20, 0.30, 0.40）"
python3 "$BASE_DIR/scripts/run_sweep.py" \
  --model "$MODEL_PATH" \
  --sweep-type memory \
  --cube-core-limit 10 \
  --vector-core-limit 20 \
  --memory-utilizations "0.20,0.30,0.40" \
  --repeat 5 \
  --warmup 1 \
  --output-dir "$BASE_DIR/results/raw_data" \
  --delay-between-runs 5

# 测试4: 分析结果
echo ""
echo "测试4: 分析结果并生成曲线图"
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

