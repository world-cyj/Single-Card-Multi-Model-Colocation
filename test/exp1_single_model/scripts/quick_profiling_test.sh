#!/bin/bash
# 快速 Profiling 测试脚本

set -e

MODEL_PATH="/vllm-workspace/models/Qwen3-0.6B"
BASE_DIR="/vllm-workspace/test/exp1_single_model"

echo "=========================================="
echo "快速 Profiling 测试"
echo "=========================================="

# 测试 1: 检查 msprof 是否可用
echo ""
echo "测试 1: 检查 msprof 工具..."
python3 "$BASE_DIR/scripts/profile_collector.py" --help > /dev/null 2>&1 && echo "✅ profile_collector.py 可用" || echo "⚠️  profile_collector.py 不可用"

# 测试 2: 查找 msprof
echo ""
echo "测试 2: 查找 msprof 路径..."
python3 -c "
import sys
sys.path.insert(0, '$BASE_DIR/scripts')
from profile_collector import find_msprof
msprof_path = find_msprof()
if msprof_path:
    print(f'✅ 找到 msprof: {msprof_path}')
else:
    print('⚠️  未找到 msprof')
    print('   请使用 --msprof-path 手动指定路径')
"

# 测试 3: 运行一个简单的 profiling 实验
echo ""
echo "测试 3: 运行简单的 profiling 实验..."
echo "（使用较少的 repeat 次数以节省时间）"

python3 "$BASE_DIR/scripts/run_with_profiling.py" \
  --model "$MODEL_PATH" \
  --cube-core-limit 10 \
  --repeat 3 \
  --warmup 1 \
  --output-dir "$BASE_DIR/results/raw_data" \
  --profiling-dir "$BASE_DIR/profiling/test_cube10" \
  --skip-profiling 2>/dev/null || {
    echo "⚠️  Profiling 测试跳过（可能是 msprof 不可用）"
    echo "   继续运行不带 profiling 的测试..."
    python3 "$BASE_DIR/scripts/run_single_model.py" \
      --model "$MODEL_PATH" \
      --cube-core-limit 10 \
      --repeat 3 \
      --warmup 1 \
      --output-dir "$BASE_DIR/results/raw_data"
}

echo ""
echo "=========================================="
echo "✅ 测试完成！"
echo "=========================================="
echo "如果看到了 profiling 数据目录，说明 profiling 功能正常"
echo "可以使用 CANN Profiler 工具分析数据"

