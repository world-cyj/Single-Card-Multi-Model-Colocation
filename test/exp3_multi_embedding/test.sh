#!/bin/bash
# 多实例 Embedding 模型部署测试脚本

set -e

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 默认使用 HuggingFace 模型 ID，避免本地路径验证问题
# 如果使用本地路径，请设置 MODEL_PATH 环境变量
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-Embedding-0.6B}"

echo "============================================================"
echo "多实例 Embedding 模型部署测试"
echo "============================================================"
echo "模型路径/ID: $MODEL_PATH"
echo "============================================================"

# 如果 MODEL_PATH 是本地路径，检查是否存在
if [[ "$MODEL_PATH" == /* ]]; then
    if [ ! -d "$MODEL_PATH" ]; then
        echo "⚠️  警告: 模型路径不存在: $MODEL_PATH"
        echo "请设置 MODEL_PATH 环境变量指向正确的模型路径"
        echo "或者使用 HuggingFace 模型 ID，例如: export MODEL_PATH=Qwen/Qwen3-Embedding-0.6B"
        exit 1
    fi
else
    echo "使用 HuggingFace 模型 ID，将从 Hub 下载（如果未缓存）"
fi

# 创建结果目录
RESULTS_DIR="$BASE_DIR/results/raw_data"
mkdir -p "$RESULTS_DIR"

echo ""
echo "============================================================"
echo "测试1: 单个实例测试"
echo "============================================================"
python3 "$BASE_DIR/scripts/embedding_instance.py" \
    --instance-id 1 \
    --model "$MODEL_PATH" \
    --cube-core-limit 5 \
    --vector-core-limit 10 \
    --gpu-memory-utilization 0.15 \
    --max-model-len 8192 \
    --repeat 5 \
    --warmup 1 \
    --output-file "$RESULTS_DIR/test_instance_1.json"

echo ""
echo "============================================================"
echo "测试2: 多实例部署（2个实例）"
echo "============================================================"
python3 "$BASE_DIR/scripts/multi_instance_controller.py" \
    --model "$MODEL_PATH" \
    --num-instances 2 \
    --gpu-per-instance 0.3 \
    --memory-per-instance 0.2 \
    --cube-core-allocation equal \
    --max-model-len 8192 \
    --repeat 5 \
    --warmup 1 \
    --start-delay 5.0 \
    --output-dir "$RESULTS_DIR"

echo ""
echo "============================================================"
echo "测试完成"
echo "============================================================"
echo "结果文件保存在: $RESULTS_DIR"
ls -lh "$RESULTS_DIR"

