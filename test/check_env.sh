#!/bin/bash
# 检查 vllm-ascend 相关环境变量配置

echo "=========================================="
echo "vllm-ascend 环境变量检查"
echo "=========================================="
echo

# 检查 LD_LIBRARY_PATH
echo "[1] LD_LIBRARY_PATH 检查:"
if echo "$LD_LIBRARY_PATH" | grep -q "Ascend/driver/lib64/driver"; then
    echo "  ✅ Ascend driver 路径已配置"
    echo "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -n "Ascend/driver/lib64/driver" | sed 's/^/    /'
else
    echo "  ❌ Ascend driver 路径未配置"
    echo "  请运行: source ~/.bashrc 或重新登录"
fi
echo

# 检查 VLLM_WORKER_MULTIPROC_METHOD
echo "[2] VLLM_WORKER_MULTIPROC_METHOD:"
if [ -n "$VLLM_WORKER_MULTIPROC_METHOD" ]; then
    echo "  ✅ 已设置: $VLLM_WORKER_MULTIPROC_METHOD"
else
    echo "  ⚠️  未设置（建议设置为 'spawn'）"
fi
echo

# 检查 VLLM_USE_MODELSCOPE
echo "[3] VLLM_USE_MODELSCOPE:"
if [ -n "$VLLM_USE_MODELSCOPE" ]; then
    echo "  ✅ 已设置: $VLLM_USE_MODELSCOPE"
else
    echo "  ⚠️  未设置（可选，用于加速模型下载）"
fi
echo

# 检查 PYTORCH_NPU_ALLOC_CONF
echo "[4] PYTORCH_NPU_ALLOC_CONF:"
if [ -n "$PYTORCH_NPU_ALLOC_CONF" ]; then
    echo "  ✅ 已设置: $PYTORCH_NPU_ALLOC_CONF"
else
    echo "  ⚠️  未设置（推荐设置为 'max_split_size_mb:256'）"
fi
echo

# 检查配置文件
echo "[5] 配置文件检查:"
if grep -q "Ascend/driver/lib64/driver" ~/.bashrc 2>/dev/null; then
    echo "  ✅ ~/.bashrc 已配置"
else
    echo "  ❌ ~/.bashrc 未配置"
fi

if grep -q "Ascend/driver/lib64/driver" /etc/profile 2>/dev/null; then
    echo "  ✅ /etc/profile 已配置（全局）"
else
    echo "  ⚠️  /etc/profile 未配置（需要 root 权限）"
fi
echo

echo "=========================================="
echo "提示: 如果环境变量未生效，请运行:"
echo "  source ~/.bashrc"
echo "或重新打开终端"
echo "=========================================="

