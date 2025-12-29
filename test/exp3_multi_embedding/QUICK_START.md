# 快速开始指南

## 错误信息说明

如果看到以下错误：
```
embedding_instance.py: error: the following arguments are required: --instance-id, --model, --output-file
```

这是**正常的**，因为脚本需要指定必需的参数才能运行。

## 快速测试

### 方法1：使用测试脚本（推荐）

```bash
cd /vllm-workspace/test/exp3_multi_embedding
./test.sh
```

### 方法2：直接运行单个实例

```bash
cd /vllm-workspace/test/exp3_multi_embedding

python3 scripts/embedding_instance.py \
    --instance-id 1 \
    --model /vllm-workspace/models/Qwen3-Embedding-0.6B \
    --cube-core-limit 5 \
    --vector-core-limit 10 \
    --gpu-memory-utilization 0.15 \
    --max-model-len 8192 \
    --repeat 5 \
    --warmup 1 \
    --output-file results/raw_data/test_instance_1.json
```

### 方法3：运行多实例部署

```bash
cd /vllm-workspace/test/exp3_multi_embedding

python3 scripts/multi_instance_controller.py \
    --model /vllm-workspace/models/Qwen3-Embedding-0.6B \
    --num-instances 4 \
    --gpu-per-instance 0.2 \
    --memory-per-instance 0.15 \
    --repeat 10 \
    --warmup 2 \
    --output-dir results/raw_data
```

## 必需参数说明

### embedding_instance.py

- `--instance-id`: 实例 ID（整数，如 1, 2, 3...）
- `--model`: 模型路径（必需）
- `--output-file`: 输出文件路径（必需）

### multi_instance_controller.py

- `--model`: 模型路径（必需）

## 最小运行示例

### 单个实例（最小配置）

```bash
python3 scripts/embedding_instance.py \
    --instance-id 1 \
    --model /vllm-workspace/models/Qwen3-Embedding-0.6B \
    --output-file /tmp/test.json
```

### 多实例（最小配置）

```bash
python3 scripts/multi_instance_controller.py \
    --model /vllm-workspace/models/Qwen3-Embedding-0.6B \
    --num-instances 2
```

## 常见问题

### Q: 模型路径不存在怎么办？

A: 设置 `MODEL_PATH` 环境变量：
```bash
export MODEL_PATH=/path/to/your/model
./test.sh
```

或者直接指定：
```bash
python3 scripts/embedding_instance.py \
    --instance-id 1 \
    --model /path/to/your/model \
    --output-file /tmp/test.json
```

### Q: 如何查看所有可用参数？

A: 使用 `--help` 参数：
```bash
python3 scripts/embedding_instance.py --help
python3 scripts/multi_instance_controller.py --help
```

### Q: 如何查看结果？

A: 结果保存在 JSON 文件中，可以使用 `jq` 查看：
```bash
# 安装 jq (如果未安装)
# apt-get install jq  # Ubuntu/Debian
# yum install jq      # CentOS/RHEL

# 查看结果
cat results/raw_data/test_instance_1.json | jq .
```

## 下一步

查看完整文档：[README.md](README.md)

