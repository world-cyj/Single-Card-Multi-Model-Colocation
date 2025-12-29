# 多实例 Embedding 模型部署实验

参考 vLLM Production Stack 设计理念，在单卡上部署多个 Embedding 模型实例。

## 设计理念

参考 vLLM Production Stack 的资源分配策略：

- **replicaCount**: 4 - 启动4个模型实例副本
- **requestGPU**: 0.2 - 每个实例分配20%的GPU资源
- **gpuMemoryUtilization**: 0.15 - 每个实例使用15%的GPU显存

### 资源分配说明

- **GPU 使用率**：4 × 20% = 80%，留有20%缓冲
- **显存分配**：4 × 15% = 60%，确保不会显存溢出
- **并发处理**：4个实例可同时处理不同的 Embedding 请求

## 文件结构

```
exp3_multi_embedding/
├── scripts/
│   ├── embedding_instance.py          # 单个 Embedding 实例运行脚本
│   └── multi_instance_controller.py   # 多实例部署控制器
├── results/
│   ├── raw_data/                      # 原始结果数据
│   └── logs/                          # 日志文件
└── README.md                          # 本文档
```

## 使用方法

### 重要提示：模型路径

⚠️ **vLLM 在某些配置下可能对本地路径有验证限制**，建议：
- 优先使用 HuggingFace 模型 ID（如 `Qwen/Qwen3-Embedding-0.6B`）
- 如果必须使用本地路径，确保路径格式正确且模型已完整下载

### 1. 基本使用（推荐使用 HuggingFace 模型 ID）

```bash
cd /vllm-workspace/test/exp3_multi_embedding

python3 scripts/multi_instance_controller.py \
  --model Qwen/Qwen3-Embedding-0.6B \
  --num-instances 4 \
  --gpu-per-instance 0.2 \
  --memory-per-instance 0.15 \
  --output-dir results/raw_data
```

### 1.1 使用本地路径

```bash
python3 scripts/multi_instance_controller.py \
  --model /vllm-workspace/models/Qwen3-Embedding-0.6B \
  --num-instances 4 \
  --gpu-per-instance 0.2 \
  --memory-per-instance 0.15 \
  --output-dir results/raw_data
```

### 2. 自定义配置

```bash
python3 scripts/multi_instance_controller.py \
  --model /vllm-workspace/models/Qwen3-Embedding-0.6B \
  --num-instances 4 \
  --gpu-per-instance 0.2 \
  --memory-per-instance 0.15 \
  --total-cube-cores 20 \
  --total-vector-cores 40 \
  --cube-core-allocation equal \
  --max-model-len 8192 \
  --repeat 10 \
  --warmup 2 \
  --start-delay 5.0 \
  --output-dir results/raw_data
```

### 3. 单个实例测试

```bash
python3 scripts/embedding_instance.py \
  --instance-id 1 \
  --model /vllm-workspace/models/Qwen3-Embedding-0.6B \
  --cube-core-limit 5 \
  --vector-core-limit 10 \
  --gpu-memory-utilization 0.15 \
  --max-model-len 8192 \
  --repeat 10 \
  --output-file results/raw_data/instance_1.json
```

## 参数说明

### multi_instance_controller.py

#### 基础参数
- `--model`: 模型路径（必需）
- `--num-instances`: 实例数量，默认 4
- `--experiment-id`: 实验 ID（可选）

#### 资源分配参数
- `--gpu-per-instance`: 每个实例的 GPU 资源占比 (0-1)，默认 0.2（20%）
- `--memory-per-instance`: 每个实例的显存使用率 (0-1)，默认 0.15（15%）
- `--reserve-memory-gb-per-instance`: 每个实例预分配显存大小（GB），默认 0.0
- `--memory-chunk-size-gb`: 显存分配块大小（GB），默认 1.0

#### AI Core 分配参数
- `--total-cube-cores`: 总 Cube Core 数量，默认 20
- `--total-vector-cores`: 总 Vector Core 数量，默认 40
- `--cube-core-allocation`: 分配策略，`equal`（均分）或 `proportional`（按比例），默认 `equal`

#### 模型配置参数
- `--max-model-len`: 最大序列长度，默认 8192
- `--dtype`: 数据类型，默认 `float16`

#### 测试配置参数
- `--test-prompts`: 测试 prompt 列表
- `--repeat`: 每个实例的重复测试次数，默认 10
- `--warmup`: 预热次数，默认 2

#### 启动配置参数
- `--start-delay`: 实例之间的启动延迟（秒），默认 5.0
- `--duration`: 运行时长（秒），None 表示运行到完成

#### 输出配置参数
- `--output-dir`: 结果输出目录，默认 `results/raw_data`

### embedding_instance.py

#### 必需参数
- `--instance-id`: 实例 ID（用于标识）
- `--model`: 模型路径
- `--output-file`: 结果输出文件路径

#### 其他参数
- 与 `multi_instance_controller.py` 类似的参数，但针对单个实例

## 资源分配策略

### Equal（均分）

每个实例获得相等的 AI Core 资源：

```
总 Cube Core: 20, 实例数: 4
每个实例: 20 / 4 = 5 个 Cube Core

总 Vector Core: 40, 实例数: 4
每个实例: 40 / 4 = 10 个 Vector Core
```

### Proportional（按比例）

根据 `--gpu-per-instance` 按比例分配：

```
总 GPU: 4 × 0.2 = 0.8 (80%)
实例1 GPU 占比: 0.2 / 0.8 = 25%
实例1 Cube Core: 20 × 25% = 5
```

## 输出结果

### 单个实例结果

每个实例会生成一个 JSON 文件，包含：

```json
{
  "instance_id": 1,
  "model": "/vllm-workspace/models/Qwen3-Embedding-0.6B",
  "cube_core_limit": 5,
  "vector_core_limit": 10,
  "gpu_memory_utilization": 0.15,
  "metrics": {
    "avg_latency_s": 0.123,
    "avg_throughput_req_per_sec": 8.13,
    "min_latency_s": 0.098,
    "max_latency_s": 0.156,
    "p50_latency_s": 0.120,
    "p95_latency_s": 0.150,
    "p99_latency_s": 0.154,
    "avg_embedding_size": 768
  },
  "timestamp": "2025-12-26 10:30:00"
}
```

### 合并结果

控制器会生成一个合并的 JSON 文件，包含所有实例的结果和汇总统计：

```json
{
  "experiment_id": "multi_embedding_4inst_gpu0.20_mem0.15",
  "num_instances": 4,
  "gpu_per_instance": 0.2,
  "memory_per_instance": 0.15,
  "total_gpu_utilization": 0.8,
  "total_memory_utilization": 0.6,
  "instances": [...],
  "summary": {
    "total_throughput": 32.52,
    "avg_latency": 0.123,
    "min_latency": 0.098,
    "max_latency": 0.156
  }
}
```

## 依赖关系

本实验依赖 `exp1_single_model/scripts/memory_manager.py` 模块，用于显存管理。

导入路径会在运行时动态添加，确保可以正确导入。

## 注意事项

1. **模型格式**：确保使用 Embedding 模型（如 Qwen3-Embedding-0.6B）
2. **资源限制**：确保总资源使用不超过硬件限制
3. **启动延迟**：建议设置足够的启动延迟，避免初始化竞争
4. **显存管理**：如果需要精确控制显存，可以使用 `--reserve-memory-gb-per-instance`

## 示例场景

### 场景1：4实例均分资源

```bash
python3 scripts/multi_instance_controller.py \
  --model /vllm-workspace/models/Qwen3-Embedding-0.6B \
  --num-instances 4 \
  --gpu-per-instance 0.2 \
  --memory-per-instance 0.15 \
  --cube-core-allocation equal
```

### 场景2：2实例高资源分配

```bash
python3 scripts/multi_instance_controller.py \
  --model /vllm-workspace/models/Qwen3-Embedding-0.6B \
  --num-instances 2 \
  --gpu-per-instance 0.4 \
  --memory-per-instance 0.3 \
  --cube-core-allocation proportional
```

### 场景3：带显存预分配

```bash
python3 scripts/multi_instance_controller.py \
  --model /vllm-workspace/models/Qwen3-Embedding-0.6B \
  --num-instances 4 \
  --gpu-per-instance 0.2 \
  --memory-per-instance 0.15 \
  --reserve-memory-gb-per-instance 1.0
```

## 故障排查

### 问题1：内存不足

**症状**：模型初始化失败，OOM 错误

**解决方案**：
- 减少 `--num-instances`
- 降低 `--memory-per-instance`
- 降低 `--max-model-len`

### 问题2：实例启动失败

**症状**：部分实例无法启动

**解决方案**：
- 增加 `--start-delay`，避免初始化竞争
- 检查资源分配是否合理
- 查看日志文件

### 问题3：导入错误

**症状**：`无法解析导入 "memory_manager"`

**解决方案**：
- 这是 IDE 的静态分析警告，不影响运行时
- 运行时路径会动态添加，导入应该正常
- 如果运行时仍有问题，检查 `exp1_single_model/scripts/memory_manager.py` 是否存在

## 参考文档

- [vLLM Production Stack 文档](https://docs.vllm.ai/)
- [Embedding 模型使用指南](../exp1_single_model/README.md)
- [显存管理说明](../MEMORY_MANAGEMENT.md)

