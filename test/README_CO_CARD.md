# 小模型共卡混合部署实验指南

本文档说明如何使用已修复的代码进行小模型共卡混合部署实验。

## 目录结构

```
test/
├── exp_baseline/              # 基线测试（单任务，无资源限制）
│   ├── llm_baseline.py        # LLM 基线测试
│   └── resnet_baseline.py     # ResNet-50 基线测试
├── exp_static_slice/          # 静态资源切片实验
│   ├── llm_static_slice.py    # LLM 静态切片测试
│   └── resnet_static_slice.py # ResNet-50 静态切片测试
└── exp_dynamic/               # 多任务混部实验（中间件）
    ├── controller.py          # 任务控制器
    ├── sweep_static.py        # 静态配比批量实验
    ├── tasks_example.json     # 任务配置示例
    └── README.md              # 详细使用说明
```

## 已修复的问题

### 1. 内存参数优化
- **问题**：原始代码 `max_model_len=2048`, `gpu_memory_utilization=0.8` 导致单个模型占用过多显存
- **修复**：
  - `max_model_len` 默认改为 `512`（可从命令行参数调整）
  - `gpu_memory_utilization` 默认改为 `0.3`（支持多模型共卡）
  - `max_new_tokens` 默认改为 `16`（节省内存）

### 2. JSON 指标输出
- **问题**：基线脚本缺少 JSON 格式的性能指标输出
- **修复**：所有脚本都添加了 `--emit-metrics-json` 参数，输出标准化的性能指标

### 3. 导入路径修复
- **问题**：`sweep_static.py` 无法正确导入 `controller.py`
- **修复**：添加了正确的路径处理，确保可以导入本地模块

### 4. 资源限制值优化
- **问题**：任务配置中的资源限制值分配不合理
- **修复**：统一调整为每个任务 `10`（Cube Core，总共 4 个任务 = 40，但每个进程独立设置，硬件会自动调度）

## 快速开始

### 步骤 1: 运行基线测试（单任务）

#### LLM 基线测试
```bash
cd /vllm-workspace/test/exp_baseline
python3 llm_baseline.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --prompt "Hello, my name is" "The future of AI is" \
  --max-model-len 512 \
  --gpu-memory-utilization 0.3 \
  --max-new-tokens 16 \
  --repeat 5
```

#### ResNet-50 基线测试
```bash
python3 resnet_baseline.py \
  --batch 32 \
  --repeat 100 \
  --warmup 10
```

### 步骤 2: 运行静态资源切片测试（单任务）

#### LLM 静态切片测试
```bash
cd /vllm-workspace/test/exp_static_slice
python3 llm_static_slice.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --prompt "Hello, my name is" \
  --max-model-len 512 \
  --gpu-memory-utilization 0.25 \
  --max-new-tokens 16 \
  --repeat 3 \
  --res-limit-enabled true \
  --res-limit-type 0 \
  --res-limit-value 10
```

#### ResNet-50 静态切片测试
```bash
python3 resnet_static_slice.py \
  --batch 32 \
  --repeat 200 \
  --warmup 10 \
  --res-limit-enabled true \
  --res-limit-type 0 \
  --res-limit-value 10
```

### 步骤 3: 运行多任务混部实验（中间件）

#### 启动多个任务
```bash
cd /vllm-workspace/test/exp_dynamic
python3 controller.py --config tasks_example.json start
```

#### 查看任务状态
```bash
python3 controller.py --config tasks_example.json status
```

#### 停止所有任务
```bash
python3 controller.py --config tasks_example.json stop
```

#### 运行静态配比批量实验
```bash
python3 sweep_static.py \
  --config tasks_example.json \
  --duration 120 \
  --splits "10,10,10,10" "15,15,15,15" "5,5,5,5"
```

## 任务配置说明

`tasks_example.json` 定义了 4 个任务：
1. **llmA**: LLM 任务，资源限制 10
2. **resnetB**: ResNet-50 任务，资源限制 10
3. **llmB**: 另一个 LLM 任务，资源限制 10
4. **resnetC**: 另一个 ResNet-50 任务，资源限制 10

### 修改任务配置

可以编辑 `tasks_example.json` 来：
- 调整资源限制值（`--res-limit-value`）
- 修改模型路径
- 调整 batch size 和 repeat 次数
- 添加或删除任务

**注意**：
- 资源限制值范围：Cube Core (type=0) 为 1-20，Vector Core (type=1) 为 1-40
- 每个进程独立设置资源限制，硬件会自动调度和隔离
- 确保所有任务的 `gpu_memory_utilization` 总和不超过 1.0（建议总和 < 0.8）

## 性能指标说明

所有脚本都会输出 `METRIC_JSON` 格式的性能指标：

### LLM 指标
```json
{
  "metric": "llm_summary",
  "avg_latency_s": 0.123,
  "req_per_sec": 16.26,
  "prompts_per_batch": 2,
  "repeat": 5,
  "res_limit_enabled": true,
  "res_limit_type": 0,
  "res_limit_value": 10,
  "latencies_s": [0.120, 0.125, 0.121, 0.124, 0.123]
}
```

### ResNet 指标
```json
{
  "metric": "resnet_summary",
  "avg_iter_ms": 12.34,
  "throughput_ips": 2592.52,
  "batch": 32,
  "repeat": 200,
  "res_limit_enabled": true,
  "res_limit_type": 0,
  "res_limit_value": 10
}
```

## 验证资源限制设置

### 查看 Worker 进程日志

运行任务后，在终端输出中查找：
```
(EngineCore_DP0 pid=XXXXX) INFO ... Successfully set device resource limit: device_id=0, type=0, value=10
```

这表示资源限制已成功设置。

### 在主进程中验证（可能失败，这是正常的）

主进程和 worker 进程的 ACL 设备上下文是独立的，主进程获取到的值通常是默认值（20），而不是 worker 进程中设置的值。这是正常现象。

## 故障排查

### 1. 内存不足错误
```
ValueError: No available memory for the cache blocks
```
**解决方案**：
- 减小 `max_model_len`（如改为 256 或 512）
- 减小 `gpu_memory_utilization`（如改为 0.2 或 0.25）
- 减少并发任务数量

### 2. 无法导入 controller
```
ModuleNotFoundError: No module named 'controller'
```
**解决方案**：确保在 `exp_dynamic` 目录下运行脚本，或使用绝对路径导入

### 3. 资源限制设置失败
**解决方案**：
- 确保在 `set_device` 之后调用 `set_device_res_limit`
- 检查资源限制值是否在有效范围内（Cube Core: 1-20, Vector Core: 1-40）
- 查看 worker 进程日志确认是否成功设置

## 下一步实验

1. **性能隔离性测试**：对比不同资源限制值下的性能表现
2. **吞吐量测试**：测量多任务混部时的吞吐量变化
3. **时延波动测试**：分析并发场景下的时延抖动
4. **资源利用率测试**：监控 NPU 的 Cube/Vector Core 使用情况
5. **动态调度策略**：实现基于性能指标的动态资源调整

## 参考资料

- vLLM-Ascend 文档：`/vllm-workspace/vllm-ascend/`
- 资源限制实现：`/vllm-workspace/vllm-ascend/vllm_ascend/utils/device_res_limit.py`
- Worker 实现：`/vllm-workspace/vllm-ascend/vllm_ascend/worker/worker_v1.py`

