# 单卡多模型部署显存问题修复

## 问题描述

在运行 `run_dual_model.py` 时，模型2启动失败，错误信息：
```
ValueError: No available memory for the cache blocks. Try increasing `gpu_memory_utilization` when initializing the engine.
```

日志显示：
```
Available memory: 0, total memory: 65464696832
```

## 根本原因

1. **模型1结束后显存未释放**：vLLM 使用多进程架构，worker 进程在后台运行。即使删除主进程的 LLM 对象，worker 进程可能还在运行并占用显存。

2. **显存使用率设置过高**：两个模型各使用 0.25 的显存使用率（总共 0.5），但模型1可能实际占用了更多显存，导致模型2启动时可用显存为 0。

3. **顺序运行的问题**：`run_dual_model.py` 是顺序运行两个模型，需要确保模型1完全退出后才能启动模型2。

## 解决方案

### 方案1：修复后的 `run_dual_model.py`（已实现）

**修改内容**：
1. 添加了 `cleanup_memory()` 函数，用于清理显存
2. 在模型1结束后，显式删除 LLM 实例并清理显存
3. 等待足够的时间（8秒）让 worker 进程完全退出
4. 在模型2启动前再次清理显存
5. 添加了显存使用率检查，如果总使用率超过 0.8 会给出警告

**使用方法**：
```bash
# 降低显存使用率，确保两个模型可以顺序运行
python3 run_dual_model.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --cube-core-limit-1 10 \
  --vector-core-limit-1 20 \
  --cube-core-limit-2 10 \
  --vector-core-limit-2 20 \
  --gpu-memory-utilization-1 0.20 \
  --gpu-memory-utilization-2 0.20 \
  --repeat 10
```

**注意事项**：
- 建议每个模型的显存使用率不超过 0.2-0.25
- 总显存使用率不超过 0.5-0.6
- 模型1结束后会等待 8 秒，确保 worker 进程完全退出

### 方案2：使用 `controller_dual.py` 进行真正的并行运行（推荐）

`controller_dual.py` 使用独立的进程运行两个模型，可以真正并行执行，并且支持显存管理 API。

**使用方法**：
```bash
python3 controller_dual.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --cube-core-limit-1 10 \
  --vector-core-limit-1 20 \
  --cube-core-limit-2 10 \
  --vector-core-limit-2 20 \
  --gpu-memory-utilization-1 0.25 \
  --gpu-memory-utilization-2 0.25 \
  --reserve-memory-gb-1 2.0 \
  --reserve-memory-gb-2 2.0 \
  --memory-chunk-size-gb 1.0 \
  --repeat 10
```

**优势**：
- 真正的并行执行
- 支持显存管理 API，可以精确控制每个模型的可用显存
- 更好的资源隔离

### 方案3：使用显存管理 API 预先分配显存

使用 `acl.rt.malloc` 预先为每个模型分配显存，限制可用显存容量。

**示例代码**：
```python
from memory_manager import allocate_memory_for_experiment

# 为模型1分配 8GB 显存（假设总显存 32GB，1/4 = 8GB）
memory_manager_1 = allocate_memory_for_experiment(8.0, device_id=0)

# 运行模型1
llm1 = LLM(...)
# ... 运行推理 ...

# 释放模型1的显存
del llm1
memory_manager_1.free_all()

# 为模型2分配 8GB 显存
memory_manager_2 = allocate_memory_for_experiment(8.0, device_id=0)

# 运行模型2
llm2 = LLM(...)
# ... 运行推理 ...
```

## 最佳实践

1. **显存使用率设置**：
   - 单个模型：0.15-0.25
   - 两个模型并行：每个 0.15-0.20（总共 0.30-0.40）
   - 预留 20-30% 的显存缓冲

2. **使用 controller_dual.py 进行并行运行**：
   - 真正的并行执行
   - 更好的资源隔离
   - 支持显存管理 API

3. **监控显存使用**：
   - 使用 `npu-smi info` 监控显存使用情况
   - 在代码中检查可用显存：`torch_npu.npu.mem_get_info()`

4. **错误处理**：
   - 如果模型启动失败，检查可用显存
   - 降低显存使用率或使用显存管理 API

## 验证修复

运行以下命令验证修复是否成功：

```bash
cd /vllm-workspace/test/exp2_dual_model/scripts

# 测试顺序运行（修复后的版本）
python3 run_dual_model.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --cube-core-limit-1 10 \
  --vector-core-limit-1 20 \
  --cube-core-limit-2 10 \
  --vector-core-limit-2 20 \
  --gpu-memory-utilization-1 0.20 \
  --gpu-memory-utilization-2 0.20 \
  --repeat 5

# 测试并行运行（推荐）
python3 controller_dual.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --cube-core-limit-1 10 \
  --vector-core-limit-1 20 \
  --cube-core-limit-2 10 \
  --vector-core-limit-2 20 \
  --gpu-memory-utilization-1 0.25 \
  --gpu-memory-utilization-2 0.25 \
  --repeat 5
```

## 相关文件

- `run_dual_model.py` - 顺序运行两个模型的脚本（已修复）
- `controller_dual.py` - 并行运行两个模型的控制器（推荐使用）
- `memory_manager.py` - 显存管理 API 封装
- `test_resource_apis.py` - 显存管理和 AI Core 限制 API 测试

