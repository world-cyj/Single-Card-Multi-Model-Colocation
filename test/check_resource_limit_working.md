# 资源限制验证和 npu-smi 显示问题说明

## 问题描述

当设置了 `device_res_limit` 后，使用 `npu-smi info` 观察时发现 `AICore(%)` 一直显示为 0。

## 原因分析

### 1. npu-smi 显示的是硬件级别利用率

`npu-smi info` 显示的是**硬件级别的利用率**，而不是进程级别的资源限制。当使用 `aclrtSetDeviceResLimit` 设置资源限制时：

- **资源限制**：在**进程级别**生效，限制该进程只能使用指定数量的 AI Core
- **npu-smi 显示**：显示的是**整个 NPU 硬件**的利用率，可能无法正确反映进程级别的限制

### 2. 资源限制的工作原理

```
进程1: 设置 Cube Core = 10
  ↓
NPU 硬件: 总共 20 个 Cube Core
  ↓
进程1 只能使用 10 个 Cube Core（由硬件调度器保证）
  ↓
npu-smi: 可能显示为 0% 或无法正确显示限制后的利用率
```

### 3. 为什么显示为 0？

可能的原因：
1. **任务执行时间短**：如果推理任务很快完成，npu-smi 采样时可能刚好没有任务在运行
2. **资源限制生效但显示不准确**：npu-smi 无法区分是资源限制导致的低利用率还是空闲
3. **需要持续运行**：npu-smi 需要持续运行的任务才能显示利用率

## 验证资源限制是否生效的方法

### 方法 1: 检查 Worker 进程日志

最直接的方法是查看 worker 进程日志，应该看到：

```
(EngineCore_DP0 pid=XXXXX) INFO ... Successfully set device resource limit: device_id=0, type=0, value=10
```

如果没有这条日志，说明资源限制没有设置成功。

**检查方法**：
```bash
# 运行实验时，查找日志中的资源限制设置消息
tail -f logs/*.log | grep "Successfully set device resource limit"

# 或者在终端输出中查找
python3 run_single_model.py ... 2>&1 | grep "Successfully set device resource limit"
```

### 方法 2: 性能对比测试

如果资源限制生效，不同限制值应该有不同的性能表现：

```bash
# 测试 1: Cube Core = 5
python3 verify_resource_limit.py --cube-core-limit 5 --repeat 20

# 测试 2: Cube Core = 20
python3 verify_resource_limit.py --cube-core-limit 20 --repeat 20
```

**预期结果**：
- `cube-core-limit=5` 的平均延迟应该**明显大于** `cube-core-limit=20`
- 如果性能差异明显，说明资源限制生效了

### 方法 3: 使用验证脚本

运行专门的验证脚本：

```bash
cd /vllm-workspace/test
python3 verify_resource_limit.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --cube-core-limit 10 \
  --repeat 30
```

这个脚本会：
1. 设置资源限制
2. 持续运行推理任务
3. 显示性能统计
4. 提示如何验证资源限制是否生效

### 方法 4: 在任务运行期间观察

```bash
# 终端1: 运行实验
python3 scripts/run_single_model.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --cube-core-limit 10 \
  --repeat 50  # 增加重复次数，持续运行

# 终端2: 持续观察（每秒刷新）
watch -n 1 npu-smi info

# 或者观察进程
watch -n 1 "ps aux | grep python | grep -v grep"
```

### 方法 5: 使用 ACL 工具验证

如果安装了 CANN 工具，可以使用 ACL 相关的工具来验证：

```bash
# 查看设备资源限制（需要在 worker 进程中）
# 这需要修改代码，在 worker 进程中调用 get_device_res_limit
```

## 正确的验证流程

### 步骤 1: 确认资源限制设置成功

```bash
# 运行实验，查找日志
python3 exp1_single_model/scripts/run_single_model.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --cube-core-limit 10 \
  --repeat 5 \
  2>&1 | grep -i "successfully set device resource limit"
```

应该看到：
```
INFO ... Successfully set device resource limit: device_id=0, type=0, value=10
```

### 步骤 2: 性能对比测试

```bash
# 测试低资源限制
python3 exp1_single_model/scripts/run_single_model.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --cube-core-limit 5 \
  --repeat 10 \
  --output-dir /tmp/test1

# 测试高资源限制
python3 exp1_single_model/scripts/run_single_model.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --cube-core-limit 20 \
  --repeat 10 \
  --output-dir /tmp/test2

# 对比结果
echo "Cube Core = 5 的性能:"
cat /tmp/test1/cube5_vector20.json | grep avg_latency_s

echo "Cube Core = 20 的性能:"
cat /tmp/test2/cube20_vector20.json | grep avg_latency_s
```

**如果资源限制生效**：
- Cube Core = 5 的平均延迟应该明显大于 Cube Core = 20
- 差异可能达到 2-4 倍（取决于任务特性）

### 步骤 3: 持续运行观察

```bash
# 使用验证脚本持续运行
python3 verify_resource_limit.py \
  --cube-core-limit 10 \
  --repeat 100
```

在另一个终端持续观察 npu-smi，即使显示为 0%，只要性能对比测试有差异，就说明资源限制生效了。

## 关于 npu-smi 显示为 0 的说明

### 这是正常现象吗？

**是的，这可能是正常现象**，原因：

1. **npu-smi 显示的是硬件利用率**，而不是进程级别的资源限制
2. **资源限制在硬件调度层面生效**，但 npu-smi 可能无法准确反映
3. **任务执行时间短**时，采样间隔可能导致显示为 0

### 如何确认资源限制真的生效？

**最佳验证方法**：
1. ✅ 检查 worker 进程日志（确认设置成功）
2. ✅ 性能对比测试（不同限制值有性能差异）
3. ⚠️  npu-smi 显示（可能不准确，仅供参考）

### 如果性能对比没有差异？

如果不同资源限制值的性能没有明显差异，可能的原因：

1. **资源限制没有真正生效**
   - 检查日志确认是否设置成功
   - 检查 `device_res_limit_config` 配置是否正确传递

2. **任务不够计算密集**
   - 增加 `max-model-len` 或 `max-new-tokens`
   - 使用更大的模型

3. **其他瓶颈**
   - 可能是内存带宽、IO 等成为瓶颈
   - AI Core 数量不是限制因素

## 建议

1. **不要依赖 npu-smi 的显示**来判断资源限制是否生效
2. **使用性能对比测试**作为主要验证方法
3. **检查 worker 进程日志**确认资源限制设置成功
4. **运行批量实验**，观察不同资源限制值下的性能曲线，如果曲线有明显变化，说明资源限制生效

## 快速验证命令

```bash
# 快速验证：对比不同资源限制的性能
cd /vllm-workspace/test

echo "测试 Cube Core = 5..."
time python3 exp1_single_model/scripts/run_single_model.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --cube-core-limit 5 \
  --repeat 5 > /tmp/low_limit.log 2>&1

echo "测试 Cube Core = 20..."
time python3 exp1_single_model/scripts/run_single_model.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --cube-core-limit 20 \
  --repeat 5 > /tmp/high_limit.log 2>&1

echo "对比结果:"
echo "Cube Core = 5 的平均延迟:"
grep "平均延迟" /tmp/low_limit.log
echo "Cube Core = 20 的平均延迟:"
grep "平均延迟" /tmp/high_limit.log
```

如果两个延迟有**明显差异**（如 1.5 倍以上），说明资源限制生效了！

