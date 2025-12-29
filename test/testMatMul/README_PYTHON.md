# Python 版本的资源限制测试

## 概述

这是 `force_resource_limit_test.cpp` 的 Python 版本实现，用于测试 NPU 资源限制功能和空分复用效果。

## 关键改进

### 1. 正确的资源限制设置时机

**重要**：资源限制必须在 ACL 初始化后、算子执行前设置！

```python
# 步骤1: 初始化 ACL（设置设备）
torch_npu.npu.set_device(device_id)

# 步骤2: 立即设置资源限制（必须在算子执行之前）
acl.rt.set_device_res_limit(device_id, ACL_RT_DEV_RES_CUBE_CORE, cube_limit)
acl.rt.set_device_res_limit(device_id, ACL_RT_DEV_RES_VECTOR_CORE, vector_limit)

# 步骤3: 执行算子（此时资源限制已生效）
result = torch.matmul(a, b)
```

### 2. 与 C++ 版本的对应关系

| C++ 函数 | Python 对应 |
|---------|------------|
| `aclInit("")` | `torch_npu.npu.set_device(device_id)` |
| `aclrtSetDevice(deviceId)` | 同上（自动完成） |
| `aclrtSetDeviceResLimit()` | `acl.rt.set_device_res_limit()` |
| `aclnnMatmul()` | `torch.matmul()` |

## 文件说明

- `force_resource_limit_test.py` - 主测试脚本（Python版本）
- `runkf_python.sh` - 自动化测试脚本（Python版本）
- `quick_test.py` - 快速验证脚本

## 使用方法

### 1. 快速测试

```bash
cd /vllm-workspace/test/testMatMul

# 快速验证资源限制设置
python3 quick_test.py
```

### 2. 单次测试

```bash
# 基准测试（无资源限制）
python3 force_resource_limit_test.py baseline --iterations 100

# 50% 资源限制测试
python3 force_resource_limit_test.py single_limited_50 --iterations 100

# 25% 资源限制测试
python3 force_resource_limit_test.py single_limited_25 --iterations 100

# 75% 资源限制测试
python3 force_resource_limit_test.py single_limited_75 --iterations 100
```

### 3. 并行测试（空分复用验证）

```bash
# 在后台运行两个进程，各使用50%资源
python3 force_resource_limit_test.py parallel_proc1 --cube-limit 10 --vector-limit 20 --iterations 100 &
python3 force_resource_limit_test.py parallel_proc2 --cube-limit 10 --vector-limit 20 --iterations 100 &

# 等待完成
wait
```

### 4. 自动化测试（推荐）

```bash
# 运行完整的自动化测试套件
./runkf_python.sh
```

这会执行：
1. 基准测试（无资源限制）
2. 单进程50%资源限制测试
3. 并行测试（两个进程各50%资源）
4. 结果分析和报告生成

## 验证资源限制是否生效

### 方法1：使用 npu-smi

在运行测试时，在另一个终端运行：

```bash
# 查看 AI Core 使用率
watch -n 1 "npu-smi info -i 0 -t usages"
```

如果资源限制生效，应该看到：
- **Cube Core 使用率**：接近设置的百分比（例如设置10个，应该看到约50%）
- **Vector Core 使用率**：接近设置的百分比

### 方法2：性能对比

对比不同资源限制下的性能：
- 无限制 vs 50%限制：性能应该下降（但不应是50%）
- 50%限制 vs 并行两个50%：并行应该比串行快

### 方法3：查看日志

测试脚本会输出详细的日志，包括：
- 资源限制设置是否成功
- 当前资源限制值
- 性能数据

## 常见问题

### Q1: AI Core 使用率仍然为 0

**可能原因**：
1. 资源限制设置时机不对（必须在算子执行前设置）
2. 算子没有真正执行（需要同步等待）
3. `npu-smi` 监控延迟

**解决方法**：
1. 确保按照正确的顺序设置：`set_device` → `set_device_res_limit` → 执行算子
2. 使用 `torch_npu.npu.synchronize()` 确保算子执行完成
3. 运行长时间测试（100+ 次迭代）以获得稳定的监控数据

### Q2: 资源限制设置失败

**检查**：
```python
ret = acl.rt.set_device_res_limit(device_id, ACL_RT_DEV_RES_CUBE_CORE, cube_limit)
if ret != 0:
    print(f"ERROR: Failed to set resource limit, error_code={ret}")
```

**常见错误码**：
- 非0：设置失败，检查设备ID和限制值是否合理

### Q3: 并行测试失败

**可能原因**：
1. 资源限制设置不正确
2. 两个进程竞争同一资源
3. 显存不足

**解决方法**：
1. 确保每个进程设置不同的资源限制（例如各50%）
2. 检查进程是否真正并行运行（使用 `ps aux | grep python`）
3. 降低矩阵大小或迭代次数

## 与 vLLM 集成的关键点

在 vLLM 中集成资源限制时，需要确保：

1. **调用时机**：在 `NPUPlatform.set_device()` 之后、模型初始化之前设置
2. **进程隔离**：每个 worker 进程独立设置自己的资源限制
3. **验证方法**：通过性能对比和 `npu-smi` 监控验证

参考实现：
- `vllm_ascend/worker/worker_v1.py` - Worker 初始化
- `vllm_ascend/utils/device_res_limit.py` - 资源限制工具函数

## 性能基准

在昇腾 910B3 上的预期性能（8192x8192 矩阵乘法）：

| 资源限制 | 平均时间/迭代 | 说明 |
|---------|-------------|------|
| 无限制 | ~XX ms | 基准性能 |
| 50% Cube | ~XX ms | 性能下降约20-30% |
| 25% Cube | ~XX ms | 性能下降约40-50% |
| 并行 2x50% | ~XX ms | 接近单进程50%的性能 |

*注：实际性能取决于硬件配置和工作负载*

## 下一步

1. **验证资源限制生效**：运行 `quick_test.py` 并监控 `npu-smi`
2. **性能测试**：运行完整的自动化测试套件
3. **集成到 vLLM**：参考本实现修改 vLLM 的资源限制设置时机

## 相关文件

- C++ 版本：`force_resource_limit_test.cpp`, `runkf.sh`
- vLLM 集成：`vllm_ascend/utils/device_res_limit.py`
- 测试脚本：`test/test_resource_apis.py`

