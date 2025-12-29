# 显存管理和 AI Core 资源限制 API 测试

## 概述

本测试文件 `test_resource_apis.py` 用于测试两个核心 API：

1. **显存管理 API**：使用 `acl.rt.malloc` 和 `acl.rt.free` 控制显存容量
2. **AI Core 资源限制 API**：使用 `acl.rt.set_device_res_limit` 限制 Cube 和 Vector Core 数量

这些 API 是实现昇腾 910B3 单卡多模型部署的基础。

## 功能说明

### 1. 显存管理 API

- **模块**: `memory_manager.py` (位于 `test/exp1_single_model/scripts/`)
- **功能**: 
  - 使用 `acl.rt.malloc(size, policy)` 申请显存
  - 使用 `acl.rt.free(dev_ptr)` 释放显存
  - 支持大页内存优先、仅大页、仅普通页等策略
- **用途**: 通过预分配显存来控制可用显存容量，模拟多模型共享显存场景

### 2. AI Core 资源限制 API

- **模块**: `vllm_ascend.utils.device_res_limit`
- **功能**:
  - 使用 `acl.rt.set_device_res_limit(device_id, type, value)` 设置资源限制
  - 支持分别设置 Cube Core (type=0) 和 Vector Core (type=1)
  - Cube Core 范围: 1-20
  - Vector Core 范围: 1-40
- **用途**: 限制每个模型实例可用的 AI Core 数量，实现资源隔离

## 使用方法

### 基本用法

```bash
# 使用默认参数（1/4 显存，2 个 Cube Core，4 个 Vector Core）
cd /vllm-workspace/test
python3 test_resource_apis.py
```

### 自定义参数

```bash
# 分配 1/2 显存，设置 4 个 Cube Core，8 个 Vector Core
python3 test_resource_apis.py \
  --memory-fraction 0.5 \
  --cube-cores 4 \
  --vector-cores 8 \
  --device-id 0 \
  --hold-duration 10
```

### 测试模式

```bash
# 仅测试显存管理
python3 test_resource_apis.py --test-mode memory

# 仅测试 AI Core 限制
python3 test_resource_apis.py --test-mode aicore

# 测试组合使用
python3 test_resource_apis.py --test-mode combined

# 测试全部（默认）
python3 test_resource_apis.py --test-mode all
```

## 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--memory-fraction` | float | 0.25 | 显存分配比例（0.0-1.0），例如 0.25 表示 1/4 |
| `--cube-cores` | int | 2 | Cube Core 数量限制（1-20） |
| `--vector-cores` | int | 4 | Vector Core 数量限制（1-40） |
| `--device-id` | int | 0 | NPU 设备 ID |
| `--hold-duration` | int | 5 | 保持资源的时间（秒） |
| `--test-mode` | str | all | 测试模式：memory/aicore/combined/all |

## 测试场景示例

### 场景1：单模型资源限制

```bash
# 为单个模型分配 1/4 显存，限制 2 个 Cube Core，4 个 Vector Core
python3 test_resource_apis.py \
  --memory-fraction 0.25 \
  --cube-cores 2 \
  --vector-cores 4 \
  --test-mode combined
```

### 场景2：多模型资源分配

假设要在单卡上部署 4 个小模型，每个模型分配 1/4 资源：

```bash
# 模型1：1/4 显存，2 个 Cube Core，4 个 Vector Core
python3 test_resource_apis.py \
  --memory-fraction 0.25 \
  --cube-cores 2 \
  --vector-cores 4 \
  --test-mode combined

# 模型2：1/4 显存，2 个 Cube Core，4 个 Vector Core
# （需要在不同的进程或脚本中运行）
```

### 场景3：验证资源限制

```bash
# 先设置资源限制
python3 test_resource_apis.py --test-mode aicore --cube-cores 2 --vector-cores 4

# 然后运行模型推理，验证资源限制是否生效
```

## 预期输出

```
============================================================
显存管理和 AI Core 资源限制 API 测试
============================================================
测试模式: all
显存分配比例: 25.0%
AI Core 限制: Cube = 2, Vector = 4
设备 ID: 0
============================================================

============================================================
测试1: 显存管理 API
============================================================
总显存: 32.00 GB (32768 MB)
目标分配: 8.00 GB (25.0%)

正在分配 8.00 GB 显存...
✅ 显存分配成功!
   分配块数: 8
   总分配大小: 8.00 GB
   内存指针: ['0x...', '0x...', '0x...']...

============================================================
测试2: AI Core 资源限制 API
============================================================
设备 ID: 0
目标限制: Cube Core = 2, Vector Core = 4

正在设置 Cube Core 限制: 2...
✅ Cube Core 限制设置成功: 2

正在设置 Vector Core 限制: 4...
✅ Vector Core 限制设置成功: 4

============================================================
测试3: 组合使用显存管理和 AI Core 限制
============================================================
...
✅ 组合测试成功!

============================================================
✅ 所有测试通过!
============================================================
```

## 注意事项

1. **多进程环境**: AI Core 资源限制在 worker 子进程中设置，主进程可能无法直接查询到限制值，这是正常现象。

2. **显存分配**: 
   - 显存分配是进程级别的，不同进程之间相互隔离
   - 释放显存后，其他进程可以继续使用

3. **资源限制**:
   - 资源限制在进程退出时会自动重置
   - 建议在 worker 进程初始化时设置资源限制

4. **权限要求**: 
   - 需要 CANN 环境正确安装
   - 需要 NPU 设备可用
   - 需要 `npu-smi` 命令可用

## 故障排查

### 问题1：无法导入模块

```
ERROR: Failed to import required modules
```

**解决方案**:
- 确保 CANN 已正确安装
- 确保 vllm-ascend 已安装：`pip install -e . --no-build-isolation`
- 确保 `torch_npu` 可用

### 问题2：无法获取显存大小

```
WARNING: Failed to get total memory
```

**解决方案**:
- 检查 `npu-smi info` 命令是否可用
- 检查 NPU 设备是否正常
- 检查设备 ID 是否正确

### 问题3：显存分配失败

```
❌ 显存分配失败
```

**解决方案**:
- 检查显存是否足够（减少 `--memory-fraction`）
- 检查是否有其他进程占用显存
- 检查 CANN 版本是否支持 `acl.rt.malloc`

### 问题4：AI Core 限制设置失败

```
❌ Cube Core 限制设置失败
```

**解决方案**:
- 检查 Cube Core 数量是否在有效范围内（1-20）
- 检查 Vector Core 数量是否在有效范围内（1-40）
- 检查设备 ID 是否正确
- 确保在设置设备后调用（`torch_npu.npu.set_device(device_id)`）

## 相关文档

- [显存管理功能说明](MEMORY_MANAGEMENT.md)
- [设备资源限制使用指南](../vllm-ascend/docs/device_res_limit_usage.md)
- [多模型共卡实验指南](README_CO_CARD.md)

## 下一步

完成 API 测试后，可以：

1. **集成到 vLLM**: 在 vLLM 的 worker 初始化流程中集成这两个 API
2. **多模型部署**: 使用这些 API 实现单卡多模型部署
3. **性能测试**: 测试不同资源分配下的模型性能

