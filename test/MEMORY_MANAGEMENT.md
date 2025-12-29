# 显存管理功能说明

## 概述

本功能使用华为 CANN ACL Runtime API 的 `acl.rt.malloc` 和 `acl.rt.free` 接口来控制显存容量，实现显存资源的精确分配和管理。

参考文档：[acl.rt.malloc 官方文档](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1/API/appdevgapi/aclpythondevg_01_0110.html)

## 核心模块

### `memory_manager.py`

位于 `test/exp1_single_model/scripts/memory_manager.py`，提供显存管理功能：

- **MemoryManager 类**：显存管理器，支持申请和释放显存
- **allocate_memory_for_experiment()**：便捷函数，为实验分配指定大小的显存

#### 主要功能

1. **显存申请**：`allocate(size_bytes, policy)`
   - 使用 `acl.rt.malloc(size, policy)` 申请显存
   - 支持大页内存优先、仅大页、仅普通页等策略
   - 自动记录分配的内存指针

2. **显存释放**：`free(dev_ptr)` / `free_all()`
   - 使用 `acl.rt.free(dev_ptr)` 释放显存
   - 支持单个释放或批量释放所有已分配内存

3. **统计信息**：`get_stats()`
   - 返回已分配内存块数量、总大小等信息

## 使用方法

### 实验1：单模型实验

```bash
python3 scripts/run_single_model.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --cube-core-limit 10 \
  --vector-core-limit 20 \
  --reserve-memory-gb 2.0 \
  --memory-chunk-size-gb 1.0 \
  --repeat 10
```

**参数说明**：
- `--reserve-memory-gb`：预分配显存大小（GB），默认 0.0（不分配）
- `--memory-chunk-size-gb`：显存分配块大小（GB），默认 1.0

### 实验2：双模型并行实验

```bash
python3 scripts/controller_dual.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --cube-core-limit-1 10 \
  --cube-core-limit-2 10 \
  --gpu-memory-utilization-1 0.25 \
  --gpu-memory-utilization-2 0.25 \
  --reserve-memory-gb-1 1.0 \
  --reserve-memory-gb-2 1.0 \
  --memory-chunk-size-gb 1.0 \
  --repeat 10
```

**参数说明**：
- `--reserve-memory-gb-1`：模型1预分配显存大小（GB）
- `--reserve-memory-gb-2`：模型2预分配显存大小（GB）
- `--memory-chunk-size-gb`：显存分配块大小（GB）

## 工作原理

### 显存隔离

每个进程通过 `acl.rt.malloc` 申请的内存是**相互隔离**的：
- 不同进程申请的内存互不干扰
- 每个进程只能访问自己申请的内存
- 进程退出后，其申请的内存会自动释放（但建议显式释放）

### 内存对齐规则

根据官方文档，`acl.rt.malloc` 分配的内存遵循以下规则：

1. **内存首地址**：64字节对齐
2. **实际分配大小**：
   - 普通页：`ALIGN_UP(size, 32) + 32` 字节
   - 大页（≥2MB）：`ALIGN_UP(size, 32)` 字节（不再额外加32字节）

其中 `ALIGN_UP[len, k] = ((len - 1) / k + 1) * k`

### 内存分配策略

- `ACL_MEM_MALLOC_HUGE_FIRST` (0)：优先使用大页内存
- `ACL_MEM_MALLOC_HUGE_ONLY` (1)：仅使用大页内存
- `ACL_MEM_MALLOC_NORMAL_ONLY` (2)：仅使用普通页内存

## 代码示例

### 基本使用

```python
from memory_manager import MemoryManager, allocate_memory_for_experiment

# 方法1：使用 MemoryManager 类
manager = MemoryManager(device_id=0)
ptr1 = manager.allocate(1024 * 1024)  # 分配 1MB
ptr2 = manager.allocate(2 * 1024 * 1024)  # 分配 2MB

# 使用内存...

manager.free(ptr1)
manager.free(ptr2)
# 或
manager.free_all()

# 方法2：使用便捷函数
manager = allocate_memory_for_experiment(2.0, device_id=0)  # 分配 2GB
# ... 运行实验 ...
manager.free_all()

# 方法3：使用上下文管理器（自动释放）
with MemoryManager() as manager:
    manager.allocate(512 * 1024)  # 512KB
    # ... 使用内存 ...
# 自动释放
```

### 在实验脚本中集成

```python
from memory_manager import allocate_memory_for_experiment

# 预分配显存
memory_manager = None
if args.reserve_memory_gb > 0:
    memory_manager = allocate_memory_for_experiment(
        args.reserve_memory_gb,
        device_id=0,
        chunk_size_gb=args.memory_chunk_size_gb
    )

# ... 运行实验 ...

# 释放显存
if memory_manager:
    memory_manager.free_all()
```

## 注意事项

1. **CANN 环境**：需要正确安装和配置 CANN，确保 `acl.rt` 模块可用
2. **设备初始化**：确保在调用 `acl.rt.malloc` 之前已调用 `aclrtSetDevice`
3. **内存释放**：建议显式释放内存，避免内存泄漏
4. **错误处理**：分配失败时返回 `None`，需要检查返回值
5. **性能影响**：频繁申请/释放内存会影响性能，建议预先分配

## 故障排查

### 问题1：`acl.rt` 模块不可用

**症状**：`ImportError: cannot import name 'acl' from 'acl.rt'`

**解决方案**：
- 检查 CANN 是否正确安装
- 确认环境变量已正确设置（`LD_LIBRARY_PATH` 等）
- 检查 Python 环境是否包含 CANN 的 Python 绑定

### 问题2：内存分配失败

**症状**：`acl.rt.malloc` 返回非零错误码

**可能原因**：
- 显存不足
- 设备未正确初始化
- 内存大小参数无效（≤0）

**解决方案**：
- 检查可用显存：`npu-smi info`
- 确认设备已初始化
- 验证内存大小参数

### 问题3：内存泄漏

**症状**：长时间运行后显存占用持续增长

**解决方案**：
- 确保调用 `free()` 或 `free_all()` 释放内存
- 使用上下文管理器自动释放
- 检查异常处理路径是否释放内存

## 相关文件

- `test/exp1_single_model/scripts/memory_manager.py` - 显存管理模块
- `test/exp1_single_model/scripts/run_single_model.py` - 单模型实验脚本（已集成）
- `test/exp2_dual_model/scripts/controller_dual.py` - 双模型控制器（已集成）

## 参考文档

- [acl.rt.malloc 官方文档](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1/API/appdevgapi/aclpythondevg_01_0110.html)
- [CANN 开发指南](https://www.hiascend.com/document/)

