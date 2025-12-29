# Device Resource Limit 使用指南

## 功能说明

Device Resource Limit 功能允许在 vllm-ascend 中设置 NPU 设备的资源限制。该功能基于华为 ACL Runtime API 的 `aclrtSetDeviceResLimit` 接口实现。

## 配置方式

### 1. 通过 additional_config 配置

在创建 LLM 实例时，通过 `additional_config` 参数配置设备资源限制：

```python
from vllm import LLM

llm = LLM(
    model="your-model",
    additional_config={
        "device_res_limit_config": {
            "enabled": True,      # 是否启用资源限制
            "type": 0,            # 资源限制类型（aclrtDevResLimitType 枚举值）
            "value": 100          # 资源限制值
        }
    }
)
```

### 2. 配置参数说明

- `enabled` (bool): 是否启用设备资源限制，默认为 `False`
- `type` (int): 资源限制类型，对应 `aclrtDevResLimitType` 枚举值
  - 需要根据实际的 ACL 文档确定具体的枚举值
  - 常见类型可能包括：Stream 数量限制、内存限制等
- `value` (int): 资源限制的大小

### 3. 调用时机

根据 ACL 文档要求：
- **必须在** `aclrtSetDevice` 之后调用
- **必须在** 执行算子之前调用
- 如果对同一设备多次设置，将以最后一次设置为准

在 vllm-ascend 中，资源限制设置在 `NPUWorker._init_device()` 方法中自动完成，确保在正确的时机调用。

## 实现细节

### 代码位置

1. **工具函数**: `vllm_ascend/utils/device_res_limit.py`
   - `set_device_res_limit()`: 设置设备资源限制
   - `get_device_res_limit()`: 获取设备资源限制
   - `ACLRTDevResLimitType`: 资源限制类型枚举（需要根据实际 ACL 文档补充）

2. **配置类**: `vllm_ascend/ascend_config.py`
   - `AscendConfig.device_res_limit_enabled`
   - `AscendConfig.device_res_limit_type`
   - `AscendConfig.device_res_limit_value`

3. **Worker 实现**: `vllm_ascend/worker/worker_v1.py`
   - 在 `_init_device()` 方法中调用资源限制设置

### 调用流程

```
NPUWorker.__init__()
  └─> init_device()
      └─> _init_device()
          ├─> NPUPlatform.set_device(device)  # 设置设备
          ├─> set_device_res_limit(...)        # 设置资源限制（如果启用）
          ├─> NPUPlatform.empty_cache()
          └─> ... 其他初始化
```

## 使用示例

### 示例 1: 基本使用

```python
import os
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

from vllm import LLM, SamplingParams

# 配置设备资源限制
llm = LLM(
    model="/path/to/model",
    additional_config={
        "device_res_limit_config": {
            "enabled": True,
            "type": 0,    # 根据实际需求设置
            "value": 100  # 根据实际需求设置
        }
    }
)

prompts = ["Hello, how are you?"]
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)
outputs = llm.generate(prompts, sampling_params)
```

### 示例 2: 通过环境变量配置（如果支持）

如果需要在运行时动态配置，可以通过修改 `additional_config` 或扩展配置系统来实现。

## 注意事项

1. **资源限制类型枚举值**: 
   - 当前实现中的 `ACLRTDevResLimitType` 枚举值需要根据实际的 ACL 头文件定义来补充
   - 建议查阅华为 CANN 文档获取准确的枚举值

2. **错误处理**:
   - 如果 `acl.rt` 模块不可用，会记录警告但不会中断程序执行
   - 如果设置失败，会记录错误日志但不会抛出异常（可根据需求修改）

3. **多设备场景**:
   - 每个 worker 会根据自己的 `local_rank` 设置对应设备的资源限制
   - 确保 `device_id` 与 `local_rank` 一致

4. **优先级**:
   - 根据 ACL 文档，资源限制的优先级为：
     Stream 级别 > 进程级别 > 硬件限制
   - 当前实现的是进程级别的资源限制

## 调试和验证

### 检查资源限制是否生效

可以通过日志查看资源限制设置是否成功：

```
INFO ... Successfully set device resource limit: device_id=0, type=0, value=100
```

如果设置失败，会看到错误日志：

```
ERROR ... Failed to set device resource limit: device_id=0, type=0, value=100, error_code=xxx
```

### 获取当前资源限制

可以使用 `get_device_res_limit()` 函数获取当前的资源限制值：

```python
from vllm_ascend.utils.device_res_limit import get_device_res_limit

value = get_device_res_limit(device_id=0, res_limit_type=0)
print(f"Current resource limit: {value}")
```

## 扩展开发

如果需要添加新的资源限制类型或功能：

1. 在 `device_res_limit.py` 中补充 `ACLRTDevResLimitType` 枚举值
2. 在 `AscendConfig` 中添加新的配置项
3. 在 `_init_device()` 中添加相应的调用逻辑

## 参考文档

- 华为 CANN 开发文档：Device Resource Limit API
- ACL Runtime API 文档：`aclrtSetDeviceResLimit` 函数说明

