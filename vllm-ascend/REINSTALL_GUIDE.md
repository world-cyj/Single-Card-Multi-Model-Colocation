# vllm-ascend 重新安装指南

## 当前状态

✅ **好消息**：当前安装是 **editable mode** (`pip install -e .`)，这意味着：
- Python 代码修改会**自动生效**，无需重新安装
- 新模块 `vllm_ascend.utils.device_res_limit` 已经可以正常导入

## 是否需要重新安装？

### 不需要重新安装的情况

如果以下条件都满足，**不需要**重新安装：

1. ✅ 当前是 editable install（已确认）
2. ✅ 新模块可以正常导入（已确认）
3. ✅ 只修改了 Python 代码，没有修改 C++ 代码
4. ✅ 没有修改 `setup.py` 的包配置

### 建议重新安装的情况

虽然当前可以工作，但**建议重新安装一次**，原因：

1. **新增了包结构**：`vllm_ascend/utils/` 是新目录
2. **修改了包初始化**：`vllm_ascend/__init__.py` 和 `vllm_ascend/utils/__init__.py`
3. **确保元数据同步**：让 Python 包系统完全识别新的包结构

## 重新安装步骤

### 方法 1：标准重新安装（推荐）

```bash
cd /vllm-workspace/vllm-ascend
pip install -e .
```

**优点**：
- 标准方式，最安全
- 会自动处理依赖和元数据
- 如果之前安装有问题，会重新解决

### 方法 2：强制重新安装

如果方法 1 遇到问题，可以强制重新安装：

```bash
cd /vllm-workspace/vllm-ascend
pip uninstall vllm-ascend -y
pip install -e .
```

### 方法 3：使用 --no-build-isolation（如果之前安装时用了）

如果之前安装时使用了 `--no-build-isolation`，现在也可以继续使用：

```bash
cd /vllm-workspace/vllm-ascend
pip install -e . --no-build-isolation
```

**注意**：`--no-build-isolation` 通常只在以下情况需要：
- 构建系统有特殊依赖要求
- 之前安装时遇到了隔离环境问题
- 需要访问系统级别的构建工具

## 验证安装

重新安装后，验证新功能：

```bash
# 1. 验证模块导入
python3 -c "
from vllm_ascend.utils.device_res_limit import set_device_res_limit, get_device_res_limit
print('✅ 模块导入成功')
"

# 2. 验证配置类
python3 -c "
from vllm_ascend.ascend_config import AscendConfig
config = AscendConfig()
print(f'✅ device_res_limit_enabled: {config.device_res_limit_enabled}')
"

# 3. 运行测试脚本
cd /vllm-workspace/test
python3 test_device_res_limit.py
```

## 常见问题

### Q: 为什么 editable install 还需要重新安装？

A: Editable install 会链接到源码，但：
- 新增的包目录需要被 `setup.py` 识别
- 包元数据（如 `__init__.py` 的修改）可能需要刷新
- 确保所有依赖关系正确建立

### Q: 重新安装会丢失数据吗？

A: 不会。`pip install -e .` 只是：
- 重新扫描包结构
- 更新 Python 的包元数据
- 不会删除或修改你的代码

### Q: 需要重新编译 C++ 代码吗？

A: 不需要。我们只修改了：
- Python 代码（`.py` 文件）
- `CMakeLists.txt`（只是版本检查，不涉及编译）

如果修改了 C++ 代码（`.cpp`, `.cu` 等），才需要重新编译。

## 总结

**推荐操作**：
```bash
cd /vllm-workspace/vllm-ascend
pip install -e .
```

这是最安全、最标准的方式，确保所有修改都被正确识别。

