# msprof Profiling 数据采集指南

本文档说明如何使用 msprof 工具采集 device_res_limit API 和相关关键算子的性能数据。

## msprof 工具说明

msprof 是 CANN 工具包提供的 Profiling 数据采集工具，可以采集：
- AI Core 算子执行时间
- 内存访问模式
- 数据传输时间
- 设备资源使用情况

## 前提条件

1. **安装 CANN 工具包**
   - msprof 通常位于: `/usr/local/Ascend/ascend-toolkit/latest/tools/profiler/bin/msprof`
   - 或: `/home/HwHiAiUser/Ascend/ascend-toolkit/latest/tools/profiler/bin/msprof`

2. **确认 msprof 可执行**
   ```bash
   which msprof
   # 或
   /usr/local/Ascend/ascend-toolkit/latest/tools/profiler/bin/msprof --help
   ```

3. **确保实验脚本可正常运行**
   - 先不使用 profiling 运行一次，确认脚本正常

## 使用方法

### 方法 1: 使用集成脚本（推荐）

```bash
cd /vllm-workspace/test/exp1_single_model

# 带 profiling 运行实验
python3 scripts/run_with_profiling.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --cube-core-limit 10 \
  --repeat 10 \
  --output-dir results/raw_data \
  --profiling-dir profiling/cube10
```

**优点**：
- 自动查找 msprof 路径
- 自动构建命令
- 集成到实验流程中

### 方法 2: 使用 profile_collector.py

```bash
cd /vllm-workspace/test/exp1_single_model

# 构建完整的 application 命令
APP_CMD='python3 scripts/run_single_model.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --cube-core-limit 10 \
  --repeat 10'

# 使用 profile_collector 采集
python3 scripts/profile_collector.py \
  --application "$APP_CMD" \
  --output profiling/cube10 \
  --storage-limit 1000MB
```

### 方法 3: 直接使用 msprof 命令

```bash
# 找到 msprof 路径
MSPROF_PATH="/usr/local/Ascend/ascend-toolkit/latest/tools/profiler/bin/msprof"

# 构建 application 命令（需要加引号）
APP_CMD='python3 /vllm-workspace/test/exp1_single_model/scripts/run_single_model.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --cube-core-limit 10 \
  --repeat 10'

# 执行 msprof
$MSPROF_PATH \
  --application "$APP_CMD" \
  --output /vllm-workspace/test/exp1_single_model/profiling/cube10 \
  --python-path $(which python3) \
  --storage-limit 1000MB \
  --environment "VLLM_WORKER_MULTIPROC_METHOD=spawn;VLLM_USE_MODELSCOPE=True"
```

## 批量采集

### 扫描不同 Cube Core 限制

```bash
cd /vllm-workspace/test/exp1_single_model

for cube_limit in 5 10 15 20; do
  echo "采集 Cube Core = $cube_limit 的 profiling 数据..."
  
  python3 scripts/run_with_profiling.py \
    --model /vllm-workspace/models/Qwen3-0.6B \
    --cube-core-limit $cube_limit \
    --repeat 10 \
    --output-dir results/raw_data \
    --profiling-dir profiling/cube${cube_limit}
  
  echo "完成 Cube Core = $cube_limit"
  echo ""
done
```

### 集成到 run_sweep.py

修改 `run_sweep.py`，添加 profiling 支持：

```python
# 在 run_single_experiment 函数中
if args.enable_profiling:
    cmd.extend(["--enable-profiling"])
    profiling_dir = f"profiling/{exp_id}"
    cmd.extend(["--profiling-dir", profiling_dir])
```

## 参数说明

### profile_collector.py 参数

- `--application`: AI 任务命令（必须加引号）
- `--output`: Profiling 数据输出目录
- `--python-path`: Python 解释器路径（默认自动检测）
- `--environment`: 自定义环境变量，格式: `KEY1=VALUE1;KEY2=VALUE2`
- `--storage-limit`: 存储空间上限（默认 1000MB）
- `--msprof-path`: 手动指定 msprof 路径（如果自动查找失败）

### run_with_profiling.py 参数

继承 `run_single_model.py` 的所有参数，额外添加：

- `--enable-profiling`: 启用 profiling（默认启用）
- `--profiling-dir`: Profiling 数据输出目录
- `--skip-profiling`: 跳过 profiling，只运行实验
- `--msprof-path`: 手动指定 msprof 路径
- `--storage-limit`: Profiling 存储空间上限

## 输出结果

### Profiling 数据目录结构

```
profiling/
└── cube10/
    ├── PROF_*_*_*/           # Profiling 数据目录
    │   ├── timeline/          # 时间线数据
    │   ├── summary/           # 汇总数据
    │   ├── operator/          # 算子性能数据
    │   └── ...
    └── ...
```

### 关键文件

1. **算子性能数据**: `PROF_*/operator/*.csv`
   - 包含每个算子的执行时间
   - 可以找到 device_res_limit 相关算子的性能

2. **时间线数据**: `PROF_*/timeline/*.json`
   - 包含完整的执行时间线
   - 可以分析资源限制对性能的影响

3. **汇总报告**: `PROF_*/summary/*.json`
   - 包含性能统计汇总

## 分析 Profiling 数据

### 方法 1: 使用 CANN Profiler 工具（GUI）

```bash
# 启动 Profiler 工具
/usr/local/Ascend/ascend-toolkit/latest/tools/profiler/bin/msprof --import=/path/to/profiling/data
```

### 方法 2: 使用命令行工具分析

```bash
# 查看算子性能统计
find profiling/ -name "*.csv" -path "*/operator/*" | head -1 | xargs cat

# 查找关键算子
grep -r "device_res_limit\|aclrt" profiling/ --include="*.csv" --include="*.json"
```

### 方法 3: 使用 Python 脚本分析

```python
import json
import pandas as pd
from pathlib import Path

# 读取算子性能数据
prof_dir = Path("profiling/cube10")
operator_files = list(prof_dir.glob("**/operator/*.csv"))

if operator_files:
    df = pd.read_csv(operator_files[0])
    print(df.head())
    
    # 查找执行时间最长的算子
    print("\n执行时间最长的算子:")
    print(df.nlargest(10, 'Duration(us)'))
```

## 故障排查

### 问题 1: 找不到 msprof

```
FileNotFoundError: 无法找到 msprof 可执行文件
```

**解决方案**：
```bash
# 1. 检查 CANN 是否安装
ls /usr/local/Ascend/ascend-toolkit/latest/tools/profiler/bin/

# 2. 使用 --msprof-path 手动指定
python3 scripts/profile_collector.py \
  --msprof-path /usr/local/Ascend/ascend-toolkit/latest/tools/profiler/bin/msprof \
  ...

# 3. 添加到 PATH
export PATH=/usr/local/Ascend/ascend-toolkit/latest/tools/profiler/bin:$PATH
```

### 问题 2: 权限不足

```
Permission denied
```

**解决方案**：
```bash
# 确保有执行权限
chmod +x /usr/local/Ascend/ascend-toolkit/latest/tools/profiler/bin/msprof

# 或使用 sudo（如果需要）
sudo /usr/local/Ascend/ascend-toolkit/latest/tools/profiler/bin/msprof ...
```

### 问题 3: 存储空间不足

```
Storage limit reached
```

**解决方案**：
- 增加 `--storage-limit` 参数值
- 清理旧的 profiling 数据
- 检查磁盘空间: `df -h`

### 问题 4: Application 命令执行失败

**解决方案**：
1. 先不使用 profiling 运行，确认命令正确
2. 检查 application 命令中的路径是否使用绝对路径
3. 确保所有环境变量已正确设置

## 最佳实践

1. **先验证命令可执行**
   ```bash
   # 不使用 profiling 先运行一次
   python3 scripts/run_single_model.py --model ... --cube-core-limit 10
   ```

2. **使用较小的 repeat 值进行测试**
   ```bash
   # Profiling 会显著增加运行时间，先用小值测试
   --repeat 5  # 而不是 --repeat 100
   ```

3. **分别采集不同配置的数据**
   ```bash
   # 为每个配置创建独立的 profiling 目录
   --profiling-dir profiling/cube5
   --profiling-dir profiling/cube10
   --profiling-dir profiling/cube20
   ```

4. **定期清理旧数据**
   ```bash
   # Profiling 数据可能很大，定期清理
   find profiling/ -type d -name "PROF_*" -mtime +7 -exec rm -rf {} +
   ```

5. **分析关键算子**
   - 关注执行时间最长的算子
   - 对比不同资源限制下的算子性能
   - 查找 device_res_limit 相关的影响

## 示例：完整的 Profiling 实验流程

```bash
cd /vllm-workspace/test/exp1_single_model

# 1. 扫描不同 Cube Core 限制并采集 profiling
for cube_limit in 5 10 15 20; do
  python3 scripts/run_with_profiling.py \
    --model /vllm-workspace/models/Qwen3-0.6B \
    --cube-core-limit $cube_limit \
    --repeat 10 \
    --output-dir results/raw_data \
    --profiling-dir profiling/cube${cube_limit}
done

# 2. 分析性能数据
python3 analyze.py --input-dir results/raw_data --output-dir results/plots

# 3. 分析 profiling 数据（查找关键算子）
find profiling/ -name "*.csv" -path "*/operator/*" | \
  xargs -I {} sh -c 'echo "=== {} ===" && head -20 {}'
```

## 参考文档

- CANN Profiler 工具使用指南
- msprof 命令行参数说明
- vLLM-Ascend 性能优化指南

