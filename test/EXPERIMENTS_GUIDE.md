# AI Core 数量和显存带宽对算子性能影响实验指南

本文档说明如何运行两个实验，分析 AI Core 数量限制和显存带宽竞争对算子性能的影响。

## 实验概述

### 实验一：单模型 AI Core 数量对算子性能的影响
- **目标**：分析不同 AI Core 数量限制对单个模型性能的影响
- **变量**：Cube Core (1-20), Vector Core (1-40)
- **目录**：`exp1_single_model/`

### 实验二：双模型 AI Core 数量和显存带宽对算子性能的影响
- **目标**：分析 AI Core 数量限制和显存带宽竞争对双模型性能的影响
- **变量**：Cube Core, Vector Core, 显存使用率（带宽竞争）
- **目录**：`exp2_dual_model/`

## 快速开始

### 实验一：单模型测试

```bash
cd /vllm-workspace/test/exp1_single_model

# 方式1: 使用测试脚本（快速验证）
bash test.sh

# 方式2: 手动运行
# 单次实验
python3 scripts/run_single_model.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --cube-core-limit 10 \
  --vector-core-limit 20 \
  --repeat 10

# 批量扫描 Cube Core
python3 scripts/run_sweep.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --sweep-type cube \
  --cube-cores 1,2,4,6,8,10,12,15,18,20 \
  --vector-core-limit 20

# 分析结果
python3 analyze.py --input-dir results/raw_data --output-dir results/plots
```

### 实验二：双模型测试

```bash
cd /vllm-workspace/test/exp2_dual_model

# 方式1: 使用测试脚本（快速验证）
bash test.sh

# 方式2: 手动运行
# 单次双模型实验
python3 scripts/controller_dual.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --cube-core-limit-1 10 \
  --vector-core-limit-1 20 \
  --gpu-memory-utilization-1 0.25 \
  --cube-core-limit-2 10 \
  --vector-core-limit-2 20 \
  --gpu-memory-utilization-2 0.25 \
  --repeat 10

# 批量扫描 Cube Core
python3 scripts/run_sweep.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --sweep-type cube \
  --cube-cores 1,2,4,6,8,10,12,15,18,20 \
  --vector-core-limit 20 \
  --gpu-memory-utilization-1 0.25 \
  --gpu-memory-utilization-2 0.25

# 批量扫描显存带宽竞争
python3 scripts/run_sweep.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --sweep-type memory \
  --cube-core-limit 10 \
  --vector-core-limit 20 \
  --memory-utilizations 0.15,0.20,0.25,0.30

# 分析结果
python3 analyze.py --input-dir results/raw_data --output-dir results/plots
```

## 详细实验配置

### 实验一配置参数

#### run_single_model.py
- `--cube-core-limit`: Cube Core 数量限制 (1-20)
- `--vector-core-limit`: Vector Core 数量限制 (1-40)
- `--max-model-len`: 最大序列长度 (默认 512)
- `--gpu-memory-utilization`: GPU 内存使用率 (默认 0.3)
- `--repeat`: 重复次数 (默认 10)
- `--warmup`: 预热次数 (默认 2)
- `--enable-profiling`: 启用 profiling（可选）

#### run_sweep.py
- `--sweep-type`: 扫描类型 (`cube`, `vector`, `both`)
- `--cube-cores`: Cube Core 值列表（逗号分隔）
- `--vector-cores`: Vector Core 值列表（逗号分隔）
- `--delay-between-runs`: 每次运行之间的延迟（秒）

### 实验二配置参数

#### controller_dual.py
- `--cube-core-limit-1/2`: 模型1/2的 Cube Core 限制
- `--vector-core-limit-1/2`: 模型1/2的 Vector Core 限制
- `--gpu-memory-utilization-1/2`: 模型1/2的显存使用率
- `--duration`: 运行时长（秒），None 表示运行到完成

#### run_sweep.py
- `--sweep-type`: 扫描类型 (`cube`, `vector`, `memory`, `both`)
- `--memory-utilizations`: 显存使用率列表（用于 memory 扫描）

## 输出结果

### 数据文件
- **JSON 格式**：每个实验的详细性能数据
  - 位置：`results/raw_data/*.json`
  - 包含：延迟、吞吐量、P50/P95/P99 分位数等
- **CSV 格式**：汇总数据
  - 位置：`results/plots/summary.csv`
  - 便于 Excel 或其他工具分析

### 曲线图
- **实验一**：
  - `cube_core_performance.png`: Cube Core 数量 vs 性能
  - `vector_core_performance.png`: Vector Core 数量 vs 性能
- **实验二**：
  - `dual_model_cube_core_performance.png`: 双模型 Cube Core 性能对比
  - `memory_bandwidth_performance.png`: 显存带宽竞争影响

## 性能指标说明

### 延迟指标
- `avg_latency_s`: 平均延迟（秒）
- `p50_latency_s`: P50 延迟（中位数）
- `p95_latency_s`: P95 延迟（95% 分位数）
- `p99_latency_s`: P99 延迟（99% 分位数）
- `min_latency_s` / `max_latency_s`: 最小/最大延迟

### 吞吐量指标
- `avg_throughput_req_per_sec`: 平均吞吐量（请求/秒）

## 注意事项

### 1. 资源限制范围
- **Cube Core**: 1-20（硬件限制）
- **Vector Core**: 1-40（硬件限制）
- **显存使用率**: 建议总和 < 0.8（避免 OOM）

### 2. 实验时间
- 单次实验：约 1-3 分钟（取决于 repeat 次数）
- 完整扫描：Cube Core (10个值) × 约2分钟 = 约20分钟
- 建议在非高峰期运行完整扫描

### 3. 显存管理
- 每个模型独立设置 `gpu_memory_utilization`
- 显存是隔离的（通过 malloc 控制）
- 但显存带宽是共享的，会产生竞争

### 4. AI Core 限制
- 当前实现只支持设置一种资源类型（Cube 或 Vector）
- 如需同时限制两种，需要修改实现或使用其他方式

## 故障排查

### 问题1: 内存不足
```
ValueError: No available memory for the cache blocks
```
**解决方案**：
- 减小 `max_model_len`（如改为 256）
- 减小 `gpu_memory_utilization`（如改为 0.2）
- 减少并发任务数量

### 问题2: 资源限制设置失败
**解决方案**：
- 检查资源限制值是否在有效范围内
- 查看 worker 进程日志确认是否成功设置
- 确保在 `set_device` 之后调用 `set_device_res_limit`

### 问题3: 双模型无法并行
**解决方案**：
- 使用 `controller_dual.py` 而不是 `run_dual_model.py`
- `controller_dual.py` 使用 `subprocess.Popen` 实现真正的并行
- `run_dual_model.py` 是顺序执行，仅用于单次测试

## 下一步分析

1. **性能曲线分析**：
   - 识别性能拐点（AI Core 数量 vs 性能的饱和点）
   - 分析显存带宽竞争的影响程度

2. **算子级别分析**：
   - 如果启用了 profiling，可以分析具体算子的性能变化
   - 识别瓶颈算子

3. **资源利用率分析**：
   - 结合 `npu-smi` 等工具监控实际资源使用情况
   - 验证资源限制是否生效

4. **对比分析**：
   - 对比单模型 vs 双模型的性能差异
   - 分析资源竞争带来的性能劣化程度

## 参考资料

- 实验一详细说明：`exp1_single_model/README.md`
- 实验二详细说明：`exp2_dual_model/README.md`
- 资源限制实现：`/vllm-workspace/vllm-ascend/vllm_ascend/utils/device_res_limit.py`

