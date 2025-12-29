# 实验二：双模型 AI Core 数量和显存带宽对算子性能的影响

## 实验目标

通过限制不同的 AI Core 数量（Cube Core 和 Vector Core），同时运行两个模型，分析 AI Core 数量和显存带宽竞争对关键算子性能的影响。

## 实验设计

### 变量控制
- **自变量1**：AI Core 数量限制
  - Cube Core: 1, 2, 4, 6, 8, 10, 12, 15, 18, 20
  - Vector Core: 1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40
- **自变量2**：显存使用率（控制显存带宽竞争）
  - 模型1: 0.15, 0.20, 0.25, 0.30
  - 模型2: 0.15, 0.20, 0.25, 0.30
  - 总和: 0.30, 0.40, 0.50, 0.60（模拟不同带宽竞争强度）
- **因变量**：关键算子性能指标
  - 算子执行时间（latency）
  - 吞吐量（throughput）
  - AI Core 利用率
  - 显存带宽利用率
- **控制变量**：
  - 模型：Qwen3-0.6B（两个相同模型）
  - 输入序列长度：固定
  - 批处理大小：固定

## 目录结构

```
exp2_dual_model/
├── README.md                    # 本文件
├── scripts/
│   ├── run_dual_model.py        # 双模型运行脚本（支持 AI Core 限制和显存控制）
│   ├── controller_dual.py       # 双模型控制器（并行启动两个模型）
│   └── run_sweep.py             # 批量实验脚本
├── profiling/                   # Profiling 数据存储目录
├── results/                     # 结果数据存储目录
│   ├── raw_data/                # 原始性能数据
│   └── plots/                   # 生成的曲线图
└── analyze.py                   # 性能分析和曲线绘制脚本
```

## 使用方法

### 1. 单次实验

```bash
cd /vllm-workspace/test/exp2_dual_model
python3 scripts/run_dual_model.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --cube-core-limit-1 10 \
  --vector-core-limit-1 20 \
  --cube-core-limit-2 10 \
  --vector-core-limit-2 20 \
  --gpu-memory-utilization-1 0.25 \
  --gpu-memory-utilization-2 0.25 \
  --enable-profiling \
  --output-dir results/raw_data
```

### 2. 批量实验（AI Core 扫描）

```bash
python3 scripts/run_sweep.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --sweep-type cube \
  --cube-cores 1,2,4,6,8,10,12,15,18,20 \
  --vector-core-limit 20 \
  --gpu-memory-utilization-1 0.25 \
  --gpu-memory-utilization-2 0.25 \
  --enable-profiling
```

### 3. 批量实验（显存带宽竞争扫描）

```bash
python3 scripts/run_sweep.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --sweep-type memory \
  --cube-core-limit 10 \
  --vector-core-limit 20 \
  --memory-utilizations 0.15,0.20,0.25,0.30 \
  --enable-profiling
```

### 4. 分析结果并绘制曲线

```bash
python3 analyze.py \
  --input-dir results/raw_data \
  --output-dir results/plots
```

## 输出结果

- **性能数据**：CSV 格式，包含不同 AI Core 限制和显存配置下的性能指标
- **曲线图**：
  - AI Core 数量 vs 性能曲线（单模型 vs 双模型对比）
  - 显存使用率 vs 性能曲线（带宽竞争影响）
- **Profiling 数据**：详细的算子执行时间数据

