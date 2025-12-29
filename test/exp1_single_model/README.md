# 实验一：单模型 AI Core 数量对算子性能的影响

## 实验目标

通过限制不同的 AI Core 数量（Cube Core 和 Vector Core），运行单个模型，采集 profiling 数据，分析 AI Core 数量对关键算子性能的影响。

## 实验设计

### 变量控制
- **自变量**：AI Core 数量限制
  - Cube Core: 1, 2, 4, 6, 8, 10, 12, 15, 18, 20
  - Vector Core: 1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40
- **因变量**：关键算子性能指标
  - 算子执行时间（latency）
  - 吞吐量（throughput）
  - AI Core 利用率
- **控制变量**：
  - 模型：Qwen3-0.6B
  - 输入序列长度：固定
  - 显存使用：固定（gpu_memory_utilization=0.3）
  - 批处理大小：固定

## 目录结构

```
exp1_single_model/
├── README.md                    # 本文件
├── scripts/
│   ├── run_single_model.py      # 单模型运行脚本（支持 AI Core 限制）
│   ├── profile_collector.py     # Profiling 数据采集脚本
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
cd /vllm-workspace/test/exp1_single_model
python3 scripts/run_single_model.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --cube-core-limit 10 \
  --vector-core-limit 20 \
  --enable-profiling \
  --output-dir results/raw_data
```

### 2. 批量实验（Cube Core 扫描）

```bash
python3 scripts/run_sweep.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --sweep-type cube \
  --cube-cores 1,2,4,6,8,10,12,15,18,20 \
  --vector-core-limit 20 \
  --enable-profiling
```

### 3. 批量实验（Vector Core 扫描）

```bash
python3 scripts/run_sweep.py \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --sweep-type vector \
  --cube-core-limit 10 \
  --vector-cores 1,2,4,8,12,16,20,24,28,32,36,40 \
  --enable-profiling
```

### 4. 分析结果并绘制曲线

```bash
python3 analyze.py \
  --input-dir results/raw_data \
  --output-dir results/plots
```

## 输出结果

- **性能数据**：CSV 格式，包含不同 AI Core 限制下的性能指标
- **曲线图**：AI Core 数量 vs 性能的曲线图
- **Profiling 数据**：详细的算子执行时间数据

