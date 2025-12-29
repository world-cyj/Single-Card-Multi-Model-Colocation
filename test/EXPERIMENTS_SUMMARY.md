# 实验代码生成总结

## ✅ 已完成的工作

### 实验一：单模型 AI Core 数量对算子性能的影响

**目录**: `exp1_single_model/`

**文件列表**:
1. `README.md` - 实验说明文档
2. `scripts/run_single_model.py` - 单模型运行脚本（支持 AI Core 限制）
3. `scripts/run_sweep.py` - 批量实验脚本（扫描不同 AI Core 数量）
4. `analyze.py` - 性能分析和曲线绘制脚本
5. `test.sh` - 快速测试脚本

**功能**:
- ✅ 支持 Cube Core 限制 (1-20)
- ✅ 支持 Vector Core 限制 (1-40)
- ✅ 性能指标采集（延迟、吞吐量、P50/P95/P99）
- ✅ 批量扫描不同 AI Core 配置
- ✅ 自动生成性能曲线图

### 实验二：双模型 AI Core 数量和显存带宽对算子性能的影响

**目录**: `exp2_dual_model/`

**文件列表**:
1. `README.md` - 实验说明文档
2. `scripts/run_dual_model.py` - 双模型运行脚本（顺序执行，用于测试）
3. `scripts/controller_dual.py` - 双模型并行控制器（真正的并行执行）
4. `scripts/run_sweep.py` - 批量实验脚本（扫描 AI Core 和显存配置）
5. `analyze.py` - 性能分析和曲线绘制脚本
6. `test.sh` - 快速测试脚本

**功能**:
- ✅ 支持双模型并行运行
- ✅ 支持独立的 AI Core 限制（每个模型）
- ✅ 支持独立的显存使用率控制（模拟带宽竞争）
- ✅ 批量扫描不同配置组合
- ✅ 自动生成对比曲线图（单模型 vs 双模型）

## 📊 实验设计

### 实验一变量
- **自变量**: Cube Core (1-20), Vector Core (1-40)
- **因变量**: 延迟、吞吐量、P50/P95/P99 分位数
- **控制变量**: 模型、序列长度、显存使用率

### 实验二变量
- **自变量1**: Cube Core (1-20), Vector Core (1-40)
- **自变量2**: 显存使用率 (0.15-0.30，总和 0.30-0.60)
- **因变量**: 延迟、吞吐量、性能劣化程度
- **控制变量**: 模型、序列长度

## 🚀 快速开始

### 实验一
```bash
cd /vllm-workspace/test/exp1_single_model
bash test.sh  # 快速测试
```

### 实验二
```bash
cd /vllm-workspace/test/exp2_dual_model
bash test.sh  # 快速测试
```

详细说明请参考 `EXPERIMENTS_GUIDE.md`

## 📁 目录结构

```
test/
├── EXPERIMENTS_GUIDE.md          # 完整实验指南
├── EXPERIMENTS_SUMMARY.md         # 本文件
├── exp1_single_model/            # 实验一
│   ├── README.md
│   ├── scripts/
│   │   ├── run_single_model.py
│   │   └── run_sweep.py
│   ├── analyze.py
│   ├── test.sh
│   ├── profiling/                 # Profiling 数据
│   └── results/                   # 结果数据
│       ├── raw_data/              # 原始 JSON 数据
│       └── plots/                 # 生成的曲线图
└── exp2_dual_model/               # 实验二
    ├── README.md
    ├── scripts/
    │   ├── run_dual_model.py
    │   ├── controller_dual.py
    │   └── run_sweep.py
    ├── analyze.py
    ├── test.sh
    ├── profiling/                  # Profiling 数据
    └── results/                   # 结果数据
        ├── raw_data/              # 原始 JSON 数据
        └── plots/                 # 生成的曲线图
```

## 🔧 技术实现

### AI Core 限制
- 使用 `device_res_limit_config` 通过 vLLM-Ascend 设置
- 在 worker 进程的 `_init_device()` 中调用 `aclrtSetDeviceResLimit`
- 支持 Cube Core (type=0) 和 Vector Core (type=1)

### 显存控制
- 通过 `gpu_memory_utilization` 参数控制每个模型的显存使用
- 显存是隔离的（通过 malloc），但带宽是共享的
- 通过调整两个模型的显存使用率总和来模拟不同的带宽竞争强度

### 并行执行
- 实验二使用 `subprocess.Popen` 实现真正的并行
- 两个模型实例在独立的进程中运行
- 通过资源限制实现性能隔离

## 📈 输出结果

### 数据格式
- **JSON**: 详细的性能数据（每个实验一个文件）
- **CSV**: 汇总数据（便于分析）

### 曲线图
- AI Core 数量 vs 性能曲线
- 显存使用率 vs 性能曲线（实验二）
- 单模型 vs 双模型对比（实验二）

## ⚠️ 注意事项

1. **资源限制范围**:
   - Cube Core: 1-20
   - Vector Core: 1-40
   - 显存使用率总和建议 < 0.8

2. **实验时间**:
   - 单次实验: 1-3 分钟
   - 完整扫描: 20-60 分钟（取决于扫描范围）

3. **当前限制**:
   - 一次只能设置一种资源类型（Cube 或 Vector）
   - 如需同时限制两种，需要修改实现

## 📝 下一步

1. 运行快速测试验证代码
2. 根据实际需求调整扫描范围和参数
3. 运行完整实验收集数据
4. 分析结果并生成报告

