# 单卡双模型在线推理部署指南

## 📋 概述

本方案实现在单张昇腾 NPU 上同时部署两个 LLM 模型实例，通过 Cube Core 资源限制实现资源隔离，提供在线推理服务。

### 架构特点

- ✅ 单卡双模型并行运行
- ✅ 基于 FastAPI 的 RESTful API
- ✅ 通过 Cube Core 限制实现资源隔离
- ✅ 独立进程，互不影响
- ✅ 完整的性能监控和压测工具

---

## 🚀 快速开始

### 1. 环境准备

确保已安装：

```bash
pip install fastapi uvicorn aiohttp
# vLLM 和 Ascend 驱动应该已经安装
```

### 2. 启动双模型服务

```bash
cd /vllm-workspace/test

# 启动服务（两个相同的小模型）
python3 dual_model_online_server.py \
  --model-a-path /vllm-workspace/models/Qwen3-0.6B \
  --model-a-cube-limit 10 \
  --model-a-port 8000 \
  --model-b-path /vllm-workspace/models/Qwen3-0.6B \
  --model-b-cube-limit 10 \
  --model-b-port 8001 \
  --gpu-memory-utilization 0.4 \
  --max-model-len 512
```

**参数说明：**

- `--model-a-cube-limit 10`：模型 A 使用 10 个 Cube Core（约 50%）
- `--model-b-cube-limit 10`：模型 B 使用 10 个 Cube Core（约 50%）
- `--gpu-memory-utilization 0.4`：每个模型使用 40% HBM 显存
- 两个模型各占 50% 计算资源和 40% 显存，理论上不会互相干扰

**注意：** 昇腾 910B3 有约 20 个 Cube Core，每个 Cube 约占 5% 算力

### 3. 验证服务健康状态

```bash
# 检查模型 A
curl http://localhost:8000/health

# 检查模型 B
curl http://localhost:8001/health
```

### 4. 测试推理

```bash
# 向模型 A 发送请求
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "介绍一下大模型",
    "max_tokens": 100,
    "temperature": 0.8
  }'

# 向模型 B 发送请求
curl -X POST http://localhost:8001/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Explain what is LLM",
    "max_tokens": 100,
    "temperature": 0.8
  }'
```

---

## 📊 性能压测

### 运行压测脚本

在另一个终端运行：

```bash
cd /vllm-workspace/test

# 运行 60 秒压测，10 个并发
python3 benchmark_dual_models.py \
  --model-a-url http://localhost:8000 \
  --model-b-url http://localhost:8001 \
  --concurrency 10 \
  --duration 60
```

### 同时监控 NPU 资源

在第三个终端运行：

```bash
watch -n 1 'npu-smi info -i 0 -t usages'
```

**观察指标：**

- `AICore(%)`: 总 AI Core 利用率（两个模型加起来应接近 100%）
- `HBM(%)`: 显存使用率
- `Chip(%)`: 芯片整体利用率

---

## 🔬 验证资源隔离效果

### 实验 1：对称配置（各 50%）

```bash
# 启动服务
python3 dual_model_online_server.py \
  --model-a-path /vllm-workspace/models/Qwen3-0.6B \
  --model-a-cube-limit 10 \
  --model-b-path /vllm-workspace/models/Qwen3-0.6B \
  --model-b-cube-limit 10 \
  --gpu-memory-utilization 0.4

# 压测
python3 benchmark_dual_models.py --duration 60 --concurrency 10
```

**预期结果：**

- 两个模型的平均延迟应该接近（误差 < 10%）
- 两个模型的吞吐量应该接近（误差 < 10%）
- 资源隔离良好

### 实验 2：非对称配置（70% vs 30%）

```bash
# 启动服务
python3 dual_model_online_server.py \
  --model-a-path /vllm-workspace/models/Qwen3-0.6B \
  --model-a-cube-limit 14 \
  --model-b-path /vllm-workspace/models/Qwen3-0.6B \
  --model-b-cube-limit 6 \
  --gpu-memory-utilization 0.4

# 压测
python3 benchmark_dual_models.py --duration 60 --concurrency 10
```

**预期结果：**

- Model A 的延迟应该更低（资源更多）
- Model A 的吞吐量应该更高
- 体现资源分配的差异

### 实验 3：不同模型大小

```bash
# 如果你有不同大小的模型（例如 0.6B 和 1.8B）
python3 dual_model_online_server.py \
  --model-a-path /vllm-workspace/models/Qwen3-0.6B \
  --model-a-cube-limit 8 \
  --model-b-path /vllm-workspace/models/Qwen3-1.8B \
  --model-b-cube-limit 12 \
  --gpu-memory-utilization 0.35

# 压测
python3 benchmark_dual_models.py --duration 60 --concurrency 10
```

---

## 📈 结果分析

压测完成后会生成 `benchmark_results.json`，包含：

```json
{
  "config": {
    "model_a_url": "http://localhost:8000",
    "model_b_url": "http://localhost:8001",
    "concurrency": 10,
    "duration": 60
  },
  "model_a": {
    "total_requests": 300,
    "successful_requests": 298,
    "avg_latency": 1.234,
    "p50_latency": 1.150,
    "p95_latency": 1.890,
    "throughput": 4.97,
    "avg_tokens_per_sec": 85.6
  },
  "model_b": {
    "total_requests": 300,
    "successful_requests": 297,
    "avg_latency": 1.256,
    "p50_latency": 1.170,
    "p95_latency": 1.920,
    "throughput": 4.95,
    "avg_tokens_per_sec": 84.2
  },
  "comparison": {
    "latency_diff_percent": 1.78,
    "throughput_diff_percent": -0.40
  }
}
```

### 关键指标

1. **延迟（Latency）**
   - `avg_latency`: 平均延迟
   - `p95_latency`: 95% 请求的延迟上界
   - 两个模型差异 < 10% 说明资源隔离良好

2. **吞吐量（Throughput）**
   - `throughput`: 每秒处理请求数
   - `avg_tokens_per_sec`: 每秒生成 token 数
   - 反映模型的实际处理能力

3. **成功率**
   - 应接近 100%
   - 如果有失败，检查超时配置或资源不足

---

## 🔧 配合 msprof 做深度分析

### 1. 单模型 baseline

```bash
# 先跑一个单模型 baseline（不限制资源）
python3 force_resource_limit_worker_test.py baseline \
  --model /vllm-workspace/models/Qwen3-0.6B \
  --gpu-memory-utilization 0.8 \
  --max-model-len 512 \
  --warmup 2 \
  --repeat 10 \
  --emit-metrics-json baseline_single_model.json
```

### 2. 双模型在线服务 + msprof

```bash
# 在一个终端启动服务
msprof --output=msprof_reports/dual_model \
  --application="python3 dual_model_online_server.py --model-a-path /vllm-workspace/models/Qwen3-0.6B --model-a-cube-limit 10 --model-b-path /vllm-workspace/models/Qwen3-0.6B --model-b-cube-limit 10 --gpu-memory-utilization 0.4" &

# 等待服务启动（约 30 秒）
sleep 30

# 在另一个终端运行压测
python3 benchmark_dual_models.py --duration 30 --concurrency 5

# 压测完成后停止 msprof
# Ctrl+C 或 kill 对应进程
```

---

## 🎯 验证要点

### 1. 资源隔离验证

- ✅ 两个模型的延迟/吞吐应该稳定且接近（对称配置下）
- ✅ 一个模型高负载不应显著影响另一个模型
- ✅ `npu-smi` 应该看到稳定的 AICore 利用率

### 2. 性能对比

- ✅ 单模型 full 资源 vs 双模型各 50% 资源
- ✅ 双模型总吞吐 ≈ 单模型吞吐（理想情况）
- ✅ 单个请求延迟：双模型 ≈ 单模型 × 1.1-1.3（有些开销是正常的）

### 3. 实用性验证

- ✅ 可以同时服务不同用户/应用
- ✅ 资源利用率更高（两个小模型 > 一个大模型闲置）
- ✅ 故障隔离（一个模型崩溃不影响另一个）

---

## 📝 常见问题

### Q1: 两个模型延迟差异很大？

**A:** 检查：

1. Cube 分配是否合理（总和不超过 20）
2. 显存分配是否合理（总和不超过 0.9）
3. 是否有其他进程占用 NPU

### Q2: 服务启动失败？

**A:** 检查：

1. 端口是否被占用（`lsof -i :8000`）
2. 模型路径是否正确
3. 显存是否足够（`npu-smi info`）

### Q3: 压测时请求失败？

**A:** 调整：

1. 增加超时时间（默认 60s）
2. 减少并发数
3. 增加每个模型的 Cube 限制

### Q4: AICore 利用率不高？

**A:** 可能原因：

1. batch size 太小（增加 `--concurrency`）
2. 模型太小（换更大的模型）
3. 显存限制了 KV cache（增加 `--gpu-memory-utilization`）

---

## 🎓 进阶玩法

### 1. 三模型部署

```bash
# 理论上可以跑 3-4 个小模型
# 每个分配 5-7 个 Cube Core
```

### 2. 动态调整资源

```bash
# 高峰期：Model A 15 Cube, Model B 5 Cube
# 低峰期：Model A 10 Cube, Model B 10 Cube
# 需要重启服务
```

### 3. 不同业务场景

```bash
# Model A: 聊天对话（延迟敏感，分配更多资源）
# Model B: 离线摘要（吞吐优先，资源相对少）
```

---

## 📚 总结

通过本方案，你可以：

1. ✅ 在单卡上部署多个 LLM 实例
2. ✅ 通过 Cube Core 限制实现资源隔离
3. ✅ 获得完整的性能监控数据
4. ✅ 验证共卡部署的可行性

这为 **昇腾 NPU 的多租户部署、混合负载优化** 提供了技术基础！

现在我再创建一个快速启动脚本和使用说明文档：单卡双模型部署使用指南Document # 单卡双模型在线推理部署指南

## 📋 概述

本方案实现在单张昇腾 NPU 上同时部署两个 LLM 模型实例，通过 Cube Core 资源限制实现资源隔离，提供在线推理服务。

### 架构特点
- ✅ 单卡双模型并行运行
- ✅ 基于 FastAPI 的 RESTful API
- ✅ 通过 Cube Core 限制实现资源隔离
- ✅ 独立进程，互不影响
- ✅ 完整的性能监控和压测工具

---

## 🚀 快速开始

### 1. 环境准备

确保已安装：
```bash
p完美！现在给你总结一下完整的测试方案：
🎯 单卡双模型在线推理方案
我已经创建了三个文件：
1️⃣ dual_model_online_server.py - 双模型服务器

基于 FastAPI + vLLM
使用 multiprocessing.spawn 启动两个独立进程
每个进程运行一个模型实例，配置独立的 Cube Core 限制
提供 RESTful API（/health 和 /generate）

2️⃣ benchmark_dual_models.py - 压测客户端

异步并发请求两个模型
统计延迟、吞吐、成功率等指标
生成详细的 JSON 报告
自动对比两个模型的性能差异

3️⃣ 使用指南.md - 完整文档

快速开始教程
多种实验场景（对称/非对称配置）
结果分析方法
常见问题排查

🚀 快速开始（3 步）
bash# 第 1 步：启动双模型服务
python3 dual_model_online_server.py \
  --model-a-path /vllm-workspace/models/Qwen3-0.6B \
  --model-a-cube-limit 10 \
  --model-b-path /vllm-workspace/models/Qwen3-0.6B \
  --model-b-cube-limit 10 \
  --gpu-memory-utilization 0.4

# 第 2 步：（新终端）运行压测
python3 benchmark_dual_models.py --duration 60 --concurrency 10

# 第 3 步：（新终端）监控 NPU
watch -n 1 'npu-smi info -i 0 -t usages'
📊 验证要点

资源隔离：两个模型延迟/吞吐应该接近（误差 < 10%）
总体性能：双模型总吞吐 ≈ 单模型全资源吞吐
AICore 利用率：应该稳定在高位（70-90%）
故障隔离：一个模型崩溃不影响另一个

相比离线测试，这个在线方案更接近真实生产环境，能更好地验证 "小模型共卡部署" 的可行性！