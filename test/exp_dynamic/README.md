# 中间件设计与示例代码（单机单卡，多任务/多模型，资源切片）

本目录提供一个最小可用的“控制面 + 启动器”示例，便于快速开展单卡多任务的静态/动态资源切片实验。

## 结构
```
test/exp_dynamic/
  ├─ controller.py        # 控制面：启动/停止/状态，读取任务配置
  ├─ sweep_static.py      # 简单的静态配比批量实验脚本（可选使用）
  ├─ tasks_example.json   # 示例任务配置（LLM + ResNet）
  └─ README.md            # 本说明
```

依赖：仅标准库（json、argparse、subprocess、pathlib、time、signal）。

## 配置文件示例（tasks_example.json）
```json
{
  "tasks": [
    {
      "id": "llmA",
      "type": "llm",
      "device_id": 0,
      "cmd": ["python3", "/vllm-workspace/test/exp_static_slice/llm_static_slice.py"],
      "args": [
        "--model", "/vllm-workspace/models/Qwen3-0.6B",
        "--prompt", "Hello, my name is", "The future of AI is",
        "--max-model-len", "512",
        "--gpu-memory-utilization", "0.25",
        "--temperature", "0.8",
        "--top-p", "0.95",
        "--max-new-tokens", "16",
        "--repeat", "3",
        "--res-limit-enabled", "true",
        "--res-limit-type", "0",
        "--res-limit-value", "10"
      ],
      "env": {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_USE_MODELSCOPE": "True"
      }
    },
    {
      "id": "resnetB",
      "type": "cv",
      "device_id": 0,
      "cmd": ["python3", "/vllm-workspace/test/exp_static_slice/resnet_static_slice.py"],
      "args": [
        "--batch", "32",
        "--repeat", "200",
        "--warmup", "10",
        "--res-limit-enabled", "true",
        "--res-limit-type", "0",
        "--res-limit-value", "10"
      ],
      "env": {}
    }
  ]
}
```
说明：
- `cmd` 指向对应脚本（LLM/ResNet）。
- `args` 中直接传入资源切片参数 `--res-limit-*`。
- `env` 可设置必要环境变量（如 `VLLM_WORKER_MULTIPROC_METHOD=spawn`）。
- `device_id` 预留（单卡场景可共用 0；多卡可扩展为设置 `ASCEND_RT_VISIBLE_DEVICES` 等）。
- 资源切片类型/取值需按 CANN/ACL 文档填写真实枚举值。

## 使用方式

### 启动/停止/查看状态
```bash
cd /vllm-workspace/test/exp_dynamic

# 启动全部任务
python3 controller.py --config tasks_example.json start

# 查看状态（PID、是否在运行、日志路径）
python3 controller.py --config tasks_example.json status

# 停止全部任务
python3 controller.py --config tasks_example.json stop
```

日志：
- 默认写入 `logs/{task_id}.log`
- PID 信息持久化在 `pids.json`

### 静态配比批量实验（可选）
`sweep_static.py` 提供一个示例，按预设配比矩阵循环启动/压测/停止，解析日志中的 `METRIC_JSON`，写入 `results_static.csv`。

运行示例：
```bash
python3 sweep_static.py \
  --config tasks_example.json \
  --duration 120 \
  --splits "10,10,10,10" "15,15,15,15" "5,5,5,5"
```

## 思路与扩展
- **控制面**：当前为本地 CLI，可扩展为 HTTP API（Flask/FastAPI）或 k8s Operator。
- **执行面**：每个任务独立子进程，启动前设置 res_limit 参数，未来可改为容器化。
- **监控**：目前未内置采集，可在任务脚本中周期上报吞吐/延迟，控制面汇总；或调用 `npu-smi info` 获取利用率/HBM。
- **动态策略**：在控制面加入简单决策（如 SLA 不达标则调整配比并重启任务），对比无切片/静态/动态三种模式。

## 已补充的能力与使用建议
- **指标输出**：LLM/ResNet 脚本会打印 `METRIC_JSON {...}`，包含吞吐/延迟，便于解析。
- **批量解析**：`sweep_static.py` 会在每轮结束解析 `logs/*.log` 的 `METRIC_JSON` 写入 `results_static.csv`，列：`split, task_id, metric, throughput, avg_latency_ms, note`。
- **多任务占位**：`tasks_example.json` 已包含 llmA/resnetB/llmB，占位配比可按需调整。

使用步骤建议：
1) 先跑静态配比 sweep：例如 `--splits "10,10,10,10" "15,15,15,15" "5,5,5,5"`，查看 `results_static.csv`。
2) 若需动态策略：新增 `dynamic_policy.py`（未提供），基于 SLA/利用率调整配比，调用 `controller.py` 停/启应用新配比；可对比无切片/静态/动态三种模式。


