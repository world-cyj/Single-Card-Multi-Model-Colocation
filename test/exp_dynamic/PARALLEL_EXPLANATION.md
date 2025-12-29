# 多任务并行执行机制说明

## 并行实现原理

### 1. **subprocess.Popen 非阻塞启动**

`controller.py` 使用 Python 的 `subprocess.Popen` 来启动每个任务：

```python
proc = subprocess.Popen(
    cmd,
    stdout=log_fp,
    stderr=subprocess.STDOUT,
    env=env,
)
```

**关键点**：
- `Popen` 是**非阻塞**的，调用后立即返回，不会等待子进程执行完成
- 每个 `Popen` 调用都会 fork 一个新的独立进程
- 多个 `Popen` 调用在循环中快速执行，所有进程几乎同时启动

### 2. **进程独立性**

每个任务都是独立的进程：
- 独立的 PID（进程ID）
- 独立的文件描述符（日志文件）
- 独立的进程环境（环境变量）
- 独立的 NPU 设备上下文（通过 `aclrtSetDevice`）

### 3. **NPU 资源隔离**

每个进程通过 `device_res_limit` 设置独立的资源限制：

```
进程 llmA  → 设置 Cube Core = 10 → 在 NPU 上创建独立的资源上下文
进程 resnetB → 设置 Cube Core = 10 → 在 NPU 上创建独立的资源上下文
进程 llmB  → 设置 Cube Core = 10 → 在 NPU 上创建独立的资源上下文
进程 resnetC → 设置 Cube Core = 10 → 在 NPU 上创建独立的资源上下文
```

NPU 硬件会自动调度这些资源上下文，实现：
- **空间复用**：多个进程共享同一张 NPU 卡
- **资源隔离**：每个进程只能使用其分配的资源限制值
- **并行执行**：不同进程的任务可以在 NPU 上并行运行

## 执行流程示例

### 时间线（并行启动）

```
时间 0ms:  controller.py 开始执行
时间 1ms:  启动 llmA     → fork 进程 PID=3065020 → 立即返回
时间 2ms:  启动 resnetB  → fork 进程 PID=3065021 → 立即返回
时间 3ms:  启动 llmB     → fork 进程 PID=3065022 → 立即返回
时间 4ms:  启动 resnetC  → fork 进程 PID=3065023 → 立即返回
时间 5ms:  controller.py 执行完成（所有任务已在后台并行运行）
```

### 进程状态

```
PID 3065020 (llmA)     → 初始化 LLM 模型 → Worker 进程启动 → 执行推理
PID 3065021 (resnetB)  → 初始化 ResNet → 执行推理 → 快速完成
PID 3065022 (llmB)     → 初始化 LLM 模型 → Worker 进程启动 → 执行推理
PID 3065023 (resnetC)  → 初始化 ResNet → 执行推理 → 快速完成
```

所有进程**同时**在 NPU 上运行，NPU 硬件根据资源限制进行调度。

## 验证并行执行

### 方法 1: 查看进程列表

```bash
ps aux | grep -E "(llm_static_slice|resnet_static_slice)" | grep -v grep
```

应该看到多个进程同时运行。

### 方法 2: 查看日志时间戳

```bash
cd /vllm-workspace/test/exp_dynamic/logs
ls -lth *.log  # 查看文件修改时间

# 查看不同任务的日志，确认它们在同一时间段运行
tail -f llmA.log &      # 后台监控 llmA
tail -f resnetB.log &   # 后台监控 resnetB
```

### 方法 3: 监控 NPU 使用情况

```bash
# 使用 npu-smi 查看 NPU 使用情况
npu-smi info

# 应该看到多个进程同时使用 NPU
```

### 方法 4: 查看任务状态

```bash
cd /vllm-workspace/test/exp_dynamic
python3 controller.py --config tasks_example.json status
```

输出示例：
```
[status] task=llmA pid=3065020 ✅ 运行中
[status] task=resnetB pid=3065021 ✅ 运行中
[status] task=llmB pid=3065022 ✅ 运行中
[status] task=resnetC pid=3065023 ✅ 运行中
```

## 关键代码位置

### controller.py 中的并行启动

```python
def cmd_start(cfg_path: str):
    cfg = load_config(cfg_path)
    pids = load_pids()
    
    # 循环中快速启动所有任务（非阻塞）
    for task in cfg.get("tasks", []):
        start_task(task, pids)  # Popen 立即返回，不等待
        # 所有任务几乎同时启动，真正并行执行
    
    save_pids(pids)
```

### start_task 函数

```python
def start_task(task: Dict, pids: Dict[str, int]) -> None:
    # ... 准备命令和环境 ...
    
    # 非阻塞启动子进程
    proc = subprocess.Popen(
        cmd,
        stdout=log_fp,
        stderr=subprocess.STDOUT,
        env=env,
    )
    # Popen 立即返回，子进程在后台独立运行
    pids[task_id] = proc.pid
```

## 注意事项

### 1. **进程生命周期**

- `controller.py` 启动任务后立即退出，不会等待任务完成
- 任务在后台独立运行，直到：
  - 任务脚本自然结束
  - 手动调用 `controller.py stop`
  - 进程被 kill 信号终止

### 2. **日志文件**

- 每个任务的日志写入独立的文件：`logs/{task_id}.log`
- 日志是实时追加的，可以使用 `tail -f` 监控

### 3. **资源限制**

- 每个进程独立设置 `device_res_limit`
- 资源限制值总和可以超过硬件最大值（如 4×10=40 > 20）
- NPU 硬件会自动调度和隔离，但实际可用资源受硬件限制

### 4. **启动顺序**

- 任务按配置文件中的顺序启动
- 由于 `Popen` 非阻塞，启动时间差很小（毫秒级）
- 如需错开启动时间，可在循环中添加 `time.sleep(0.5)`

## 总结

多任务并行执行的核心机制：
1. ✅ **非阻塞进程启动**：`subprocess.Popen` 立即返回
2. ✅ **独立进程空间**：每个任务独立的进程、环境、资源限制
3. ✅ **NPU 硬件调度**：硬件层自动实现资源隔离和并行执行
4. ✅ **后台运行**：控制器不阻塞，任务独立运行直到完成或终止

这实现了真正意义上的多任务并行，多个小模型可以在同一张 NPU 卡上同时运行，实现资源复用和性能隔离。

