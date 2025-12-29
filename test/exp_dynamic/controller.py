#!/usr/bin/env python3
"""
简单控制器：读取任务配置，启动/停止/查看状态。
- 单机单卡，多任务并行，支持资源切片参数透传到子进程脚本。
- 仅使用标准库，不依赖第三方。

用法：
  python3 controller.py --config tasks_example.json start   # 启动全部任务
  python3 controller.py --config tasks_example.json status  # 查看状态
  python3 controller.py --config tasks_example.json stop    # 停止全部任务
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

BASE_DIR = Path(__file__).parent
LOG_DIR = BASE_DIR / "logs"
PID_FILE = BASE_DIR / "pids.json"


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_pids() -> Dict[str, int]:
    if PID_FILE.exists():
        with open(PID_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_pids(pids: Dict[str, int]) -> None:
    with open(PID_FILE, "w", encoding="utf-8") as f:
        json.dump(pids, f, indent=2)


def is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def start_task(task: Dict, pids: Dict[str, int]) -> None:
    task_id = task["id"]
    log_path = LOG_DIR / f"{task_id}.log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update(task.get("env", {}))

    # 可选：为单卡分配 ASCEND_RT_VISIBLE_DEVICES，这里示例不强制设置
    if "device_id" in task:
        env.setdefault("ASCEND_RT_VISIBLE_DEVICES", str(task["device_id"]))

    cmd: List[str] = task["cmd"] + task.get("args", [])
    log_fp = open(log_path, "w")
    proc = subprocess.Popen(
        cmd,
        stdout=log_fp,
        stderr=subprocess.STDOUT,
        env=env,
    )
    pids[task_id] = proc.pid
    print(f"[start] task={task_id} pid={proc.pid} log={log_path}")


def stop_task(task_id: str, pids: Dict[str, int]) -> None:
    pid = pids.get(task_id)
    if not pid:
        print(f"[stop] task={task_id} not found in pid file")
        return
    if not is_running(pid):
        print(f"[stop] task={task_id} pid={pid} not running")
        pids.pop(task_id, None)
        return
    try:
        os.kill(pid, signal.SIGTERM)
        print(f"[stop] task={task_id} pid={pid} SIGTERM sent")
    except Exception as e:
        print(f"[stop] task={task_id} pid={pid} error: {e}")
    pids.pop(task_id, None)


def status_task(task_id: str, pid: int) -> None:
    running = is_running(pid)
    status_str = "✅ 运行中" if running else "❌ 已停止"
    log_path = LOG_DIR / f"{task_id}.log"
    
    # 尝试读取日志最后几行，判断任务状态
    last_line = ""
    if log_path.exists():
        try:
            with open(log_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
                if lines:
                    last_line = lines[-1].strip()[:80]  # 最后一行前80字符
        except Exception:
            pass
    
    print(f"[status] task={task_id} pid={pid} {status_str}")
    if last_line:
        print(f"         last log: {last_line}")


def cmd_start(cfg_path: str):
    cfg = load_config(cfg_path)
    pids = load_pids()
    
    print(f"\n=== 启动 {len(cfg.get('tasks', []))} 个并行任务 ===\n")
    
    # 使用 subprocess.Popen 非阻塞启动，实现真正的并行执行
    # 每个任务都会立即fork一个新进程，不会等待前一个任务完成
    for task in cfg.get("tasks", []):
        start_task(task, pids)
        # 可选：添加小延迟，避免同时启动过多任务导致资源争抢
        # time.sleep(0.5)  # 如果需要，取消注释
    
    save_pids(pids)
    print(f"\n✅ 所有任务已并行启动，PID保存在: {PID_FILE}")
    print(f"📝 日志目录: {LOG_DIR}")
    print(f"💡 使用 'python3 controller.py --config {cfg_path} status' 查看运行状态\n")


def cmd_stop(cfg_path: str):
    cfg = load_config(cfg_path)
    pids = load_pids()
    for task in cfg.get("tasks", []):
        stop_task(task["id"], pids)
    save_pids(pids)


def cmd_status(cfg_path: str):
    cfg = load_config(cfg_path)
    pids = load_pids()
    for task in cfg.get("tasks", []):
        pid = pids.get(task["id"])
        if pid:
            status_task(task["id"], pid)
        else:
            print(f"[status] task={task['id']} pid=None running=False")
    print(f"[status] pid file: {PID_FILE}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="任务配置 JSON")
    parser.add_argument("action", choices=["start", "stop", "status"], help="操作")
    args = parser.parse_args()

    if args.action == "start":
        cmd_start(args.config)
    elif args.action == "stop":
        cmd_stop(args.config)
    elif args.action == "status":
        cmd_status(args.config)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()

