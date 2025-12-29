#!/usr/bin/env python3
"""
静态配比批量实验脚本（示例）
- 按给定配比列表，循环修改任务配置中的 res_limit_value，启动 -> 运行 N 秒 -> 停止。
- 仅示例流程，性能指标需根据实际脚本输出自行解析/采集。

用法示例：
  python3 sweep_static.py \
    --config tasks_example.json \
    --duration 120 \
    --splits "70,30" "50,50" "30,70"
"""

import argparse
import json
import time
from pathlib import Path
from typing import List

import sys
from pathlib import Path

# 添加当前目录到路径以便导入 controller
BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR))

from controller import cmd_start, cmd_stop  # 复用控制器

# BASE_DIR 已在上面定义
RESULT_CSV = BASE_DIR / "results_static.csv"
LOG_DIR = BASE_DIR / "logs"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="任务配置模板 JSON")
    p.add_argument("--duration", type=int, default=120, help="每个配比运行时长(秒)")
    p.add_argument("--splits", nargs="+", required=True,
                   help='资源配比列表，如 "70,30" 表示 task0=70, task1=30')
    return p.parse_args()


def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_config(path: str, cfg) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def apply_split(cfg, split: List[int]):
    """将 split 按顺序写入 tasks 的 res-limit-value"""
    tasks = cfg.get("tasks", [])
    for i, val in enumerate(split):
        if i < len(tasks):
            args = tasks[i].get("args", [])
            # 找到 --res-limit-value 的位置并替换
            if "--res-limit-value" in args:
                idx = args.index("--res-limit-value")
                if idx + 1 < len(args):
                    args[idx + 1] = str(val)
            tasks[i]["args"] = args
    return cfg


def append_result_row(f, split_str: str, task_id: str, metric: str, throughput, avg_latency_ms, note=""):
    f.write(f"{split_str},{task_id},{metric},{throughput},{avg_latency_ms},{note}\n")


def main():
    args = parse_args()
    template_cfg = load_config(args.config)

    for split_str in args.splits:
        split = [int(x) for x in split_str.split(",")]
        print(f"\n=== 配比 {split} ===")

        # 生成临时配置
        cfg = json.loads(json.dumps(template_cfg))
        cfg = apply_split(cfg, split)
        tmp_cfg_path = BASE_DIR / "tmp_config.json"
        save_config(tmp_cfg_path, cfg)

        # 启动
        cmd_start(str(tmp_cfg_path))

        # 运行 duration 秒
        print(f"运行 {args.duration} 秒 ...")
        time.sleep(args.duration)

        # 停止
        cmd_stop(str(tmp_cfg_path))

        # 解析日志中的 METRIC_JSON 行
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        header_needed = not RESULT_CSV.exists()
        with open(RESULT_CSV, "a", encoding="utf-8") as f:
            if header_needed:
                f.write("split,task_id,metric,throughput,avg_latency_ms,note\n")
            for log_file in LOG_DIR.glob("*.log"):
                task_id = log_file.stem
                metric_json = None
                try:
                    with open(log_file, "r", encoding="utf-8") as lf:
                        for line in lf:
                            if "METRIC_JSON" in line:
                                _, payload = line.split("METRIC_JSON", 1)
                                metric_json = json.loads(payload.strip())
                except Exception as e:
                    print(f"[warn] parse log {log_file}: {e}")
                if metric_json is None:
                    append_result_row(f, split_str, task_id, "", "", "", "no_metric")
                    continue
                metric_name = metric_json.get("metric", "")
                throughput = ""
                avg_latency_ms = ""
                note = ""
                if metric_name == "llm_summary":
                    throughput = metric_json.get("req_per_sec", "")
                    avg_latency_ms = (
                        float(metric_json.get("avg_latency_s", 0)) * 1000.0
                        if metric_json.get("avg_latency_s") is not None
                        else ""
                    )
                elif metric_name == "resnet_summary":
                    throughput = metric_json.get("throughput_ips", "")
                    avg_latency_ms = metric_json.get("avg_iter_ms", "")
                else:
                    note = "unknown_metric"
                append_result_row(f, split_str, task_id, metric_name, throughput, avg_latency_ms, note)

    print("\nSweep 完成，结果写入:", RESULT_CSV)


if __name__ == "__main__":
    main()

