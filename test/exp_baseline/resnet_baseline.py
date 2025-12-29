#!/usr/bin/env python3
"""
ResNet-50 单任务基线性能测试（device_res_limit_config.enabled = False）

用法：
  python3 resnet_baseline.py --batch 32 --repeat 100

说明：
- 使用 torchvision resnet50（预训练权重），随机输入
- 仅做单进程、单卡基线，便于和后续切片实验对比
"""

import argparse
import json
import os
import time

import torch
import torch_npu  # noqa: F401
import torchvision.models as models


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=32, help="batch size")
    parser.add_argument("--repeat", type=int, default=100, help="迭代次数（统计阶段）")
    parser.add_argument("--warmup", type=int, default=10, help="预热次数")
    parser.add_argument("--emit-metrics-json", action="store_true", default=True,
                        help="输出 JSON 格式的性能指标")
    return parser.parse_args()


def main():
    args = parse_args()

    device = torch.device("npu")
    torch.npu.set_device(device)

    # 模型
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    model = model.to(device).eval()

    # 随机输入
    x = torch.randn(args.batch, 3, 224, 224, device=device)

    def run_once():
        with torch.inference_mode():
            _ = model(x)

    # 预热
    for _ in range(args.warmup):
        run_once()
    torch.npu.synchronize()

    # 正式计时
    t0 = time.time()
    for _ in range(args.repeat):
        run_once()
    torch.npu.synchronize()
    t1 = time.time()

    total_time = t1 - t0
    avg_time = total_time / args.repeat
    imgs_per_sec = args.batch / avg_time

    print("=== ResNet-50 基线测试 ===")
    print(f"batch={args.batch}, repeat={args.repeat}, warmup={args.warmup}")
    print(f"总耗时: {total_time:.3f}s, 平均耗时: {avg_time*1000:.2f} ms/iter")
    print(f"吞吐: {imgs_per_sec:.2f} images/s")
    
    # 输出 JSON 格式指标（如果启用）
    if args.emit_metrics_json:
        metric = {
            "metric": "resnet_summary",
            "avg_iter_ms": avg_time * 1000,
            "throughput_ips": imgs_per_sec,
            "batch": args.batch,
            "repeat": args.repeat,
            "res_limit_enabled": False,
        }
        print("METRIC_JSON", json.dumps(metric, ensure_ascii=False))


if __name__ == "__main__":
    main()

