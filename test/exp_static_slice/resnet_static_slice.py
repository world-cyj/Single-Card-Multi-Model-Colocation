#!/usr/bin/env python3
"""
ResNet-50 静态资源切片测试
- 支持在 set_device 之后调用 acl.rt.set_device_res_limit

用法示例：
  python3 resnet_static_slice.py --batch 32 --repeat 100 --warmup 10 \
    --res-limit-enabled true --res-limit-type 0 --res-limit-value 30
"""

import argparse
import json
import os
import time

import torch
import torch_npu  # noqa: F401
import torchvision.models as models


def str2bool(v: str) -> bool:
    return v.lower() in ("1", "true", "yes", "y", "on")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=32, help="batch size")
    p.add_argument("--repeat", type=int, default=100, help="计时迭代次数")
    p.add_argument("--warmup", type=int, default=10, help="预热次数")
    p.add_argument("--res-limit-enabled", type=str, default="false",
                   help="是否启用 device_res_limit (true/false)")
    p.add_argument("--res-limit-type", type=int, default=0,
                   help="资源限制类型 (aclrtDevResLimitType)")
    p.add_argument("--res-limit-value", type=int, default=0,
                   help="资源限制值")
    p.add_argument("--device-id", type=int, default=0, help="NPU device id")
    p.add_argument("--emit-metrics-json", type=str, default="true",
                   help="是否输出 JSON 指标，方便 sweep 解析 (true/false)")
    return p.parse_args()


def try_set_device_res_limit(enabled: bool, device_id: int, res_type: int, res_value: int):
    if not enabled:
        print("[Config] device_res_limit: disabled")
        return
    try:
        import acl.rt
    except Exception as e:
        print(f"[Warn] acl.rt import failed, skip set_device_res_limit: {e}")
        return
    try:
        ret = acl.rt.set_device_res_limit(device_id, res_type, res_value)
        if ret == 0:
            print(f"[Config] device_res_limit set: device={device_id}, type={res_type}, value={res_value}")
        else:
            print(f"[Warn] set_device_res_limit failed code={ret}")
    except Exception as e:
        print(f"[Warn] set_device_res_limit exception: {e}")


def main():
    args = parse_args()

    device = torch.device(f"npu:{args.device_id}")
    torch.npu.set_device(device)

    # 资源限制设置（在 set_device 之后）
    try_set_device_res_limit(
        enabled=str2bool(args.res_limit_enabled),
        device_id=args.device_id,
        res_type=args.res_limit_type,
        res_value=args.res_limit_value,
    )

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

    print("=== ResNet-50 资源切片测试 ===")
    print(f"batch={args.batch}, repeat={args.repeat}, warmup={args.warmup}")
    print(f"总耗时: {total_time:.3f}s, 平均耗时: {avg_time*1000:.2f} ms/iter")
    print(f"吞吐: {imgs_per_sec:.2f} images/s")

    # 指标 JSON，方便 sweep 解析
    if str2bool(args.emit_metrics_json):
        metric = {
            "metric": "resnet_summary",
            "avg_iter_ms": avg_time * 1000,
            "throughput_ips": imgs_per_sec,
            "batch": args.batch,
            "repeat": args.repeat,
            "res_limit_enabled": str2bool(args.res_limit_enabled),
            "res_limit_type": args.res_limit_type,
            "res_limit_value": args.res_limit_value,
        }
        print("METRIC_JSON", json.dumps(metric, ensure_ascii=False))


if __name__ == "__main__":
    main()



