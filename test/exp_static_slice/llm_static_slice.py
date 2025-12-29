#!/usr/bin/env python3
"""
LLM 静态资源切片基线
- 支持 device_res_limit_config 可选开启/配置

用法示例：
  python3 llm_static_slice.py \
    --model /vllm-workspace/models/Qwen3-0.6B \
    --prompt "Hello, my name is" "The future of AI is" \
    --res-limit-enabled true \
    --res-limit-type 0 \
    --res-limit-value 10 \
    --repeat 3
"""

import argparse
import json
import os
import time
from typing import List

from vllm import LLM, SamplingParams


def str2bool(v: str) -> bool:
    return v.lower() in ("1", "true", "yes", "y", "on")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True, help="模型路径或名称")
    p.add_argument("--prompt", type=str, nargs="+", required=True, help="测试用 prompt 列表")
    p.add_argument("--max-model-len", type=int, default=512,
                   help="最大序列长度（减小以节省内存）")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.3,
                   help="GPU 内存使用率（减小以支持多模型共卡）")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-new-tokens", type=int, default=16,
                   help="最大生成 token 数（减小以节省内存）")
    p.add_argument("--repeat", type=int, default=5, help="重复次数")
    p.add_argument("--res-limit-enabled", type=str, default="false",
                   help="是否启用 device_res_limit_config (true/false)")
    p.add_argument("--res-limit-type", type=int, default=0, help="资源限制类型 (aclrtDevResLimitType)")
    p.add_argument("--res-limit-value", type=int, default=0, help="资源限制值")
    p.add_argument("--emit-metrics-json", type=str, default="true",
                   help="是否输出 JSON 指标，方便 sweep 解析 (true/false)")
    return p.parse_args()


def main():
    args = parse_args()

    # 基本环境
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_USE_MODELSCOPE", "True")

    # 构造 sampling
    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
    )

    # 资源限制配置
    additional_config = {}
    if str2bool(args.res_limit_enabled):
        additional_config["device_res_limit_config"] = {
            "enabled": True,
            "type": args.res_limit_type,
            "value": args.res_limit_value,
        }
        print(f"[Config] device_res_limit: enabled type={args.res_limit_type} value={args.res_limit_value}")
    else:
        print("[Config] device_res_limit: disabled")

    print("==> 初始化 LLM ...")
    print(f"[Config] max_model_len={args.max_model_len}, gpu_memory_utilization={args.gpu_memory_utilization}")
    llm = LLM(
        model=args.model,
        dtype="float16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
        additional_config=additional_config,
    )

    prompts: List[str] = args.prompt

    # 预热
    print("==> 预热 ...")
    llm.generate(prompts, sampling_params)

    print("==> 正式测试 ...")
    latencies = []
    for i in range(args.repeat):
        t0 = time.time()
        outputs = llm.generate(prompts, sampling_params)
        t1 = time.time()
        lat = t1 - t0
        latencies.append(lat)
        print(f"[{i+1}/{args.repeat}] latency={lat:.3f}s")

    avg_lat = sum(latencies) / len(latencies)
    print("\n=== 测试完成 ===")
    print(f"平均单次生成耗时: {avg_lat:.3f}s (含并行 {len(prompts)} 条 prompt)")
    for out in outputs:
        print(f"Prompt: {out.prompt!r}\nGenerated: {out.outputs[0].text!r}\n")

    # 指标 JSON，方便 sweep 解析
    if str2bool(args.emit_metrics_json):
        req_per_sec = len(prompts) / avg_lat if avg_lat > 0 else 0.0
        metric = {
            "metric": "llm_summary",
            "avg_latency_s": avg_lat,
            "req_per_sec": req_per_sec,
            "prompts_per_batch": len(prompts),
            "repeat": args.repeat,
            "res_limit_enabled": str2bool(args.res_limit_enabled),
            "res_limit_type": args.res_limit_type,
            "res_limit_value": args.res_limit_value,
            "latencies_s": latencies,
        }
        print("METRIC_JSON", json.dumps(metric, ensure_ascii=False))


if __name__ == "__main__":
    main()

