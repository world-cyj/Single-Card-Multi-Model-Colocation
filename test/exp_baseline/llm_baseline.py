#!/usr/bin/env python3
"""
LLM 单任务基线性能测试（device_res_limit_config.enabled = False）

用法：
  python3 llm_baseline.py \
    --model /vllm-workspace/models/Qwen3-0.6B \
    --prompt "Hello, my name is" "The future of AI is" \
    --max-model-len 2048 \
    --temperature 0.8 \
    --top-p 0.95 \
    --max-new-tokens 64 \
    --repeat 5

说明：
- 默认禁用 device_res_limit_config（不传 additional_config 或 enabled=False）
- 仅做单进程、单卡基线，便于和后续切片实验对比
"""

import argparse
import json
import os
import time
from typing import List

from vllm import LLM, SamplingParams


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True,
                        help="模型路径或名称")
    parser.add_argument("--prompt", type=str, nargs="+", required=True,
                        help="测试用的 prompt 列表")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=16,
                        help="最大生成 token 数（减小以节省内存）")
    parser.add_argument("--repeat", type=int, default=5,
                        help="重复生成次数，用于取平均")
    parser.add_argument("--infinite-loop", action="store_true",
                        help="无限循环模式，用于观察 AI Core 利用率")
    parser.add_argument("--emit-metrics-json", action="store_true", default=True,
                        help="输出 JSON 格式的性能指标")
    parser.add_argument("--max-model-len", type=int, default=512,
                        help="最大序列长度（减小以节省内存）")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.3,
                        help="GPU 内存使用率（减小以支持多模型共卡）")
    return parser.parse_args()


def main():
    args = parse_args()

    # 必要环境
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    # 可选：ModelScope 加速
    os.environ.setdefault("VLLM_USE_MODELSCOPE", "True")

    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
    )

    # 不传 additional_config -> device_res_limit 默认 disabled
    print("==> 初始化 LLM ...")
    print(f"[Config] max_model_len={args.max_model_len}, gpu_memory_utilization={args.gpu_memory_utilization}")
    llm = LLM(
        model=args.model,
        dtype="float16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
    )

    prompts: List[str] = args.prompt

    # 预热一次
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
    req_per_sec = len(prompts) / avg_lat if avg_lat > 0 else 0.0
    
    print("\n=== 测试完成 ===")
    print(f"平均单次生成耗时: {avg_lat:.3f}s (含并行 {len(prompts)} 条 prompt)")
    print(f"吞吐量: {req_per_sec:.2f} req/s")
    print("样例输出：")
    for out in outputs:
        print(f"Prompt: {out.prompt!r}\nGenerated: {out.outputs[0].text!r}\n")
    
    # 输出 JSON 格式指标（如果启用）
    if args.emit_metrics_json:
        metric = {
            "metric": "llm_summary",
            "avg_latency_s": avg_lat,
            "req_per_sec": req_per_sec,
            "prompts_per_batch": len(prompts),
            "repeat": args.repeat,
            "res_limit_enabled": False,
            "latencies_s": latencies,
        }
        print("METRIC_JSON", json.dumps(metric, ensure_ascii=False))


if __name__ == "__main__":
    main()

