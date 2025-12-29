#!/usr/bin/env python3
"""
简单基线结果绘图：
- LLM 基线：平均单次生成耗时 (s) （含并行 2 条 prompt）
- ResNet-50 基线：吞吐 (images/s)

数据可按需替换。
"""

import matplotlib.pyplot as plt

# === 基线数据（请根据最新运行结果替换） ===
llm_avg_latency_s = 1.225  # LLM 平均单次生成耗时，单位秒
llm_prompts_per_batch = 2  # 并行 prompt 数

resnet_throughput_ips = 2215.68  # ResNet-50 吞吐 images/s
resnet_batch = 32

# 计算 LLM 每批（2 prompt）等效吞吐（请求/秒）
llm_req_per_sec = llm_prompts_per_batch / llm_avg_latency_s

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# 子图1：LLM 延迟（秒）
axes[0].bar(["LLM (2 prompts/batch)"], [llm_avg_latency_s], color="#4C72B0")
axes[0].set_ylabel("平均生成耗时 (s)")
axes[0].set_title("LLM 基线延迟")
axes[0].grid(axis="y", linestyle="--", alpha=0.4)

# 子图2：吞吐对比
labels = ["LLM 请求吞吐\n(req/s, 2 prompts/batch)", f"ResNet-50\n(images/s, batch={resnet_batch})"]
values = [llm_req_per_sec, resnet_throughput_ips]
axes[1].bar(labels, values, color=["#55A868", "#C44E52"])
axes[1].set_ylabel("吞吐")
axes[1].set_title("LLM vs ResNet 基线吞吐对比")
axes[1].grid(axis="y", linestyle="--", alpha=0.4)

fig.suptitle("基线性能对比（device_res_limit disabled）", fontsize=14)
fig.tight_layout(rect=[0, 0, 1, 0.95])

plt.savefig("baseline.png", dpi=150)
print("已生成 baseline.png")

