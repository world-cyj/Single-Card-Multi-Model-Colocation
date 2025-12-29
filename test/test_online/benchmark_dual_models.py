#!/usr/bin/env python3
"""
双模型在线推理服务压测客户端
用于验证单卡双模型部署的性能和资源隔离效果
"""

import asyncio
import aiohttp
import time
import json
import argparse
from typing import List, Dict, Any
from dataclasses import dataclass, asdict
import statistics


@dataclass
class RequestMetrics:
    model_id: str
    prompt: str
    latency: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    success: bool
    error: str = ""


@dataclass
class ModelStats:
    model_id: str
    total_requests: int
    successful_requests: int
    failed_requests: int
    avg_latency: float
    p50_latency: float
    p95_latency: float
    p99_latency: float
    min_latency: float
    max_latency: float
    throughput: float  # req/s
    avg_tokens_per_sec: float


class DualModelBenchmark:
    def __init__(
        self,
        model_a_url: str,
        model_b_url: str,
        concurrency: int = 10,
        duration: int = 60,
    ):
        self.model_a_url = model_a_url
        self.model_b_url = model_b_url
        self.concurrency = concurrency
        self.duration = duration
        self.metrics: List[RequestMetrics] = []
        
        # 测试用 prompts
        self.prompts = [
            "介绍一下大模型和小模型的区别。",
            "Explain what NPU AICore resource limiting is and why it is useful.",
            "写一段关于昇腾 910B3 单卡多模型共卡部署的技术说明。",
            "Describe how to run multiple LLM instances on a single Ascend NPU.",
            "什么是 Transformer 架构？请详细解释。",
            "How does attention mechanism work in neural networks?",
            "解释一下什么是推理加速技术。",
            "What are the benefits of using vLLM for LLM inference?",
        ]
    
    async def send_request(
        self,
        session: aiohttp.ClientSession,
        url: str,
        model_id: str,
        prompt: str,
        max_tokens: int = 100,
    ) -> RequestMetrics:
        """发送单个推理请求"""
        payload = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.8,
            "top_p": 0.95,
        }
        
        start_time = time.time()
        try:
            async with session.post(
                f"{url}/generate",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=60),
            ) as response:
                latency = time.time() - start_time
                
                if response.status == 200:
                    data = await response.json()
                    return RequestMetrics(
                        model_id=model_id,
                        prompt=prompt[:50] + "...",
                        latency=latency,
                        prompt_tokens=data.get("prompt_tokens", 0),
                        completion_tokens=data.get("completion_tokens", 0),
                        total_tokens=data.get("prompt_tokens", 0) + data.get("completion_tokens", 0),
                        success=True,
                    )
                else:
                    return RequestMetrics(
                        model_id=model_id,
                        prompt=prompt[:50] + "...",
                        latency=latency,
                        prompt_tokens=0,
                        completion_tokens=0,
                        total_tokens=0,
                        success=False,
                        error=f"HTTP {response.status}",
                    )
        except Exception as e:
            latency = time.time() - start_time
            return RequestMetrics(
                model_id=model_id,
                prompt=prompt[:50] + "...",
                latency=latency,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                success=False,
                error=str(e),
            )
    
    async def worker(
        self,
        session: aiohttp.ClientSession,
        worker_id: int,
        stop_event: asyncio.Event,
    ):
        """工作协程，持续发送请求直到 duration 时间到"""
        request_count = 0
        
        while not stop_event.is_set():
            # 交替向两个模型发送请求
            if request_count % 2 == 0:
                url = self.model_a_url
                model_id = "model_a"
            else:
                url = self.model_b_url
                model_id = "model_b"
            
            # 随机选择一个 prompt
            prompt = self.prompts[request_count % len(self.prompts)]
            
            # 发送请求
            metrics = await self.send_request(session, url, model_id, prompt)
            self.metrics.append(metrics)
            
            request_count += 1
            
            # 短暂休息，避免过于密集
            await asyncio.sleep(0.1)
    
    def calculate_stats(self, model_id: str) -> ModelStats:
        """计算单个模型的统计指标"""
        model_metrics = [m for m in self.metrics if m.model_id == model_id]
        
        if not model_metrics:
            return ModelStats(
                model_id=model_id,
                total_requests=0,
                successful_requests=0,
                failed_requests=0,
                avg_latency=0.0,
                p50_latency=0.0,
                p95_latency=0.0,
                p99_latency=0.0,
                min_latency=0.0,
                max_latency=0.0,
                throughput=0.0,
                avg_tokens_per_sec=0.0,
            )
        
        successful = [m for m in model_metrics if m.success]
        latencies = [m.latency for m in successful]
        
        if not latencies:
            latencies = [0.0]
        
        latencies_sorted = sorted(latencies)
        
        total_tokens = sum(m.total_tokens for m in successful)
        total_time = sum(m.latency for m in successful)
        
        return ModelStats(
            model_id=model_id,
            total_requests=len(model_metrics),
            successful_requests=len(successful),
            failed_requests=len(model_metrics) - len(successful),
            avg_latency=statistics.mean(latencies),
            p50_latency=latencies_sorted[len(latencies_sorted) // 2],
            p95_latency=latencies_sorted[int(len(latencies_sorted) * 0.95)],
            p99_latency=latencies_sorted[int(len(latencies_sorted) * 0.99)],
            min_latency=min(latencies),
            max_latency=max(latencies),
            throughput=len(successful) / self.duration if self.duration > 0 else 0.0,
            avg_tokens_per_sec=total_tokens / total_time if total_time > 0 else 0.0,
        )
    
    async def run(self):
        """运行压测"""
        print("=" * 80)
        print("双模型在线推理压测")
        print("=" * 80)
        print(f"模型 A URL: {self.model_a_url}")
        print(f"模型 B URL: {self.model_b_url}")
        print(f"并发数: {self.concurrency}")
        print(f"持续时间: {self.duration} 秒")
        print("=" * 80)
        
        # 检查服务健康状态
        print("\n检查服务健康状态...")
        async with aiohttp.ClientSession() as session:
            for url, name in [(self.model_a_url, "Model A"), (self.model_b_url, "Model B")]:
                try:
                    async with session.get(f"{url}/health", timeout=aiohttp.ClientTimeout(total=5)) as resp:
                        if resp.status == 200:
                            data = await resp.json()
                            print(f"✅ {name}: {data}")
                        else:
                            print(f"⚠️  {name}: HTTP {resp.status}")
                except Exception as e:
                    print(f"❌ {name}: {e}")
                    return
        
        print("\n🚀 开始压测...")
        print("提示：同时在另一个终端运行 'watch -n 1 npu-smi info -i 0 -t usages' 观察 AICore 利用率")
        print()
        
        # 创建 stop event
        stop_event = asyncio.Event()
        
        # 启动工作协程
        async with aiohttp.ClientSession() as session:
            workers = [
                asyncio.create_task(self.worker(session, i, stop_event))
                for i in range(self.concurrency)
            ]
            
            # 运行指定时间
            await asyncio.sleep(self.duration)
            
            # 停止所有 worker
            stop_event.set()
            await asyncio.gather(*workers)
        
        print("\n✅ 压测完成，正在统计结果...")
        
        # 计算统计数据
        stats_a = self.calculate_stats("model_a")
        stats_b = self.calculate_stats("model_b")
        
        # 打印结果
        self.print_results(stats_a, stats_b)
    
    def print_results(self, stats_a: ModelStats, stats_b: ModelStats):
        """打印测试结果"""
        print("\n" + "=" * 80)
        print("测试结果")
        print("=" * 80)
        
        for stats in [stats_a, stats_b]:
            print(f"\n【{stats.model_id.upper()}】")
            print(f"  总请求数: {stats.total_requests}")
            print(f"  成功请求: {stats.successful_requests}")
            print(f"  失败请求: {stats.failed_requests}")
            print(f"  成功率: {stats.successful_requests / stats.total_requests * 100:.2f}%")
            print(f"\n  延迟统计 (秒):")
            print(f"    平均: {stats.avg_latency:.3f}")
            print(f"    P50:  {stats.p50_latency:.3f}")
            print(f"    P95:  {stats.p95_latency:.3f}")
            print(f"    P99:  {stats.p99_latency:.3f}")
            print(f"    最小: {stats.min_latency:.3f}")
            print(f"    最大: {stats.max_latency:.3f}")
            print(f"\n  吞吐量: {stats.throughput:.2f} req/s")
            print(f"  平均 Token 生成速度: {stats.avg_tokens_per_sec:.2f} tokens/s")
        
        # 对比分析
        print("\n" + "=" * 80)
        print("对比分析")
        print("=" * 80)
        latency_diff = (stats_b.avg_latency - stats_a.avg_latency) / stats_a.avg_latency * 100
        throughput_diff = (stats_b.throughput - stats_a.throughput) / stats_a.throughput * 100
        
        print(f"\nModel B 相对 Model A:")
        print(f"  延迟差异: {latency_diff:+.2f}%")
        print(f"  吞吐差异: {throughput_diff:+.2f}%")
        
        if abs(latency_diff) < 10 and abs(throughput_diff) < 10:
            print("\n✅ 两个模型性能基本持平，资源隔离效果良好！")
        else:
            print("\n⚠️  两个模型性能存在差异，可能需要调整 Cube Core 分配")
        
        print("=" * 80)
        
        # 保存详细结果到 JSON
        results = {
            "config": {
                "model_a_url": self.model_a_url,
                "model_b_url": self.model_b_url,
                "concurrency": self.concurrency,
                "duration": self.duration,
            },
            "model_a": asdict(stats_a),
            "model_b": asdict(stats_b),
            "comparison": {
                "latency_diff_percent": latency_diff,
                "throughput_diff_percent": throughput_diff,
            }
        }
        
        output_file = "benchmark_results.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\n📊 详细结果已保存到: {output_file}")


async def main():
    parser = argparse.ArgumentParser(
        description="双模型在线推理服务压测客户端",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model-a-url",
        type=str,
        default="http://localhost:8000",
        help="模型 A 的服务 URL",
    )
    parser.add_argument(
        "--model-b-url",
        type=str,
        default="http://localhost:8001",
        help="模型 B 的服务 URL",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=10,
        help="并发请求数",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=60,
        help="压测持续时间（秒）",
    )
    
    args = parser.parse_args()
    
    benchmark = DualModelBenchmark(
        model_a_url=args.model_a_url,
        model_b_url=args.model_b_url,
        concurrency=args.concurrency,
        duration=args.duration,
    )
    
    await benchmark.run()


if __name__ == "__main__":
    asyncio.run(main())