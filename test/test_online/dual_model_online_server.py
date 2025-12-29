#!/usr/bin/env python3
"""
单卡双模型在线推理服务（基于 vLLM + FastAPI）
目标：在同一张 NPU 卡上部署两个模型实例，通过 Cube Core 限制实现资源隔离

架构：
- Model A: 占用 cube 0-9  (50% 资源)
- Model B: 占用 cube 10-19 (50% 资源)
- 两个独立的 FastAPI 端点提供在线推理服务
"""

import os
import sys
import asyncio
import argparse
from typing import Optional, List, Dict, Any
from dataclasses import dataclass
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import multiprocessing as mp

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_USE_MODELSCOPE", "True")

from vllm import LLM, SamplingParams  # type: ignore


# ============================================================================
# 请求/响应模型
# ============================================================================
class GenerateRequest(BaseModel):
    prompt: str
    temperature: float = 0.8
    top_p: float = 0.95
    max_tokens: int = 128
    stream: bool = False


class GenerateResponse(BaseModel):
    text: str
    model_id: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


# ============================================================================
# 模型实例配置
# ============================================================================
@dataclass
class ModelConfig:
    model_id: str
    model_path: str
    cube_limit: int
    gpu_memory_utilization: float
    max_model_len: int
    port: int


# ============================================================================
# 单个模型服务进程
# ============================================================================
def run_model_service(config: ModelConfig, ready_queue: mp.Queue):
    """在独立进程中运行一个模型服务"""
    
    # 构造 additional_config 启用 Cube Core 限制
    additional_config = {
        "device_res_limit_config": {
            "enabled": True,
            "type": 0,  # ACL_RT_DEV_RES_CUBE_CORE
            "value": config.cube_limit,
        }
    }
    
    print(f"\n[{config.model_id}] 正在初始化模型...")
    print(f"  模型路径: {config.model_path}")
    print(f"  Cube Core 限制: {config.cube_limit}")
    print(f"  GPU 内存利用率: {config.gpu_memory_utilization}")
    print(f"  最大模型长度: {config.max_model_len}")
    print(f"  服务端口: {config.port}")
    
    # 初始化 LLM
    llm = LLM(
        model=config.model_path,
        dtype="float16",
        max_model_len=config.max_model_len,
        gpu_memory_utilization=config.gpu_memory_utilization,
        trust_remote_code=True,
        additional_config=additional_config,
    )
    
    print(f"[{config.model_id}] ✅ 模型初始化成功，PID: {os.getpid()}")
    
    # 创建 FastAPI 应用
    app = FastAPI(title=f"vLLM Service - {config.model_id}")
    
    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "model_id": config.model_id,
            "cube_limit": config.cube_limit,
            "pid": os.getpid(),
        }
    
    @app.post("/generate", response_model=GenerateResponse)
    async def generate(request: GenerateRequest):
        try:
            sampling_params = SamplingParams(
                temperature=request.temperature,
                top_p=request.top_p,
                max_tokens=request.max_tokens,
            )
            
            outputs = llm.generate([request.prompt], sampling_params)
            output = outputs[0]
            
            return GenerateResponse(
                text=output.outputs[0].text,
                model_id=config.model_id,
                prompt_tokens=len(output.prompt_token_ids),
                completion_tokens=len(output.outputs[0].token_ids),
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.get("/")
    async def root():
        return {
            "service": f"vLLM {config.model_id}",
            "endpoints": {
                "health": "/health",
                "generate": "/generate (POST)",
            }
        }
    
    # 通知主进程模型已就绪
    ready_queue.put(config.model_id)
    
    # 启动服务
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=config.port,
        log_level="info",
    )


# ============================================================================
# 主控制器
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="单卡双模型在线推理服务",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    # 模型 A 配置
    parser.add_argument(
        "--model-a-path",
        type=str,
        required=True,
        help="模型 A 的路径",
    )
    parser.add_argument(
        "--model-a-cube-limit",
        type=int,
        default=10,
        help="模型 A 的 Cube Core 限制 (建议 10，约 50%)",
    )
    parser.add_argument(
        "--model-a-port",
        type=int,
        default=8000,
        help="模型 A 的服务端口",
    )
    
    # 模型 B 配置
    parser.add_argument(
        "--model-b-path",
        type=str,
        required=True,
        help="模型 B 的路径",
    )
    parser.add_argument(
        "--model-b-cube-limit",
        type=int,
        default=10,
        help="模型 B 的 Cube Core 限制 (建议 10，约 50%)",
    )
    parser.add_argument(
        "--model-b-port",
        type=int,
        default=8001,
        help="模型 B 的服务端口",
    )
    
    # 共享配置
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.4,
        help="每个模型的 GPU 内存利用率",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=512,
        help="最大模型长度",
    )
    
    args = parser.parse_args()
    
    # 创建模型配置
    model_a_config = ModelConfig(
        model_id="model_a",
        model_path=args.model_a_path,
        cube_limit=args.model_a_cube_limit,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        port=args.model_a_port,
    )
    
    model_b_config = ModelConfig(
        model_id="model_b",
        model_path=args.model_b_path,
        cube_limit=args.model_b_cube_limit,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        port=args.model_b_port,
    )
    
    print("=" * 80)
    print("单卡双模型在线推理服务")
    print("=" * 80)
    print(f"NPU 卡 ID: 0")
    print(f"\n模型 A:")
    print(f"  路径: {model_a_config.model_path}")
    print(f"  Cube 限制: {model_a_config.cube_limit} (约 {model_a_config.cube_limit * 5}%)")
    print(f"  服务端口: {model_a_config.port}")
    print(f"\n模型 B:")
    print(f"  路径: {model_b_config.model_path}")
    print(f"  Cube 限制: {model_b_config.cube_limit} (约 {model_b_config.cube_limit * 5}%)")
    print(f"  服务端口: {model_b_config.port}")
    print("=" * 80)
    print("\n🚀 启动模型服务进程...")
    
    # 创建就绪队列
    ready_queue = mp.Queue()
    
    # 启动两个模型服务进程
    ctx = mp.get_context("spawn")
    
    process_a = ctx.Process(
        target=run_model_service,
        args=(model_a_config, ready_queue),
        name="ModelA-Service",
    )
    
    process_b = ctx.Process(
        target=run_model_service,
        args=(model_b_config, ready_queue),
        name="ModelB-Service",
    )
    
    process_a.start()
    process_b.start()
    
    print(f"\n模型 A 进程已启动，PID: {process_a.pid}")
    print(f"模型 B 进程已启动，PID: {process_b.pid}")
    
    # 等待两个模型都就绪
    ready_models = []
    for _ in range(2):
        model_id = ready_queue.get(timeout=300)  # 5分钟超时
        ready_models.append(model_id)
        print(f"✅ {model_id} 已就绪")
    
    print("\n" + "=" * 80)
    print("🎉 所有模型服务已启动！")
    print("=" * 80)
    print(f"\n模型 A API: http://localhost:{model_a_config.port}")
    print(f"  - Health: http://localhost:{model_a_config.port}/health")
    print(f"  - Generate: http://localhost:{model_a_config.port}/generate")
    print(f"\n模型 B API: http://localhost:{model_b_config.port}")
    print(f"  - Health: http://localhost:{model_b_config.port}/health")
    print(f"  - Generate: http://localhost:{model_b_config.port}/generate")
    print("\n监控命令:")
    print("  watch -n 1 'npu-smi info -i 0 -t usages'")
    print("\n测试命令:")
    print(f"""  curl -X POST http://localhost:{model_a_config.port}/generate \\
    -H "Content-Type: application/json" \\
    -d '{{"prompt": "介绍一下大模型", "max_tokens": 100}}'""")
    print("=" * 80)
    
    # 等待子进程
    try:
        process_a.join()
        process_b.join()
    except KeyboardInterrupt:
        print("\n\n⚠️  收到中断信号，正在关闭服务...")
        process_a.terminate()
        process_b.terminate()
        process_a.join()
        process_b.join()
        print("✅ 服务已关闭")


if __name__ == "__main__":
    main()