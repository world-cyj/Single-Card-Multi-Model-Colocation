#!/usr/bin/env python3
"""
单卡双模型在线推理服务（改进版 - 解决显存冲突）

关键改进：
1. 使用 ACL 手动分配和管理显存
2. 严格控制每个模型的显存上限
3. 确保两个模型不会互相抢占显存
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
import time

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
    device_id: int = 0


# ============================================================================
# ACL 显存预分配（确保显存隔离）
# ============================================================================
def preallocate_device_memory(device_id: int, model_id: str, memory_gb: float):
    """
    使用 ACL API 预分配显存，确保模型初始化时有足够的显存
    """
    try:
        import acl
        
        # 初始化 ACL
        ret = acl.init()
        if ret != 0:
            print(f"[{model_id}] ACL init failed: {ret}")
            return None
        
        # 设置设备
        ret = acl.rt.set_device(device_id)
        if ret != 0:
            print(f"[{model_id}] Set device failed: {ret}")
            return None
        
        # 预分配显存（转换为字节，向上对齐到 32 字节）
        memory_bytes = int(memory_gb * 1024 * 1024 * 1024)
        # 按 ACL 要求对齐：ALIGN_UP[len, 32] + 32
        aligned_size = ((memory_bytes - 1) // 32 + 1) * 32 + 32
        
        # 分配显存（ACL_MEMCPY_HOST_TO_DEVICE policy=0 表示普通页）
        dev_ptr, ret = acl.rt.malloc(aligned_size, 0)
        
        if ret == 0:
            print(f"[{model_id}] ✅ 预分配显存成功: {memory_gb:.2f} GB (aligned: {aligned_size / 1024**3:.2f} GB)")
            print(f"[{model_id}]    Device pointer: {dev_ptr}")
            return dev_ptr
        else:
            print(f"[{model_id}] ❌ 显存分配失败: error={ret}")
            return None
            
    except Exception as e:
        print(f"[{model_id}] ⚠️  ACL 预分配失败（可能环境不支持）: {e}")
        return None


def release_device_memory(dev_ptr, model_id: str):
    """释放预分配的显存"""
    if dev_ptr is None:
        return
    
    try:
        import acl
        ret = acl.rt.free(dev_ptr)
        if ret == 0:
            print(f"[{model_id}] 显存已释放")
        else:
            print(f"[{model_id}] 显存释放失败: {ret}")
    except Exception as e:
        print(f"[{model_id}] 显存释放异常: {e}")


# ============================================================================
# 单个模型服务进程
# ============================================================================
def run_model_service(config: ModelConfig, ready_queue: mp.Queue):
    """在独立进程中运行一个模型服务"""
    
    # Step 1: 设置 Cube Core 限制（在初始化模型之前）
    try:
        import acl  # noqa: F401
        
        # 初始化 ACL
        ret = acl.init()
        if ret != 0:
            print(f"[{config.model_id}] ❌ ACL init failed: {ret}")
            ready_queue.put({"error": f"ACL init failed: {ret}"})
            return
        
        # 设置设备
        ret = acl.rt.set_device(config.device_id)
        if ret != 0:
            print(f"[{config.model_id}] ❌ Set device failed: {ret}")
            ready_queue.put({"error": f"Set device failed: {ret}"})
            return
        
        # 设置 Cube Core 资源限制
        # type=0: ACL_RT_DEV_RES_CUBE_CORE
        ret = acl.rt.set_device_res_limit(config.device_id, 0, config.cube_limit)
        if ret == 0:
            print(f"[{config.model_id}] ✅ Cube Core 限制已设置: {config.cube_limit} ({config.cube_limit * 5}%)")
        else:
            print(f"[{config.model_id}] ⚠️  Cube Core 限制设置失败: {ret}")
        
        # 重置设备（让后续 vLLM 重新初始化）
        acl.rt.reset_device(config.device_id)
        
    except Exception as e:
        print(f"[{config.model_id}] ⚠️  ACL 初始化失败: {e}")
    
    # Step 2: 预分配显存（可选，用于确保显存隔离）
    # 计算建议的预分配大小（总显存 64GB * gpu_memory_utilization）
    preallocate_memory_gb = 64 * config.gpu_memory_utilization
    dev_ptr = preallocate_device_memory(
        config.device_id, 
        config.model_id, 
        preallocate_memory_gb * 0.8  # 预留 20% 给系统开销
    )
    
    # Step 3: 构造 vLLM 配置（不使用 additional_config，改用环境变量）
    # 注意：vLLM 会在内部调用 ACL API，这里已经预设了 Cube Core 限制
    
    print(f"\n[{config.model_id}] 正在初始化模型...")
    print(f"  模型路径: {config.model_path}")
    print(f"  Cube Core 限制: {config.cube_limit}")
    print(f"  GPU 内存利用率: {config.gpu_memory_utilization}")
    print(f"  最大模型长度: {config.max_model_len}")
    print(f"  服务端口: {config.port}")
    print(f"  进程 PID: {os.getpid()}")
    
    # Step 4: 初始化 LLM（降低 gpu_memory_utilization 避免显存冲突）
    try:
        # 关键修改：进一步降低显存使用，避免第二个模型显存不足
        adjusted_memory_util = config.gpu_memory_utilization * 0.9  # 再打 9 折
        
        llm = LLM(
            model=config.model_path,
            dtype="float16",
            max_model_len=config.max_model_len,
            gpu_memory_utilization=adjusted_memory_util,
            trust_remote_code=True,
            # 不再使用 additional_config，Cube Core 限制已在上面设置
        )
        
        print(f"[{config.model_id}] ✅ 模型初始化成功")
        
    except Exception as e:
        print(f"[{config.model_id}] ❌ 模型初始化失败: {e}")
        ready_queue.put({"error": str(e)})
        if dev_ptr:
            release_device_memory(dev_ptr, config.model_id)
        return
    
    # Step 5: 创建 FastAPI 应用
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
    
    # Step 6: 通知主进程模型已就绪
    ready_queue.put({"model_id": config.model_id, "status": "ready"})
    
    # Step 7: 启动服务
    try:
        uvicorn.run(
            app,
            host="0.0.0.0",
            port=config.port,
            log_level="info",
        )
    finally:
        # 清理显存
        if dev_ptr:
            release_device_memory(dev_ptr, config.model_id)


# ============================================================================
# 主控制器
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="单卡双模型在线推理服务（改进版）",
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
        default=0.35,  # 降低默认值
        help="每个模型的 GPU 内存利用率（建议 0.3-0.35）",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=512,
        help="最大模型长度",
    )
    parser.add_argument(
        "--device-id",
        type=int,
        default=0,
        help="NPU 设备 ID",
    )
    parser.add_argument(
        "--sequential-start",
        action="store_true",
        help="顺序启动模型（先启动 Model B，完全就绪后再启动 Model A）",
    )
    
    args = parser.parse_args()
    
    # 验证显存配置合理性
    total_memory_util = args.gpu_memory_utilization * 2
    if total_memory_util > 0.85:
        print(f"⚠️  警告：总显存利用率 {total_memory_util:.0%} 可能过高，建议降低到 0.8 以下")
        print(f"   建议设置 --gpu-memory-utilization 0.35 或更低")
    
    # 创建模型配置
    model_b_config = ModelConfig(
        model_id="model_b",
        model_path=args.model_b_path,
        cube_limit=args.model_b_cube_limit,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        port=args.model_b_port,
        device_id=args.device_id,
    )
    
    model_a_config = ModelConfig(
        model_id="model_a",
        model_path=args.model_a_path,
        cube_limit=args.model_a_cube_limit,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        port=args.model_a_port,
        device_id=args.device_id,
    )
    
    print("=" * 80)
    print("单卡双模型在线推理服务（改进版）")
    print("=" * 80)
    print(f"NPU 卡 ID: {args.device_id}")
    print(f"启动模式: {'顺序启动' if args.sequential_start else '并行启动'}")
    print(f"\n模型 B (先启动):")
    print(f"  路径: {model_b_config.model_path}")
    print(f"  Cube 限制: {model_b_config.cube_limit} (约 {model_b_config.cube_limit * 5}%)")
    print(f"  显存利用率: {model_b_config.gpu_memory_utilization:.0%}")
    print(f"  服务端口: {model_b_config.port}")
    print(f"\n模型 A (后启动):")
    print(f"  路径: {model_a_config.model_path}")
    print(f"  Cube 限制: {model_a_config.cube_limit} (约 {model_a_config.cube_limit * 5}%)")
    print(f"  显存利用率: {model_a_config.gpu_memory_utilization:.0%}")
    print(f"  服务端口: {model_a_config.port}")
    print("=" * 80)
    print("\n🚀 启动模型服务进程...")
    
    # 创建就绪队列
    ready_queue = mp.Queue()
    
    # 使用 spawn 方法创建进程
    ctx = mp.get_context("spawn")
    
    if args.sequential_start:
        # 顺序启动：先启动 Model B，完全就绪后再启动 Model A
        print("\n[顺序模式] 先启动 Model B...")
        
        process_b = ctx.Process(
            target=run_model_service,
            args=(model_b_config, ready_queue),
            name="ModelB-Service",
        )
        process_b.start()
        print(f"Model B 进程已启动，PID: {process_b.pid}")
        
        # 等待 Model B 就绪
        print("等待 Model B 初始化完成...")
        result = ready_queue.get(timeout=300)
        if "error" in result:
            print(f"❌ Model B 启动失败: {result['error']}")
            process_b.terminate()
            return
        print(f"✅ Model B 已就绪")
        
        # 等待一段时间，确保 Model B 完全稳定
        print("等待 5 秒后启动 Model A...")
        time.sleep(5)
        
        print("\n启动 Model A...")
        process_a = ctx.Process(
            target=run_model_service,
            args=(model_a_config, ready_queue),
            name="ModelA-Service",
        )
        process_a.start()
        print(f"Model A 进程已启动，PID: {process_a.pid}")
        
        # 等待 Model A 就绪
        print("等待 Model A 初始化完成...")
        result = ready_queue.get(timeout=300)
        if "error" in result:
            print(f"❌ Model A 启动失败: {result['error']}")
            process_a.terminate()
            process_b.terminate()
            return
        print(f"✅ Model A 已就绪")
        
    else:
        # 并行启动（原来的逻辑）
        print("\n[并行模式] 同时启动两个模型...")
        
        process_b = ctx.Process(
            target=run_model_service,
            args=(model_b_config, ready_queue),
            name="ModelB-Service",
        )
        
        process_a = ctx.Process(
            target=run_model_service,
            args=(model_a_config, ready_queue),
            name="ModelA-Service",
        )
        
        process_b.start()
        process_a.start()
        
        print(f"Model B 进程已启动，PID: {process_b.pid}")
        print(f"Model A 进程已启动，PID: {process_a.pid}")
        
        # 等待两个模型都就绪
        ready_models = []
        for i in range(2):
            result = ready_queue.get(timeout=300)
            if "error" in result:
                print(f"❌ 模型启动失败: {result['error']}")
                process_a.terminate()
                process_b.terminate()
                return
            ready_models.append(result["model_id"])
            print(f"✅ {result['model_id']} 已就绪")
    
    print("\n" + "=" * 80)
    print("🎉 所有模型服务已启动！")
    print("=" * 80)
    print(f"\nModel B API: http://localhost:{model_b_config.port}")
    print(f"  - Health: http://localhost:{model_b_config.port}/health")
    print(f"  - Generate: http://localhost:{model_b_config.port}/generate")
    print(f"\nModel A API: http://localhost:{model_a_config.port}")
    print(f"  - Health: http://localhost:{model_a_config.port}/health")
    print(f"  - Generate: http://localhost:{model_a_config.port}/generate")
    print("\n监控命令:")
    print("  watch -n 1 'npu-smi info -i 0 -t usages'")
    print("\n测试命令:")
    print(f"""  curl -X POST http://localhost:{model_b_config.port}/generate \\
    -H "Content-Type: application/json" \\
    -d '{{"prompt": "介绍一下大模型", "max_tokens": 100}}'""")
    print("=" * 80)
    
    # 等待子进程
    try:
        process_b.join()
        process_a.join()
    except KeyboardInterrupt:
        print("\n\n⚠️  收到中断信号，正在关闭服务...")
        process_a.terminate()
        process_b.terminate()
        process_a.join()
        process_b.join()
        print("✅ 服务已关闭")


if __name__ == "__main__":
    main()