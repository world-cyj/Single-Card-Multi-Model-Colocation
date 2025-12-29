#!/usr/bin/env python3
"""
Python 版本的资源限制测试 - 模仿 force_resource_limit_test.cpp

功能：
1. 测试不同资源限制下的性能
2. 验证空分复用（两个进程并行运行）
3. 确保资源限制在正确的时机设置（ACL 初始化后、算子执行前）
"""

import os
import sys
import time
import argparse
import subprocess
from typing import Optional, Tuple
from pathlib import Path

# 设置必要的环境变量
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

try:
    import torch
    import torch_npu
    import acl.rt  # type: ignore
    ACL_AVAILABLE = True
except ImportError as e:
    print(f"ERROR: Failed to import required modules: {e}")
    print("Please ensure:")
    print("  1. CANN is properly installed")
    print("  2. torch_npu is available")
    sys.exit(1)

# 资源限制类型常量
ACL_RT_DEV_RES_CUBE_CORE = 0
ACL_RT_DEV_RES_VECTOR_CORE = 1

# 全局变量用于标识进程
process_name = "MAIN"


def log_print(message: str, *args, **kwargs):
    """打印日志，带进程名称"""
    print(f"[Process {process_name}] {message}", *args, **kwargs)


def init_acl(device_id: int = 0) -> bool:
    """
    初始化 ACL 环境
    
    Args:
        device_id: NPU 设备 ID
    
    Returns:
        成功返回 True，失败返回 False
    """
    try:
        # 设置设备（这会自动初始化 ACL）
        torch_npu.npu.set_device(device_id)
        
        # 确保设备已设置
        current_device = torch_npu.npu.current_device()
        if current_device != device_id:
            log_print(f"ERROR: Failed to set device to {device_id}, current device: {current_device}")
            return False
        
        log_print(f"ACL initialized, device set to {device_id}")
        return True
    except Exception as e:
        log_print(f"ERROR: ACL initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def set_resource_limit(device_id: int, enable_limit: bool, 
                       cube_limit: int = 10, vector_limit: int = 10) -> bool:
    """
    设置资源限制
    
    关键：必须在 aclrtSetDevice 之后、执行算子之前调用
    
    Args:
        device_id: NPU 设备 ID
        enable_limit: 是否启用资源限制
        cube_limit: Cube Core 数量限制
        vector_limit: Vector Core 数量限制
    
    Returns:
        成功返回 True，失败返回 False
    """
    log_print(f"=== Setting Resource Limit (Limit {'ENABLED' if enable_limit else 'DISABLED'}) ===")
    
    if not enable_limit:
        # 重置资源限制
        log_print("Resetting resource limits to default")
        try:
            ret = acl.rt.reset_device_res_limit(device_id)
            if ret == 0:
                log_print("Resource limits reset successfully")
                return True
            else:
                log_print(f"ERROR: Failed to reset resource limits, error_code={ret}")
                return False
        except Exception as e:
            log_print(f"ERROR: Exception when resetting resource limits: {e}")
            return False
    
    log_print(f"Setting resource limits - Cube Core: {cube_limit}, Vector Core: {vector_limit}")
    
    # 设置 Cube Core 资源限制
    if cube_limit > 0:
        try:
            ret = acl.rt.set_device_res_limit(device_id, ACL_RT_DEV_RES_CUBE_CORE, cube_limit)
            if ret != 0:
                log_print(f"ERROR: aclrtSetDeviceResLimit for CUBE_CORE failed, error_code={ret}")
                return False
            log_print(f"✅ Cube Core limit set to {cube_limit}")
        except Exception as e:
            log_print(f"ERROR: Exception when setting Cube Core limit: {e}")
            return False
    
    # 设置 Vector Core 资源限制
    if vector_limit > 0:
        try:
            ret = acl.rt.set_device_res_limit(device_id, ACL_RT_DEV_RES_VECTOR_CORE, vector_limit)
            if ret != 0:
                log_print(f"ERROR: aclrtSetDeviceResLimit for VECTOR_CORE failed, error_code={ret}")
                return False
            log_print(f"✅ Vector Core limit set to {vector_limit}")
        except Exception as e:
            log_print(f"ERROR: Exception when setting Vector Core limit: {e}")
            return False
    
    # 验证资源限制
    print_current_resource_limit(device_id)
    
    return True


def print_current_resource_limit(device_id: int):
    """打印当前资源限制"""
    try:
        # 获取 Cube Core 限制
        cube_result = acl.rt.get_device_res_limit(device_id, ACL_RT_DEV_RES_CUBE_CORE)
        if isinstance(cube_result, tuple) and len(cube_result) >= 2:
            cube_limit, cube_error = cube_result[0], cube_result[1]
            if cube_error == 0:
                log_print(f"Check current Cube limit: {cube_limit}")
            else:
                log_print(f"WARNING: Failed to get Cube limit, error_code={cube_error}")
        else:
            log_print(f"Check current Cube limit: {cube_result}")
        
        # 获取 Vector Core 限制
        vector_result = acl.rt.get_device_res_limit(device_id, ACL_RT_DEV_RES_VECTOR_CORE)
        if isinstance(vector_result, tuple) and len(vector_result) >= 2:
            vector_limit, vector_error = vector_result[0], vector_result[1]
            if vector_error == 0:
                log_print(f"Check current Vector limit: {vector_limit}")
            else:
                log_print(f"WARNING: Failed to get Vector limit, error_code={vector_error}")
        else:
            log_print(f"Check current Vector limit: {vector_result}")
    except Exception as e:
        log_print(f"WARNING: Exception when getting resource limits: {e}")


def high_load_matmul_test(device_id: int, iterations: int = 100) -> Tuple[bool, float]:
    """
    高负载矩阵乘法测试
    
    Args:
        device_id: NPU 设备 ID
        iterations: 迭代次数
    
    Returns:
        (成功标志, 平均时间(ms))
    """
    log_print(f"Starting high load MatMul test with {iterations} iterations...")
    
    try:
        # 创建大矩阵以产生高负载
        M = 8192
        device = torch.device(f"npu:{device_id}")
        
        # 创建随机矩阵
        a = torch.randn(M, M, dtype=torch.float16, device=device)
        b = torch.randn(M, M, dtype=torch.float16, device=device)
        
        # 预热
        _ = torch.matmul(a, b)
        torch_npu.npu.synchronize()
        
        # 记录开始时间
        start_time = time.time()
        
        # 执行多次矩阵乘法
        for i in range(iterations):
            c = torch.matmul(a, b)
            torch_npu.npu.synchronize()
            
            # 每10次迭代输出进度
            if (i + 1) % 10 == 0:
                log_print(f"Completed {i+1}/{iterations} iterations")
        
        # 记录结束时间
        end_time = time.time()
        duration_ms = (end_time - start_time) * 1000
        avg_time_ms = duration_ms / iterations
        
        log_print(f"High load test completed! Time taken: {duration_ms:.2f} ms")
        log_print(f"Average time per iteration: {avg_time_ms:.2f} ms")
        
        return True, avg_time_ms
    
    except Exception as e:
        log_print(f"ERROR: MatMul test failed: {e}")
        import traceback
        traceback.print_exc()
        return False, 0.0


def run_experiment(device_id: int, experiment_name: str, enable_limit: bool,
                   cube_limit: int = 10, vector_limit: int = 10, iterations: int = 100) -> Tuple[bool, float]:
    """
    运行单个实验
    
    关键：资源限制必须在 ACL 初始化后、算子执行前设置
    
    Args:
        device_id: NPU 设备 ID
        experiment_name: 实验名称
        enable_limit: 是否启用资源限制
        cube_limit: Cube Core 限制
        vector_limit: Vector Core 限制
        iterations: 迭代次数
    
    Returns:
        (成功标志, 平均时间(ms))
    """
    log_print(f"\n=== {experiment_name} ===")
    
    # 步骤1: 初始化 ACL（设置设备）
    if not init_acl(device_id):
        return False, 0.0
    
    # 步骤2: 设置资源限制（必须在算子执行之前）
    if not set_resource_limit(device_id, enable_limit, cube_limit, vector_limit):
        log_print("WARNING: Failed to set resource limit, continuing anyway...")
    
    # 步骤3: 执行高负载测试（此时资源限制已生效）
    success, avg_time = high_load_matmul_test(device_id, iterations)
    
    return success, avg_time


def run_baseline_test(device_id: int = 0, iterations: int = 100) -> Tuple[bool, float]:
    """基准测试 - 无资源限制"""
    log_print("=== Baseline Test Mode ===")
    return run_experiment(device_id, "Baseline Test (No Resource Limit)", 
                         False, 0, 0, iterations)


def run_single_limited_test(device_id: int = 0, cube_limit: int = 10, 
                           vector_limit: int = 10, iterations: int = 100) -> Tuple[bool, float]:
    """单进程资源限制测试"""
    log_print("=== Single Process Limited Test Mode ===")
    return run_experiment(device_id, f"Single Process Resource Test (Cube={cube_limit}, Vector={vector_limit})",
                         True, cube_limit, vector_limit, iterations)


def run_parallel_test(device_id: int = 0, cube_limit: int = 10, 
                     vector_limit: int = 20, iterations: int = 100) -> Tuple[bool, float]:
    """并行测试 - 用于验证空分复用"""
    log_print("=== Parallel Resource Sharing Test ===")
    log_print("This process will run with limited resources to test space division multiplexing")
    return run_experiment(device_id, "Parallel Test with Resource Limit",
                         True, cube_limit, vector_limit, iterations)


def main():
    """主函数"""
    global process_name
    
    parser = argparse.ArgumentParser(description="Python version of force_resource_limit_test")
    parser.add_argument("mode", type=str, nargs="?", default="baseline",
                       choices=["baseline", "single_limited", "single_limited_25", "single_limited_50", 
                               "single_limited_75", "parallel", "parallel_proc1", "parallel_proc2"],
                       help="Test mode")
    parser.add_argument("--device-id", type=int, default=0, help="NPU device ID")
    parser.add_argument("--iterations", type=int, default=100, help="Number of iterations")
    parser.add_argument("--cube-limit", type=int, default=10, help="Cube Core limit")
    parser.add_argument("--vector-limit", type=int, default=20, help="Vector Core limit")
    
    args = parser.parse_args()
    process_name = args.mode
    
    if not ACL_AVAILABLE:
        print("ERROR: ACL modules not available")
        sys.exit(1)
    
    success = False
    avg_time = 0.0
    
    if args.mode == "baseline":
        success, avg_time = run_baseline_test(args.device_id, args.iterations)
    
    elif args.mode == "single_limited":
        # 50% 资源限制
        success, avg_time = run_single_limited_test(args.device_id, 10, 10, args.iterations)
    
    elif args.mode == "single_limited_25":
        # 25% 资源限制（假设总共20个cube core）
        success, avg_time = run_single_limited_test(args.device_id, 5, 10, args.iterations)
    
    elif args.mode == "single_limited_50":
        # 50% 资源限制
        success, avg_time = run_single_limited_test(args.device_id, 10, 10, args.iterations)
    
    elif args.mode == "single_limited_75":
        # 75% 资源限制（假设总共20个cube core）
        success, avg_time = run_single_limited_test(args.device_id, 15, 10, args.iterations)
    
    elif args.mode in ["parallel", "parallel_proc1", "parallel_proc2"]:
        # 并行测试（各占50%资源）
        success, avg_time = run_parallel_test(args.device_id, args.cube_limit, args.vector_limit, args.iterations)
    
    else:
        print(f"ERROR: Unknown mode: {args.mode}")
        sys.exit(1)
    
    if success:
        print(f"\n✅ Test completed successfully!")
        print(f"Average time per iteration: {avg_time:.2f} ms")
        sys.exit(0)
    else:
        print(f"\n❌ Test failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()

