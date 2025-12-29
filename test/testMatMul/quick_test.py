#!/usr/bin/env python3
"""
快速测试脚本 - 验证资源限制设置是否正确
"""

import os
import sys
import time

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

try:
    import torch
    import torch_npu
    import acl.rt
except ImportError as e:
    print(f"ERROR: {e}")
    sys.exit(1)

# 资源限制类型
ACL_RT_DEV_RES_CUBE_CORE = 0
ACL_RT_DEV_RES_VECTOR_CORE = 1

def test_resource_limit():
    """测试资源限制设置"""
    device_id = 0
    
    print("=" * 60)
    print("资源限制设置测试")
    print("=" * 60)
    
    # 步骤1: 初始化 ACL（设置设备）
    print("\n[1/4] 初始化 ACL...")
    torch_npu.npu.set_device(device_id)
    print(f"✅ 设备已设置: {device_id}")
    
    # 步骤2: 设置资源限制（必须在算子执行之前）
    print("\n[2/4] 设置资源限制...")
    cube_limit = 10  # 50% (假设总共20个)
    vector_limit = 20  # 50% (假设总共40个)
    
    ret1 = acl.rt.set_device_res_limit(device_id, ACL_RT_DEV_RES_CUBE_CORE, cube_limit)
    ret2 = acl.rt.set_device_res_limit(device_id, ACL_RT_DEV_RES_VECTOR_CORE, vector_limit)
    
    if ret1 == 0 and ret2 == 0:
        print(f"✅ Cube Core 限制设置成功: {cube_limit}")
        print(f"✅ Vector Core 限制设置成功: {vector_limit}")
    else:
        print(f"❌ 设置失败: cube_ret={ret1}, vector_ret={ret2}")
        return False
    
    # 步骤3: 验证资源限制
    print("\n[3/4] 验证资源限制...")
    cube_result = acl.rt.get_device_res_limit(device_id, ACL_RT_DEV_RES_CUBE_CORE)
    vector_result = acl.rt.get_device_res_limit(device_id, ACL_RT_DEV_RES_VECTOR_CORE)
    
    if isinstance(cube_result, tuple):
        cube_value, cube_error = cube_result[0], cube_result[1]
        if cube_error == 0:
            print(f"✅ Cube Core 限制验证: {cube_value}")
        else:
            print(f"⚠️  Cube Core 限制验证失败: error_code={cube_error}")
    else:
        print(f"✅ Cube Core 限制验证: {cube_result}")
    
    if isinstance(vector_result, tuple):
        vector_value, vector_error = vector_result[0], vector_result[1]
        if vector_error == 0:
            print(f"✅ Vector Core 限制验证: {vector_value}")
        else:
            print(f"⚠️  Vector Core 限制验证失败: error_code={vector_error}")
    else:
        print(f"✅ Vector Core 限制验证: {vector_result}")
    
    # 步骤4: 执行算子测试（验证资源限制是否生效）
    print("\n[4/4] 执行算子测试...")
    try:
        M = 4096
        device = torch.device(f"npu:{device_id}")
        
        a = torch.randn(M, M, dtype=torch.float16, device=device)
        b = torch.randn(M, M, dtype=torch.float16, device=device)
        
        print("执行矩阵乘法...")
        start_time = time.time()
        c = torch.matmul(a, b)
        torch_npu.npu.synchronize()
        elapsed = (time.time() - start_time) * 1000
        
        print(f"✅ 矩阵乘法完成，耗时: {elapsed:.2f} ms")
        print(f"   矩阵大小: {M}x{M}")
        
        # 检查 npu-smi 输出（提示用户）
        print("\n" + "=" * 60)
        print("提示：请在另一个终端运行以下命令查看 AI Core 使用率：")
        print(f"  npu-smi info -i {device_id} -t usages")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"❌ 算子测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_resource_limit()
    sys.exit(0 if success else 1)

