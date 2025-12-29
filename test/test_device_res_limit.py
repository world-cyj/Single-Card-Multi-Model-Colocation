#!/usr/bin/env python3
"""
测试 Device Resource Limit 功能
"""

import os

# 设置必要的环境变量
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["VLLM_USE_MODELSCOPE"] = "True"

from vllm import LLM, SamplingParams
import vllm_ascend.utils.device_res_limit as device_res_limit  # pyright: ignore[reportMissingImports]
def test_device_res_limit():
    """测试设备资源限制功能"""
    
    print("=" * 60)
    print("测试 Device Resource Limit 功能")
    print("=" * 60)
    
    # 配置设备资源限制
    # 注意：type 和 value 需要根据实际的 ACL 文档设置
    additional_config = {
        "device_res_limit_config": {
            "enabled": True,      # 启用资源限制
            "type": 0,            # 资源限制类型(cube core: ACL_RT_DEV_RES_CUBE_CORE=0, vector core: ACL_RT_DEV_RES_VECTOR_CORE=1)
            "value": 10          # 资源限制值(cube core: 1-20, vector core: 1-40)
        }
    }
    
    print("\n配置信息:")
    print(f"  enabled: {additional_config['device_res_limit_config']['enabled']}")
    print(f"  type: {additional_config['device_res_limit_config']['type']}")
    print(f"  value: {additional_config['device_res_limit_config']['value']}")
    
    print("\n正在初始化 LLM（会设置设备资源限制）...")
    
    try:
        llm = LLM(
            model="/vllm-workspace/models/Qwen3-4B",
            dtype="float16",
            max_model_len=512,  # 降低模型长度以减少内存占用
            gpu_memory_utilization=0.3,  # 降低显存利用率
            trust_remote_code=True,
            additional_config=additional_config
        )
        
        print("\n✅ LLM 初始化成功")
        print("\n" + "="*60)
        print("验证资源限制设置：")
        print("="*60)
        import torch_npu
        torch_npu.npu.set_device(0)  # 确保设备上下文正确
        value = device_res_limit.get_device_res_limit(device_id=0, res_limit_type=0)
        if value is not None:
            print(f"  主进程获取到的值: {value}")
            print(f"  说明: 这是主进程设备上下文的默认值（通常是 20），")
            print(f"        而不是 worker 进程中设置的 10。")
            print(f"  Worker 进程中的实际设置值需要通过日志验证。")
        else:
            print("  ⚠ 无法获取")
        # 执行简单的推理测试
        prompts = ["Hello, my name is"]
        sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=20)
        
        print("\n执行推理测试...")
        outputs = llm.generate(prompts, sampling_params)
        
        for output in outputs:
            print(f"\n生成结果:")
            print(f"  Prompt: {output.prompt!r}")
            print(f"  Generated: {output.outputs[0].text!r}")
        
        print("\n✅ 测试完成")
        
    except Exception as e:
        print(f"\n 测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_device_res_limit()


