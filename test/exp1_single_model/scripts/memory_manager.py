#!/usr/bin/env python3
"""
显存管理工具 - 使用 acl.rt.malloc/free 控制显存容量

基于华为 CANN ACL Runtime API:
- acl.rt.malloc(size, policy) - 申请显存
- acl.rt.free(dev_ptr) - 释放显存

参考文档:
https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1/API/appdevgapi/aclpythondevg_01_0110.html
"""

import logging
from typing import List, Optional

try:
    import acl.rt  # type: ignore
    ACL_AVAILABLE = True
except ImportError:
    ACL_AVAILABLE = False
    logging.warning("acl.rt module not available, memory management will be disabled")

# 内存分配策略常量（参考 aclrtMemMallocPolicy）
# 0: ACL_MEM_MALLOC_HUGE_FIRST - 优先使用大页内存
# 1: ACL_MEM_MALLOC_HUGE_ONLY - 仅使用大页内存
# 2: ACL_MEM_MALLOC_NORMAL_ONLY - 仅使用普通页内存
ACL_MEM_MALLOC_HUGE_FIRST = 0
ACL_MEM_MALLOC_HUGE_ONLY = 1
ACL_MEM_MALLOC_NORMAL_ONLY = 2


class MemoryManager:
    """显存管理器 - 用于申请和释放显存，控制显存容量"""
    
    def __init__(self, device_id: int = 0):
        """
        初始化显存管理器
        
        Args:
            device_id: NPU 设备 ID
        """
        self.device_id = device_id
        self.allocated_ptrs: List[int] = []  # 存储已分配的内存指针
        self.total_allocated_bytes = 0
        
        if not ACL_AVAILABLE:
            raise RuntimeError("acl.rt module is not available. Please ensure CANN is properly installed.")
    
    def allocate(self, size_bytes: int, policy: int = ACL_MEM_MALLOC_HUGE_FIRST) -> Optional[int]:
        """
        申请显存
        
        Args:
            size_bytes: 申请的内存大小（字节），必须 > 0
            policy: 内存分配策略，默认使用大页优先
        
        Returns:
            分配的内存指针地址，失败返回 None
        
        Note:
            - 内存首地址64字节对齐
            - 实际分配大小 = ALIGN_UP(size, 32) + 32 字节（大页内存除外）
        """
        if size_bytes <= 0:
            logging.error(f"Invalid memory size: {size_bytes} bytes (must be > 0)")
            return None
        
        try:
            dev_ptr, ret = acl.rt.malloc(size_bytes, policy)
            
            if ret != 0:
                logging.error(f"acl.rt.malloc failed: error_code={ret}, size={size_bytes} bytes")
                return None
            
            self.allocated_ptrs.append(dev_ptr)
            self.total_allocated_bytes += size_bytes
            
            logging.info(f"Allocated {size_bytes} bytes (policy={policy}), dev_ptr=0x{dev_ptr:x}, "
                        f"total_allocated={self.total_allocated_bytes / (1024**3):.2f} GB")
            
            return dev_ptr
        
        except Exception as e:
            logging.error(f"Exception during memory allocation: {e}")
            return None
    
    def free(self, dev_ptr: int) -> bool:
        """
        释放显存
        
        Args:
            dev_ptr: 要释放的内存指针地址
        
        Returns:
            成功返回 True，失败返回 False
        """
        if dev_ptr not in self.allocated_ptrs:
            logging.warning(f"Pointer 0x{dev_ptr:x} not found in allocated list")
            return False
        
        try:
            ret = acl.rt.free(dev_ptr)
            
            if ret != 0:
                logging.error(f"acl.rt.free failed: error_code={ret}, dev_ptr=0x{dev_ptr:x}")
                return False
            
            self.allocated_ptrs.remove(dev_ptr)
            logging.info(f"Freed memory at 0x{dev_ptr:x}")
            
            return True
        
        except Exception as e:
            logging.error(f"Exception during memory deallocation: {e}")
            return False
    
    def allocate_memory_chunks(self, chunk_size_bytes: int, num_chunks: int,
                               policy: int = ACL_MEM_MALLOC_HUGE_FIRST) -> List[int]:
        """
        申请多个内存块
        
        Args:
            chunk_size_bytes: 每个内存块的大小（字节）
            num_chunks: 内存块数量
            policy: 内存分配策略
        
        Returns:
            成功分配的内存指针列表
        """
        allocated = []
        
        for i in range(num_chunks):
            ptr = self.allocate(chunk_size_bytes, policy)
            if ptr is not None:
                allocated.append(ptr)
            else:
                logging.warning(f"Failed to allocate chunk {i+1}/{num_chunks}, "
                              f"size={chunk_size_bytes} bytes")
                # 如果分配失败，释放已分配的内存
                for p in allocated:
                    self.free(p)
                return []
        
        return allocated
    
    def free_all(self) -> int:
        """
        释放所有已分配的内存
        
        Returns:
            成功释放的内存块数量
        """
        count = 0
        ptrs_to_free = self.allocated_ptrs.copy()  # 复制列表，避免迭代时修改
        
        for ptr in ptrs_to_free:
            if self.free(ptr):
                count += 1
        
        self.total_allocated_bytes = 0
        logging.info(f"Freed all memory: {count} chunks")
        
        return count
    
    def get_stats(self) -> dict:
        """
        获取显存分配统计信息
        
        Returns:
            包含统计信息的字典
        """
        return {
            "device_id": self.device_id,
            "allocated_chunks": len(self.allocated_ptrs),
            "total_allocated_bytes": self.total_allocated_bytes,
            "total_allocated_gb": self.total_allocated_bytes / (1024 ** 3),
            "allocated_ptrs": [hex(ptr) for ptr in self.allocated_ptrs],
        }
    
    def __enter__(self):
        """上下文管理器入口"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口 - 自动释放所有内存"""
        self.free_all()


def allocate_memory_for_experiment(memory_gb: float, device_id: int = 0,
                                   chunk_size_gb: float = 1.0) -> Optional[MemoryManager]:
    """
    为实验分配指定大小的显存
    
    Args:
        memory_gb: 要分配的显存大小（GB）
        device_id: NPU 设备 ID
        chunk_size_gb: 每个内存块的大小（GB），默认 1GB
    
    Returns:
        MemoryManager 实例，失败返回 None
    
    Example:
        >>> manager = allocate_memory_for_experiment(2.0)  # 分配 2GB 显存
        >>> # ... 运行实验 ...
        >>> manager.free_all()  # 释放显存
    """
    if memory_gb <= 0:
        logging.warning(f"Invalid memory size: {memory_gb} GB (must be > 0)")
        return None
    
    manager = MemoryManager(device_id=device_id)
    
    chunk_size_bytes = int(chunk_size_gb * 1024 ** 3)
    num_chunks = int(memory_gb / chunk_size_gb)
    
    if num_chunks == 0:
        # 如果请求的内存小于 chunk_size，直接分配
        ptr = manager.allocate(int(memory_gb * 1024 ** 3))
        if ptr is None:
            return None
    else:
        # 分配多个内存块
        allocated = manager.allocate_memory_chunks(chunk_size_bytes, num_chunks)
        if not allocated:
            return None
        
        # 如果还有剩余内存，再分配一块
        remaining_bytes = int((memory_gb - num_chunks * chunk_size_gb) * 1024 ** 3)
        if remaining_bytes > 0:
            manager.allocate(remaining_bytes)
    
    return manager


if __name__ == "__main__":
    # 测试代码
    import sys
    
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    if not ACL_AVAILABLE:
        print("ERROR: acl.rt module not available")
        sys.exit(1)
    
    print("=" * 60)
    print("显存管理工具测试")
    print("=" * 60)
    
    # 测试1: 基本分配和释放
    print("\n[测试1] 基本分配和释放")
    manager = MemoryManager(device_id=0)
    
    ptr1 = manager.allocate(1024 * 1024)  # 1MB
    ptr2 = manager.allocate(2 * 1024 * 1024)  # 2MB
    
    print(f"分配统计: {manager.get_stats()}")
    
    manager.free(ptr1)
    manager.free(ptr2)
    
    # 测试2: 批量分配
    print("\n[测试2] 批量分配（1GB）")
    manager2 = allocate_memory_for_experiment(1.0, chunk_size_gb=0.5)
    if manager2:
        print(f"分配统计: {manager2.get_stats()}")
        manager2.free_all()
    
    # 测试3: 上下文管理器
    print("\n[测试3] 上下文管理器")
    with MemoryManager() as manager3:
        manager3.allocate(512 * 1024)  # 512KB
        print(f"分配统计: {manager3.get_stats()}")
    # 自动释放
    
    print("\n✅ 测试完成")

