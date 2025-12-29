# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-
# """
# msprof Profiling 数据采集脚本

# 用于采集 device_res_limit API 和相关关键算子的性能数据。

# 用法：
#   python3 profile_collector.py \
#     --application "python3 run_single_model.py --model /path/to/model --cube-core-limit 10" \
#     --output profiling/cube10 \
#     --enable-profiling
# """

# import argparse
# import os
# import subprocess
# import sys
# from pathlib import Path
# from typing import Optional


# def find_msprof() -> Optional[Path]:
#     """查找 msprof 可执行文件路径"""
#     # 常见的 msprof 路径
#     possible_paths = [
#         Path("/home/HwHiAiUser/Ascend/ascend-toolkit/latest/tools/profiler/bin/msprof"),
#         Path("/usr/local/Ascend/ascend-toolkit/latest/tools/profiler/bin/msprof"),
#         Path("/usr/local/Ascend/latest/tools/profiler/bin/msprof"),
#         Path("/var/Ascend/ascend-toolkit/latest/tools/profiler/bin/msprof"),
#         Path("msprof"),  # 如果在 PATH 中
#     ]
    
#     # 检查环境变量
#     if "ASCEND_TOOLKIT_HOME" in os.environ:
#         toolkit_home = Path(os.environ["ASCEND_TOOLKIT_HOME"])
#         possible_paths.insert(0, toolkit_home / "tools/profiler/bin/msprof")
    
#     for path in possible_paths:
#         if path.exists() and os.access(path, os.X_OK):
#             return path
    
#     # 尝试使用 which 查找
#     try:
#         result = subprocess.run(
#             ["which", "msprof"],
#             capture_output=True,
#             text=True,
#             check=False,
#         )
#         if result.returncode == 0 and result.stdout.strip():
#             found_path = Path(result.stdout.strip())
#             if found_path.exists():
#                 return found_path
#     except Exception:
#         pass
    
#     return None


# def parse_args():
#     parser = argparse.ArgumentParser(description="msprof Profiling 数据采集")
#     parser.add_argument("--application", type=str, required=True,
#                        help="AI 任务命令（需要加引号）")
#     parser.add_argument("--output", type=str, default="profiling",
#                        help="Profiling 数据输出目录")
#     parser.add_argument("--python-path", type=str, default=None,
#                        help="Python 解释器路径（默认使用 sys.executable）")
#     parser.add_argument("--environment", type=str, default=None,
#                        help="自定义环境变量，格式: KEY1=VALUE1;KEY2=VALUE2")
#     parser.add_argument("--storage-limit", type=str, default="1000MB",
#                        help="存储空间上限（默认 1000MB）")
#     parser.add_argument("--enable-profiling", action="store_true",
#                        help="启用 profiling（默认启用）")
#     parser.add_argument("--msprof-path", type=str, default=None,
#                        help="手动指定 msprof 路径（如果自动查找失败）")
#     return parser.parse_args()


# def build_msprof_command(args) -> list:
#     """构建 msprof 命令"""
#     # 查找 msprof
#     msprof_path = None
#     if args.msprof_path:
#         msprof_path = Path(args.msprof_path)
#         if not msprof_path.exists():
#             raise FileNotFoundError(f"指定的 msprof 路径不存在: {args.msprof_path}")
#     else:
#         msprof_path = find_msprof()
#         if not msprof_path:
#             raise FileNotFoundError(
#                 "无法找到 msprof 可执行文件。请:\n"
#                 "1. 确保已安装 CANN 工具包\n"
#                 "2. 使用 --msprof-path 参数手动指定路径\n"
#                 "3. 或将 msprof 添加到 PATH 环境变量"
#             )
    
#     print(f"? 找到 msprof: {msprof_path}")
    
#     # 构建命令
#     cmd = [str(msprof_path)]
    
#     # application 参数（必须）
#     cmd.extend(["--application", args.application])
    
#     # output 参数
#     output_path = Path(args.output)
#     output_path.mkdir(parents=True, exist_ok=True)
#     cmd.extend(["--output", str(output_path.absolute())])
    
#     # python-path 参数
#     if args.python_path:
#         cmd.extend(["--python-path", args.python_path])
#     elif sys.executable:
#         cmd.extend(["--python-path", sys.executable])
    
#     # environment 参数
#     if args.environment:
#         cmd.extend(["--environment", args.environment])
    
#     # storage-limit 参数
#     if args.storage_limit:
#         cmd.extend(["--storage-limit", args.storage_limit])
    
#     return cmd


# def main():
#     args = parse_args()
    
#     print("=" * 60)
#     print("msprof Profiling 数据采集")
#     print("=" * 60)
#     print(f"Application: {args.application}")
#     print(f"Output: {args.output}")
#     print("=" * 60)
    
#     try:
#         # 构建 msprof 命令
#         cmd = build_msprof_command(args)
        
#         print(f"\n执行命令:")
#         print(" ".join(cmd))
#         print("\n开始采集 Profiling 数据...")
#         print("=" * 60)
        
#         # 执行 msprof
#         result = subprocess.run(
#             cmd,
#             check=False,
#             text=True,
#         )
        
#         print("=" * 60)
#         if result.returncode == 0:
#             print(f"? Profiling 数据采集完成")
#             print(f"? 输出目录: {Path(args.output).absolute()}")
#             print("\n? 后续步骤:")
#             print("1. 使用 CANN Profiler 工具分析数据")
#             print("2. 查看关键算子的执行时间")
#             print("3. 分析 device_res_limit 对性能的影响")
#         else:
#             print(f"? Profiling 数据采集失败 (退出码: {result.returncode})")
#             print("请检查:")
#             print("1. msprof 路径是否正确")
#             print("2. application 命令是否可执行")
#             print("3. 是否有足够的权限和存储空间")
#             sys.exit(result.returncode)
            
#     except FileNotFoundError as e:
#         print(f"? 错误: {e}")
#         sys.exit(1)
#     except Exception as e:
#         print(f"? 执行失败: {e}")
#         import traceback
#         traceback.print_exc()
#         sys.exit(1)


# if __name__ == "__main__":
#     main()
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
msprof Profiling data collection script

Used to collect performance data for device_res_limit API and related key operators.

Usage:
  python3 profile_collector.py \
    --application "python3 run_single_model.py --model /path/to/model --cube-core-limit 10" \
    --output profiling/cube10 \
    --enable-profiling
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional


def find_msprof() -> Optional[Path]:
    """Find msprof executable path"""
    possible_paths = [
        Path("/home/HwHiAiUser/Ascend/ascend-toolkit/latest/tools/profiler/bin/msprof"),
        Path("/usr/local/Ascend/ascend-toolkit/latest/tools/profiler/bin/msprof"),
        Path("/usr/local/Ascend/latest/tools/profiler/bin/msprof"),
        Path("/var/Ascend/ascend-toolkit/latest/tools/profiler/bin/msprof"),
        Path("msprof"),
    ]
    
    if "ASCEND_TOOLKIT_HOME" in os.environ:
        toolkit_home = Path(os.environ["ASCEND_TOOLKIT_HOME"])
        possible_paths.insert(0, toolkit_home / "tools/profiler/bin/msprof")
    
    for path in possible_paths:
        if path.exists() and os.access(path, os.X_OK):
            return path
    
    try:
        result = subprocess.run(
            ["which", "msprof"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            found_path = Path(result.stdout.strip())
            if found_path.exists():
                return found_path
    except Exception:
        pass
    
    return None


def parse_args():
    parser = argparse.ArgumentParser(description="msprof Profiling data collection")
    parser.add_argument("--application", type=str, required=True,
                       help="AI task command (quote required)")
    parser.add_argument("--output", type=str, default="profiling",
                       help="Profiling data output directory")
    parser.add_argument("--python-path", type=str, default=None,
                       help="Python interpreter path (default: sys.executable)")
    parser.add_argument("--environment", type=str, default=None,
                       help="Custom environment variables, format: KEY1=VALUE1;KEY2=VALUE2")
    parser.add_argument("--storage-limit", type=str, default="1000MB",
                       help="Storage space limit (default: 1000MB)")
    parser.add_argument("--enable-profiling", action="store_true",
                       help="Enable profiling (enabled by default)")
    parser.add_argument("--msprof-path", type=str, default=None,
                       help="Manually specify msprof path (if auto-detection fails)")
    return parser.parse_args()


def build_msprof_command(args) -> list:
    """Build msprof command"""
    msprof_path = None
    if args.msprof_path:
        msprof_path = Path(args.msprof_path)
        if not msprof_path.exists():
            raise FileNotFoundError(f"Specified msprof path does not exist: {args.msprof_path}")
    else:
        msprof_path = find_msprof()
        if not msprof_path:
            raise FileNotFoundError(
                "Cannot find msprof executable. Please:\n"
                "1. Ensure CANN toolkit is installed\n"
                "2. Use --msprof-path to manually specify path\n"
                "3. Or add msprof to PATH environment variable"
            )
    
    print(f"Found msprof: {msprof_path}")
    
    cmd = [str(msprof_path)]
    cmd.extend(["--application", args.application])
    
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)
    cmd.extend(["--output", str(output_path.absolute())])
    
    if args.python_path:
        cmd.extend(["--python-path", args.python_path])
    elif sys.executable:
        cmd.extend(["--python-path", sys.executable])
    
    if args.environment:
        cmd.extend(["--environment", args.environment])
    
    if args.storage_limit:
        cmd.extend(["--storage-limit", args.storage_limit])
    
    return cmd


def main():
    args = parse_args()
    
    print("=" * 60)
    print("msprof Profiling Data Collection")
    print("=" * 60)
    print(f"Application: {args.application}")
    print(f"Output: {args.output}")
    print("=" * 60)
    
    try:
        cmd = build_msprof_command(args)
        
        print(f"\nExecuting command:")
        print(" ".join(cmd))
        print("\nStarting Profiling data collection...")
        print("=" * 60)
        
        result = subprocess.run(
            cmd,
            check=False,
            text=True,
        )
        
        print("=" * 60)
        if result.returncode == 0:
            print(f"Profiling data collection completed")
            print(f"Output directory: {Path(args.output).absolute()}")
            print("\nNext steps:")
            print("1. Use CANN Profiler tool to analyze data")
            print("2. Check key operator execution times")
            print("3. Analyze device_res_limit impact on performance")
        else:
            print(f"Profiling data collection failed (exit code: {result.returncode})")
            print("Please check:")
            print("1. Is msprof path correct?")
            print("2. Is application command executable?")
            print("3. Do you have sufficient permissions and storage space?")
            sys.exit(result.returncode)
            
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Execution failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()