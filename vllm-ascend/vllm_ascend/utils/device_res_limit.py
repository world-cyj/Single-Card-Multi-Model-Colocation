# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Device Resource Limit utilities for Ascend NPU.

This module provides utilities to set device resource limits using ACL runtime API.
"""

from enum import IntEnum
from typing import Optional

from vllm.logger import logger

try:
    import acl.rt  # type: ignore
except ImportError:
    acl = None
    logger.warning("acl.rt module not available, device resource limit will be disabled")


class ACLRTDevResLimitType(IntEnum):
    """
    Device resource limit type enumeration.

    These values correspond to aclrtDevResLimitType in ACL runtime API.
    """

    ACL_RT_DEV_RES_CUBE_CORE = 0
    # TODO: 补充其他类型枚举值，参考 CANN/ACL 文档
    ACL_RT_DEV_RES_VECTOR_CORE = 1
    # ACL_RT_DEV_RES_LIMIT_TYPE_MEMORY = 2


def set_device_res_limit(device_id: int, res_limit_type: int, value: int) -> bool:
    """
    Set device resource limit for the specified device.

    Should be called after aclrtSetDevice and before executing operators.
    """
    if acl is None:
        logger.warning("acl.rt module not available, skipping device resource limit setting")
        return False

    try:
        ret = acl.rt.set_device_res_limit(device_id, res_limit_type, value)
        if ret == 0:
            logger.info(
                "Successfully set device resource limit: "
                f"device_id={device_id}, type={res_limit_type}, value={value}"
            )
            return True
        logger.error(
            "Failed to set device resource limit: "
            f"device_id={device_id}, type={res_limit_type}, value={value}, error_code={ret}"
        )
        return False
    except Exception as e:  # pragma: no cover - defensive logging
        logger.error(
            "Exception when setting device resource limit: "
            f"device_id={device_id}, type={res_limit_type}, value={value}, error={e}"
        )
        return False


def get_device_res_limit(device_id: int, res_limit_type: int) -> Optional[int]:
    """
    Get device resource limit for the specified device.
    
    Returns:
        The resource limit value if successful, None otherwise.
        Note: ACL API returns a tuple (value, error_code), this function
        extracts the value and checks error_code.
    """
    if acl is None:
        logger.warning("acl.rt module not available, cannot get device resource limit")
        return None

    try:
        ret = acl.rt.get_device_res_limit(device_id, res_limit_type)
        # ACL API returns a tuple (value, error_code)
        if isinstance(ret, tuple) and len(ret) >= 2:
            value, error_code = ret[0], ret[1]
            if error_code == 0:
                logger.debug(
                    "Device resource limit: "
                    f"device_id={device_id}, type={res_limit_type}, value={value}"
                )
                return value
            else:
                logger.warning(
                    "Failed to get device resource limit: "
                    f"device_id={device_id}, type={res_limit_type}, error_code={error_code}"
                )
                return None
        else:
            # Fallback for unexpected return format
            logger.warning(
                f"Unexpected return format from get_device_res_limit: {ret} "
                f"(expected tuple, got {type(ret)})"
            )
            return None
    except Exception as e:  # pragma: no cover - defensive logging
        logger.warning(
            "Exception when getting device resource limit: "
            f"device_id={device_id}, type={res_limit_type}, error={e}"
        )
        return None

