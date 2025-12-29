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

"""Utils package for vllm-ascend."""

# Import and re-export all symbols from the parent utils.py module for backward compatibility
# This ensures `from vllm_ascend.utils import ...` still works
import os
import sys
import importlib.util

# Load the parent utils.py file module using a unique module name
_utils_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'utils.py')
if os.path.exists(_utils_file):
    # Use a unique module name to avoid conflicts
    _module_name = f'vllm_ascend._utils_module_{id(_utils_file)}'
    if _module_name not in sys.modules:
        _spec = importlib.util.spec_from_file_location(_module_name, _utils_file)
        if _spec and _spec.loader:
            _utils_module = importlib.util.module_from_spec(_spec)
            sys.modules[_module_name] = _utils_module
            _spec.loader.exec_module(_utils_module)
            # Re-export all public symbols from utils.py
            for _name in dir(_utils_module):
                if not _name.startswith('_'):
                    globals()[_name] = getattr(_utils_module, _name)
    else:
        # Module already loaded, just re-export
        _utils_module = sys.modules[_module_name]
        for _name in dir(_utils_module):
            if not _name.startswith('_'):
                globals()[_name] = getattr(_utils_module, _name)

# Export device_res_limit submodule functions
from .device_res_limit import (  # noqa: F401
    set_device_res_limit,
    get_device_res_limit,
    ACLRTDevResLimitType,
)

