# 故障排查指南

## 错误：Repo id must be in the form 'repo_name' or 'namespace/repo_name'

### 问题描述

当使用本地模型路径时，可能出现以下错误：
```
Value error, Repo id must be in the form 'repo_name' or 'namespace/repo_name': '/path/to/model'
```

### 原因

vLLM 在初始化某些配置时，会验证模型路径是否符合 HuggingFace repo_id 格式。

### 解决方案

#### 方案1：使用 HuggingFace 模型 ID（推荐）

如果模型已经在 HuggingFace Hub 上，直接使用模型 ID：

```bash
python3 scripts/multi_instance_controller.py \
  --model Qwen/Qwen3-Embedding-0.6B \
  --num-instances 4 \
  --gpu-per-instance 0.2 \
  --memory-per-instance 0.15
```

vLLM 会自动从本地缓存加载（如果已下载），或从 Hub 下载。

#### 方案2：检查模型路径格式

确保模型路径指向正确的 HuggingFace 格式模型目录，包含：
- `config.json`
- `tokenizer.json` 或其他 tokenizer 文件
- 模型权重文件（`.safetensors` 或 `.bin`）

#### 方案3：使用符号链接（临时方案）

如果必须使用本地路径，可以尝试创建符号链接：

```bash
# 创建符合 HuggingFace 格式的符号链接
ln -s /vllm-workspace/models/Qwen3-Embedding-0.6B ~/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B
```

然后使用模型 ID：
```bash
--model Qwen/Qwen3-Embedding-0.6B
```

#### 方案4：修改环境变量

某些情况下，可以通过环境变量指定模型路径：

```bash
export HF_HOME=/vllm-workspace/models
export TRANSFORMERS_CACHE=/vllm-workspace/models
```

### 验证模型

检查模型是否正确配置：

```python
from transformers import AutoConfig
config = AutoConfig.from_pretrained("/path/to/model")
print(config)
```

### 相关文档

- [HuggingFace 模型缓存](https://huggingface.co/docs/transformers/installation#cache-setup)
- [vLLM 模型加载文档](https://docs.vllm.ai/en/latest/models/)

