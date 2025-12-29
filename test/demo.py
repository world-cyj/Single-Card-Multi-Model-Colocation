# from vllm import LLM, SamplingParams

# prompts = [
#     "Hello, my name is",
#     "The future of AI is",
# ]
# sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

# llm = LLM(
#     model="/vllm-workspace/models/Qwen3-0.6B",  # 本地路径
#     dtype="float16",
#     max_model_len=2048,
#     gpu_memory_utilization=0.8,
#     trust_remote_code=True,
# )

# outputs = llm.generate(prompts, sampling_params)
# for out in outputs:
#     print(f"Prompt: {out.prompt!r}, Generated: {out.outputs[0].text!r}")
from vllm import LLM, SamplingParams

FIXED_PROMPT = "The future of AI is"
N = 100                       # 想跑多少轮
sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=32)

llm = LLM(
    model="/vllm-workspace/models/Qwen3-0.6B",
    dtype="float16",
    max_model_len=1024,
    gpu_memory_utilization=0.4,
    trust_remote_code=True,
)

for i in range(1, N + 1):
    outputs = llm.generate([FIXED_PROMPT], sampling_params)
    text = outputs[0].outputs[0].text.strip()
    print(f"{i:03d}\t{text}")