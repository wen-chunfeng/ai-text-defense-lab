from pathlib import Path
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

from huggingface_hub import snapshot_download

print("=" * 60)
print("Qwen 本地模型加载测试")
print("=" * 60)

model_path = snapshot_download(
    repo_id="Qwen/Qwen2.5-1.5B-Instruct",
    local_files_only=True
)

print("模型路径：", model_path)

print("\n1. 加载 Tokenizer")

tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    local_files_only=True,
    trust_remote_code=False
)

print("Tokenizer 加载成功")

print("\n2. 加载模型")

device = "cuda" if torch.cuda.is_available() else "cpu"

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    local_files_only=True,
    torch_dtype="auto",
    low_cpu_mem_usage=True
)

model.to(device)
model.eval()

print("模型加载成功")
print("运行设备：", device)

print("\n3. 中文生成测试")

messages = [
    {
        "role": "system",
        "content": "你是一名中文文本编辑助手。"
    },
    {
        "role": "user",
        "content": "请自然地改写这句话，保持原意：人工智能技术正在改变人们获取信息的方式。"
    }
]

prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer(
    prompt,
    return_tensors="pt"
).to(device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

new_tokens = outputs[0][inputs["input_ids"].shape[1]:]

result = tokenizer.decode(
    new_tokens,
    skip_special_tokens=True
)

print("\n生成结果：")
print(result)

print("\n" + "=" * 60)
print("Qwen 模型测试完成")
print("=" * 60)
