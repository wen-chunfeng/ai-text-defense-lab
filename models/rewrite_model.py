import time
import torch

from pathlib import Path
from functools import lru_cache
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoModelForCausalLM


MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

MAX_INPUT_CHARS = 6000

STRATEGIES = {
    "M1": {
        "name": "轻度自然化",
        "prompt": """
你是一名中文文本编辑助手。

请对下面的文本进行轻度自然化编辑。

要求：
1. 保持原文核心意思。
2. 不修改事实、数据和专业术语。
3. 修复明显生硬、不通顺的表达。
4. 减少不必要的重复。
5. 不随意扩写内容。
6. 尽可能保留原文结构和信息。

请只输出修改后的文本。
""",
    },
    "M2": {
        "name": "结构优化",
        "prompt": """
你是一名中文文本编辑助手。

请对下面的文本进行结构优化。

要求：
1. 保持原文核心观点和事实信息。
2. 优化句子之间的逻辑关系。
3. 调整不合理的句子结构。
4. 改善段落衔接。
5. 合并重复观点。
6. 不随意增加原文没有的信息。

请只输出修改后的文本。
""",
    },
    "M3": {
        "name": "深度润色",
        "prompt": """
你是一名中文文本编辑助手。

请对下面的文本进行深度语言润色。

要求：
1. 保留原文全部重要观点。
2. 保留关键数据和专业术语。
3. 改善语言流畅性和可读性。
4. 优化句式变化和段落节奏。
5. 减少不必要的套话和重复表达。
6. 不编造事实。
7. 不为了改变文字形式而牺牲原意。

请只输出修改后的文本。
""",
    },
}


class RewriteModel:

    def __init__(self):
        self.device = (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.tokenizer = None
        self.model = None

    def load(self):

        if self.model is not None:
            return

        model_path = snapshot_download(
            repo_id=MODEL_ID,
            local_files_only=True,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            torch_dtype="auto",
            low_cpu_mem_usage=True,
        )

        self.model.to(self.device)
        self.model.eval()

    def rewrite(
        self,
        text,
        strategy="M1",
        max_new_tokens=512,
        temperature=0.7,
        top_p=0.9,
    ):

        if not isinstance(text, str) or not text.strip():
            raise ValueError("输入文本不能为空")

        if len(text) > MAX_INPUT_CHARS:
            raise ValueError(
                f"输入文本过长，最多支持 {MAX_INPUT_CHARS} 个字符"
            )

        if strategy not in STRATEGIES:
            raise ValueError(
                "策略必须为 M1、M2 或 M3"
            )

        self.load()

        strategy_info = STRATEGIES[strategy]

        user_prompt = (
            strategy_info["prompt"]
            + "\n原文：\n"
            + text.strip()
        )

        messages = [
            {
                "role": "system",
                "content": "你是一名严谨的中文文本编辑助手。",
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
        ).to(self.device)

        start = time.perf_counter()

        with torch.inference_mode():

            generation_args = {
                "max_new_tokens": max_new_tokens,
                "pad_token_id": self.tokenizer.eos_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
            }

            if temperature > 0:
                generation_args.update({
                    "do_sample": True,
                    "temperature": temperature,
                    "top_p": top_p,
                })
            else:
                generation_args["do_sample"] = False

            outputs = self.model.generate(
                **inputs,
                **generation_args,
            )

        elapsed = time.perf_counter() - start

        generated_tokens = outputs[
            0,
            inputs["input_ids"].shape[1]:
        ]

        rewritten_text = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
        ).strip()

        if not rewritten_text:
            raise RuntimeError("模型生成结果为空")

        return {
            "original_text": text,
            "rewritten_text": rewritten_text,
            "strategy": strategy,
            "strategy_name": strategy_info["name"],
            "model": MODEL_ID,
            "device": self.device,
            "elapsed_seconds": round(elapsed, 3),
            "input_chars": len(text),
            "output_chars": len(rewritten_text),
            "status": "success",
        }


@lru_cache(maxsize=1)
def get_rewriter():
    return RewriteModel()