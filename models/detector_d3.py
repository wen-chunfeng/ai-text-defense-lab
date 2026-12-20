import math
import torch
import torch.nn.functional as F

from transformers import AutoTokenizer, AutoModelForCausalLM


MODEL_ID = "uer/gpt2-chinese-cluecorpussmall"
MAX_LENGTH = 510


class D3Detector:
    def __init__(self, device=None):
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID,
            local_files_only=True
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            local_files_only=True
        ).to(self.device).eval()

    def predict(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("输入文本不能为空")

        # 先计算未截断 token 数量，用于记录截断情况。
        full_encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            truncation=False
        )

        original_token_count = len(full_encoding["input_ids"])

        # 实际计算限制长度，避免超长文本占用过多显存。
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=True,
            truncation=True,
            max_length=MAX_LENGTH
        )

        input_ids = encoded["input_ids"].to(self.device)

        attention_mask = encoded.get(
            "attention_mask",
            torch.ones_like(input_ids)
        ).to(self.device)

        if input_ids.shape[1] < 2:
            raise ValueError("有效 token 数量不足，无法计算 PPL")

        with torch.inference_mode():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            # Causal LM：位置 t 的 logits 预测位置 t+1 的 token。
            shift_logits = outputs.logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            shift_mask = attention_mask[:, 1:].contiguous()

            token_losses = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="none"
            ).view_as(shift_labels)

            valid_losses = token_losses[shift_mask.bool()]

            if valid_losses.numel() == 0:
                raise ValueError("没有可用于 PPL 计算的有效 token")

            mean_nll = valid_losses.mean().item()

        if not math.isfinite(mean_nll):
            raise ValueError("平均负对数似然不是有限数值")

        if mean_nll > 80:
            ppl = float("inf")
        else:
            ppl = float(math.exp(mean_nll))

        return {
            "D3_ppl": ppl,
            "D3_mean_nll": float(mean_nll),
            "D3_token_count": int(valid_losses.numel()),
            "D3_original_token_count": int(original_token_count),
            "D3_truncated": bool(original_token_count > MAX_LENGTH),
        }
