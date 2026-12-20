import torch
from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification


MODEL_ID = "Hello-SimpleAI/chatgpt-detector-roberta-chinese"
MAX_LENGTH = 510


class D1Detector:
    def __init__(self, device=None):
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.config = AutoConfig.from_pretrained(
            MODEL_ID,
            local_files_only=True
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID,
            local_files_only=True
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_ID,
            local_files_only=True
        ).to(self.device).eval()

        self.id2label = {
            int(k): str(v)
            for k, v in self.config.id2label.items()
        }

        self.max_length = MAX_LENGTH

    def predict(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("输入文本不能为空")

        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length
        )

        encoded = {
            key: value.to(self.device)
            for key, value in encoded.items()
        }

        with torch.inference_mode():
            logits = self.model(**encoded).logits[0]
            probabilities = torch.softmax(logits, dim=-1).cpu().tolist()

        result = {
            "D1_predicted_class": int(
                torch.argmax(logits).item()
            )
        }

        for class_id, probability in enumerate(probabilities):
            result[f"D1_class_{class_id}_prob"] = float(probability)

        # 只有模型配置明确给出语义标签时才生成语义概率。
        normalized_labels = {
            class_id: label.strip().lower()
            for class_id, label in self.id2label.items()
        }

        human_ids = [
            class_id for class_id, label in normalized_labels.items()
            if label in ("human", "human-written")
        ]

        ai_ids = [
            class_id for class_id, label in normalized_labels.items()
            if label in ("chatgpt", "ai", "ai-generated", "generated")
        ]

        if len(human_ids) == 1 and len(ai_ids) == 1:
            result["D1_human_prob"] = float(
                probabilities[human_ids[0]]
            )
            result["D1_ai_prob"] = float(
                probabilities[ai_ids[0]]
            )
            result["D1_label_mapping_verified"] = True
        else:
            result["D1_label_mapping_verified"] = False

        return result
