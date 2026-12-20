import torch
from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification


MODEL_ID = "yuchuantian/AIGC_detector_zhv3"
MAX_LENGTH = 510


class D2Detector:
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

    def predict(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("输入文本不能为空")

        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_LENGTH
        )

        encoded = {
            key: value.to(self.device)
            for key, value in encoded.items()
        }

        with torch.inference_mode():
            logits = self.model(**encoded).logits[0]
            probabilities = torch.softmax(logits, dim=-1).cpu().tolist()

        predicted_class = int(torch.argmax(logits).item())

        result = {
            "D2_predicted_class": predicted_class,
            "D2_predicted_label": self.id2label.get(
                predicted_class,
                f"CLASS_{predicted_class}"
            ),
        }

        for class_id, probability in enumerate(probabilities):
            result[f"D2_class_{class_id}_prob"] = float(probability)

        # 当前配置只有 LABEL_0 / LABEL_1，不解释其 Human/AI 语义。
        result["D2_label_mapping_verified"] = False

        return result
