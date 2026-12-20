
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForCausalLM
)

ROOT = Path(__file__).resolve().parents[1]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODELS = {
    "D1": "Hello-SimpleAI/chatgpt-detector-roberta-chinese",
    "D2": "yuchuantian/AIGC_detector_zhv3",
    "D3": "uer/gpt2-chinese-cluecorpussmall"
}

class Classifier:
    def __init__(self, name):
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            name
        ).to(DEVICE).eval()

    def predict(self, text):
        enc = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=510
        ).to(DEVICE)

        with torch.inference_mode():
            logits = self.model(**enc).logits
            probs = torch.softmax(logits, dim=-1)[0]

        return probs.cpu().numpy()

class PerplexityDetector:
    def __init__(self, name):
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(
            name
        ).to(DEVICE).eval()

    def predict(self, text):
        enc = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=510
        ).to(DEVICE)

        with torch.inference_mode():
            out = self.model(
                **enc,
                labels=enc["input_ids"]
            )

        ppl = torch.exp(out.loss).item()
        return float(ppl)

def read_jsonl(path):
    rows = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    return rows

def run(input_path, output_path, detectors):
    input_path = Path(input_path)
    output_path = Path(output_path)

    rows = read_jsonl(input_path)

    models = {}

    for detector in detectors:
        if detector == "D1":
            models["D1"] = Classifier(MODELS["D1"])

        elif detector == "D2":
            models["D2"] = Classifier(MODELS["D2"])

        elif detector == "D3":
            models["D3"] = PerplexityDetector(MODELS["D3"])

        else:
            raise ValueError(f"未知检测器：{detector}")

    results = []

    for index, rec in enumerate(rows, 1):
        text = str(rec.get("text", "")).strip()

        result = {
            "id": rec.get("id"),
            "label": rec.get("label"),
            "group": rec.get("group"),
            "source": rec.get("source"),
            "generator": rec.get("generator"),
            "text_length": len(text),
            "error": ""
        }

        if not text:
            result["error"] = "empty_text"
            results.append(result)
            continue

        for name, model in models.items():
            try:
                if name == "D1":
                    probs = model.predict(text)
                    result["D1_human_prob"] = float(probs[0])
                    result["D1_ai_prob"] = float(probs[1])

                elif name == "D2":
                    probs = model.predict(text)
                    result["D2_class_0_prob"] = float(probs[0])
                    result["D2_class_1_prob"] = float(probs[1])

                elif name == "D3":
                    result["D3_ppl"] = model.predict(text)

            except Exception as e:
                result["error"] += f"{name}: {str(e)[:150]};"

        results.append(result)

        print(
            f"\r处理进度：{index}/{len(rows)}",
            end="",
            flush=True
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(results).to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n检测完成")
    print("输出：", output_path)
    print("成功：", sum(not x["error"] for x in results))
    print("失败：", sum(bool(x["error"]) for x in results))

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)

    parser.add_argument(
        "--detectors",
        default="D1,D2,D3"
    )

    args = parser.parse_args()

    detectors = [
        x.strip()
        for x in args.detectors.split(",")
        if x.strip()
    ]

    run(args.input, args.output, detectors)

if __name__ == "__main__":
    main()