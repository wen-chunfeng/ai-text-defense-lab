import json
from datasets import load_dataset

ds = load_dataset("Hello-SimpleAI/HC3-Chinese", split="train")
qs = list(dict.fromkeys(r["question"] for r in ds))[:60]
with open("data/raw/questions.jsonl", "w", encoding="utf-8") as fp:
    for q in qs:
        fp.write(json.dumps({"question": q}, ensure_ascii=False) + "\n")
print("questions:", len(qs))