import json, random
from datasets import load_dataset

random.seed(42)
hc3 = load_dataset("Hello-SimpleAI/HC3-Chinese", split="train")
fields = ["finance", "open_qa", "wiki_csai", "medicine", "law"]
human = []
for f in fields:
    rows = [r for r in hc3 if r["source"] == f and len(r["human_answers"][0]) > 100]
    for r in random.sample(rows, min(12, len(rows))):
        human.append({"id": f"H-{f}-{len(human)}", "label": "human",
                      "source": f, "text": r["human_answers"][0]})
with open("data/raw/human.jsonl", "w", encoding="utf-8") as fp:
    for h in human:
        fp.write(json.dumps(h, ensure_ascii=False) + "\n")
print("human:", len(human))