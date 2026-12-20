
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

FILES = {
    "human": ROOT / "data/raw/human.jsonl",
    "ai": ROOT / "data/raw/ai.jsonl"
}

def read_jsonl(path):
    rows = []

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"{path.name} 第 {line_number} 行格式错误：{e}"
                )

    return rows

def main():
    data = {}

    for name, path in FILES.items():
        if not path.exists():
            raise FileNotFoundError(path)

        rows = read_jsonl(path)
        data[name] = rows

        ids = [x["id"] for x in rows]
        texts = [x["text"].strip() for x in rows]

        print(f"\n{name.upper()}")
        print("数量：", len(rows))
        print("唯一 ID：", len(set(ids)))
        print("空文本：", sum(not x for x in texts))
        print("最短长度：", min(map(len, texts)))
        print("最长长度：", max(map(len, texts)))

        assert len(ids) == len(set(ids))
        assert all(texts)

    human = {x["id"]: x for x in data["human"]}
    ai = {x["id"]: x for x in data["ai"]}

    assert set(human) == set(ai), "两组 ID 不一致"

    for sample_id in human:
        assert (
            human[sample_id]["question"]
            == ai[sample_id]["question"]
        ), f"问题不匹配：{sample_id}"

    print("\n配对检查通过")
    print("数据质量检查通过")

if __name__ == "__main__":
    main()