
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data/raw/hc3_chinese.jsonl"
QUESTIONS = ROOT / "data/raw/questions.jsonl"
HUMAN = ROOT / "data/raw/human.jsonl"
AI = ROOT / "data/raw/ai.jsonl"

SEED = 42
SAMPLE_SIZE = 60
MIN_LENGTH = 100

def read_records():
    records = []

    with SOURCE.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    return records

def first_valid_answer(values):
    if not isinstance(values, list):
        return ""

    for value in values:
        if isinstance(value, str):
            value = value.strip()
            if len(value) >= MIN_LENGTH:
                return value

    return ""

def main():
    if not SOURCE.exists():
        raise FileNotFoundError(
            "请先运行 scripts/download_data.py"
        )

    random.seed(SEED)
    records = read_records()

    candidates = []
    seen = set()

    for item in records:
        question = str(item.get("question", "")).strip()

        human = first_valid_answer(
            item.get("human_answers", [])
        )

        ai = first_valid_answer(
            item.get("chatgpt_answers", [])
        )

        if not question or not human or not ai:
            continue

        if question in seen:
            continue

        seen.add(question)

        candidates.append({
            "question": question,
            "human_text": human,
            "ai_text": ai,
            "source": item.get("source", "unknown")
        })

    if len(candidates) < SAMPLE_SIZE:
        raise RuntimeError(
            f"有效配对数据只有 {len(candidates)} 条"
        )

    selected = random.sample(candidates, SAMPLE_SIZE)

    human_rows = []
    ai_rows = []
    question_rows = []

    for index, item in enumerate(selected):
        sample_id = f"HC3-{index + 1:04d}"

        common = {
            "id": sample_id,
            "question": item["question"],
            "source": item["source"]
        }

        human_rows.append({
            **common,
            "label": "human",
            "group": "R0",
            "text": item["human_text"]
        })

        ai_rows.append({
            **common,
            "label": "ai",
            "generator": "HC3-ChatGPT",
            "group": "R0",
            "text": item["ai_text"]
        })

        question_rows.append({
            "id": sample_id,
            "question": item["question"],
            "source": item["source"]
        })

    def write_jsonl(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(
                    json.dumps(row, ensure_ascii=False) + "\n"
                )

    write_jsonl(HUMAN, human_rows)
    write_jsonl(AI, ai_rows)
    write_jsonl(QUESTIONS, question_rows)

    print("数据构建完成")
    print("原始候选数量：", len(candidates))
    print("配对样本数量：", len(selected))
    print("Human 数量：", len(human_rows))
    print("AI 数量：", len(ai_rows))
    print("随机种子：", SEED)

if __name__ == "__main__":
    main()