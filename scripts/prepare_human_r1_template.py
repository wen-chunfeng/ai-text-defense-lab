import json
import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "raw" / "hc3_chinese.jsonl"
OUTPUT_FILE = ROOT / "data" / "annotation" / "human_R1_edit_template.csv"

MIN_LENGTH = 100
SAMPLE_COUNT = 30
RANDOM_SEED = 20261220

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"找不到文件：{INPUT_FILE}")

if OUTPUT_FILE.exists():
    raise FileExistsError(
        f"模板已存在，为保护已有编辑内容，不覆盖：{OUTPUT_FILE}"
    )

candidates = []
invalid_lines = 0

with INPUT_FILE.open("r", encoding="utf-8") as f:
    for line_number, line in enumerate(f, start=1):
        if not line.strip():
            continue

        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            invalid_lines += 1
            continue

        answers = record.get("human_answers", [])

        if not isinstance(answers, list):
            continue

        selected_answer = None
        selected_index = None

        # 固定选择第一条不少于 100 字符的非空 Human 回答
        for index, answer in enumerate(answers):
            if isinstance(answer, str) and len(answer.strip()) >= MIN_LENGTH:
                selected_answer = answer.strip()
                selected_index = index
                break

        if selected_answer is None:
            continue

        hc3_id = f"HC3-{line_number:06d}"

        candidates.append({
            "id": hc3_id,
            "original_id": hc3_id,
            "source": str(record.get("source", "")),
            "question": str(record.get("question", "")).strip(),
            "original_text": selected_answer,
            "answer_index": selected_index,
            "line_number": line_number
        })

if len(candidates) < SAMPLE_COUNT:
    raise RuntimeError(
        f"合格 Human 回答只有 {len(candidates)} 条，不足 30 条。"
    )

rng = random.Random(RANDOM_SEED)
selected = rng.sample(candidates, SAMPLE_COUNT)
selected.sort(key=lambda x: x["line_number"])

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

fields = [
    "id",
    "original_id",
    "source",
    "question",
    "original_text",
    "edited_text",
    "answer_index",
    "edit_type",
    "edit_description",
    "review_status"
]

with OUTPUT_FILE.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for item in selected:
        writer.writerow({
            "id": item["id"],
            "original_id": item["original_id"],
            "source": item["source"],
            "question": item["question"],
            "original_text": item["original_text"],
            "edited_text": "",
            "answer_index": item["answer_index"],
            "edit_type": "",
            "edit_description": "",
            "review_status": "pending"
        })

print("=" * 55)
print("Human R1 人工编辑模板生成成功")
print("=" * 55)
print(f"有效 Human 候选记录数：{len(candidates)}")
print(f"无效 JSON 行数：{invalid_lines}")
print(f"抽取样本数：{len(selected)}")
print(f"随机种子：{RANDOM_SEED}")
print(f"模板文件：{OUTPUT_FILE}")
print("\n前 5 条样本：")
for item in selected[:5]:
    print(f"{item['id']} -> {item['source']}")
