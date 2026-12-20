import json
import csv
import random
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "raw" / "hc3_chinese.jsonl"
OUTPUT_FILE = ROOT / "data" / "annotation" / "r3_edit_template.csv"

MIN_LENGTH = 100
SAMPLE_COUNT = 30
RANDOM_SEED = 20261219

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"找不到 HC3 文件：{INPUT_FILE}")

if OUTPUT_FILE.exists():
    raise FileExistsError(
        f"模板已经存在，为避免覆盖人工编辑内容，停止运行：{OUTPUT_FILE}"
    )

candidates = []
invalid_lines = 0
short_records = 0

with INPUT_FILE.open("r", encoding="utf-8") as f:
    for line_number, line in enumerate(f, start=1):
        line = line.strip()
        if not line:
            continue

        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            invalid_lines += 1
            continue

        answers = record.get("chatgpt_answers", [])

        if not isinstance(answers, list):
            continue

        selected_answer = None
        selected_index = None

        # 固定选择第一条长度不少于 100 字符的非空 AI 回答
        for index, answer in enumerate(answers):
            if not isinstance(answer, str):
                continue

            answer = answer.strip()

            if len(answer) >= MIN_LENGTH:
                selected_answer = answer
                selected_index = index
                break

        if selected_answer is None:
            short_records += 1
            continue

        candidates.append({
            "original_id": f"HC3-{line_number:06d}",
            "source": str(record.get("source", "")),
            "question": str(record.get("question", "")).strip(),
            "original_text": selected_answer,
            "answer_index": selected_index,
            "line_number": line_number
        })

if len(candidates) < SAMPLE_COUNT:
    raise RuntimeError(
        f"符合条件的记录只有 {len(candidates)} 条，不足 {SAMPLE_COUNT} 条。"
    )

# 固定随机种子，确保每次抽样结果一致
rng = random.Random(RANDOM_SEED)
selected = rng.sample(candidates, SAMPLE_COUNT)
selected.sort(key=lambda x: x["line_number"])

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

fieldnames = [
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
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()

    for i, item in enumerate(selected, start=1):
        writer.writerow({
            "id": f"R3-{i:04d}",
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
print("R3 人工编辑模板生成成功")
print("=" * 55)
print(f"HC3 原始记录数（按文件行数统计）：{sum(1 for _ in INPUT_FILE.open('r', encoding='utf-8'))}")
print(f"有效候选记录数：{len(candidates)}")
print(f"无效 JSON 行数：{invalid_lines}")
print(f"没有合格 AI 回答的记录数：{short_records}")
print(f"抽取样本数：{len(selected)}")
print(f"随机种子：{RANDOM_SEED}")
print(f"模板文件：{OUTPUT_FILE}")

print("\n样本来源分布：")
for source, count in Counter(x["source"] for x in selected).most_common():
    print(f"  {source or '(未标记)'}: {count}")

print("\n前 5 条样本编号：")
for item in selected[:5]:
    print(f"  {item['original_id']} -> {item['source']}")

print("\n请打开 CSV，填写 edited_text、edit_type、edit_description。")
