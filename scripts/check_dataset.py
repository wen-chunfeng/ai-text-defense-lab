import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FILES = [
    "data/processed/ai_R1.jsonl",
    "data/processed/ai_R2.jsonl",
    "data/processed/ai_R3.jsonl",
    "data/processed/human_R1.jsonl",
]

for relative_path in FILES:
    path = ROOT / relative_path

    print("\n" + "=" * 60)
    print("检查文件：", relative_path)

    if not path.exists():
        print("文件不存在，跳过")
        continue

    total = 0
    invalid = 0
    empty = 0
    ids = set()
    duplicate_ids = 0

    with path.open("r", encoding="utf-8-sig") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue

            total += 1

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                invalid += 1
                print(f"JSON错误：第{line_number}行：{exc}")
                continue

            text = (
                record.get("original_text")
                or record.get("text")
                or record.get("content")
                or ""
            )

            if not str(text).strip():
                empty += 1

            record_id = record.get("id")

            if record_id is not None:
                if record_id in ids:
                    duplicate_ids += 1
                ids.add(record_id)

    print("记录数：", total)
    print("无效JSON：", invalid)
    print("空文本：", empty)
    print("重复ID：", duplicate_ids)