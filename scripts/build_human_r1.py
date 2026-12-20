import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "annotation" / "human_R1_edit_template.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "human_R1.jsonl"

REQUIRED_FIELDS = [
    "id", "original_id", "original_text",
    "edited_text", "edit_type",
    "edit_description", "review_status"
]

def fail(message):
    raise SystemExit(f"\n生成失败：{message}")

if not INPUT_FILE.exists():
    fail(f"找不到模板：{INPUT_FILE}")

# 兼容 Excel 保存的 UTF-8、GBK、UTF-16 编码
raw = INPUT_FILE.read_bytes()
csv_text = None

for encoding in ["utf-8-sig", "gbk", "utf-16"]:
    try:
        csv_text = raw.decode(encoding)
        print(f"CSV 编码：{encoding}")
        break
    except UnicodeDecodeError:
        continue

if csv_text is None:
    fail("无法识别 CSV 编码。")

reader = csv.DictReader(csv_text.splitlines())

missing = [x for x in REQUIRED_FIELDS if x not in (reader.fieldnames or [])]
if missing:
    fail(f"缺少字段：{missing}")

rows = list(reader)

if len(rows) != 30:
    fail(f"模板应有 30 条记录，实际为 {len(rows)} 条。")

seen = set()
records = []

for index, row in enumerate(rows, start=1):
    rid = (row.get("id") or "").strip()
    original_id = (row.get("original_id") or "").strip()
    original_text = (row.get("original_text") or "").strip()
    edited_text = (row.get("edited_text") or "").strip()
    edit_type = (row.get("edit_type") or "").strip()
    description = (row.get("edit_description") or "").strip()
    status = (row.get("review_status") or "").strip().lower()

    if not rid or not original_id:
        fail(f"第 {index} 条记录缺少 ID。")

    if rid != original_id:
        fail(f"{rid} 的 id 与 original_id 不一致，请检查原始编号。")

    if rid in seen:
        fail(f"发现重复 ID：{rid}")
    seen.add(rid)

    if not original_text or not edited_text:
        fail(f"{rid} 的原文或编辑后文本为空。")

    if not edit_type or not description:
        fail(f"{rid} 的编辑类型或编辑说明为空。")

    if status != "completed":
        fail(f"{rid} 尚未标记为 completed。")

    records.append({
        "id": rid,
        "original_id": original_id,
        "label": "human",
        "group": "human_manual_edit",
        "text": edited_text
    })

if OUTPUT_FILE.exists():
    fail(
        f"目标文件已经存在：{OUTPUT_FILE}。"
        "为防止覆盖旧数据，脚本已停止。请先检查现有文件。"
    )

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT_FILE.open("w", encoding="utf-8", newline="\n") as f:
    for record in records:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print("=" * 55)
print("Human R1 JSONL 生成成功")
print("=" * 55)
print(f"记录数量：{len(records)}")
print(f"输出文件：{OUTPUT_FILE}")
print("\n第一条记录：")
print(json.dumps(records[0], ensure_ascii=False, indent=2))
