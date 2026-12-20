import csv
import json
import shutil
import io
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "annotation" / "r3_edit_template.csv"
JSONL_FILE = ROOT / "data" / "processed" / "ai_R3.jsonl"
LOG_FILE = ROOT / "data" / "annotation" / "manual_edit_log.csv"

# 修改成你实际使用的编辑者标识
EDITOR = "student"

REQUIRED_FIELDS = [
    "id",
    "original_id",
    "original_text",
    "edited_text",
    "edit_type",
    "edit_description",
    "review_status"
]

def fail(message):
    raise SystemExit(f"\n生成失败：{message}")

if not INPUT_FILE.exists():
    fail(f"找不到人工编辑模板：{INPUT_FILE}")

# 自动识别 CSV 编码
raw_bytes = INPUT_FILE.read_bytes()

csv_text = None
used_encoding = None

for encoding in ["utf-8-sig", "gbk", "utf-16"]:
    try:
        csv_text = raw_bytes.decode(encoding)
        used_encoding = encoding
        break
    except UnicodeDecodeError:
        continue

if csv_text is None:
    fail("无法识别 CSV 编码，请使用 Excel 另存为 CSV UTF-8。")

print(f"CSV 编码识别成功：{used_encoding}")

# 读取人工编辑模板
reader = csv.DictReader(io.StringIO(csv_text))

if not reader.fieldnames:
    fail("CSV 没有表头。")

missing = [x for x in REQUIRED_FIELDS if x not in reader.fieldnames]
if missing:
    fail(f"CSV 缺少必要字段：{missing}")

rows = list(reader)

# 检查数据完整性
seen_ids = set()
seen_original_ids = set()

for i, row in enumerate(rows, start=1):
    rid = (row.get("id") or "").strip()
    original_id = (row.get("original_id") or "").strip()
    original_text = (row.get("original_text") or "").strip()
    edited_text = (row.get("edited_text") or "").strip()
    edit_type = (row.get("edit_type") or "").strip()
    description = (row.get("edit_description") or "").strip()
    status = (row.get("review_status") or "").strip().lower()

    if not rid:
        fail(f"第 {i} 条记录缺少 id。")

    if rid in seen_ids:
        fail(f"id 重复：{rid}")
    seen_ids.add(rid)

    if not original_id:
        fail(f"{rid} 缺少 original_id。")

    if original_id in seen_original_ids:
        fail(f"original_id 重复：{original_id}")
    seen_original_ids.add(original_id)

    if not original_text:
        fail(f"{rid} 的 original_text 为空。")

    if not edited_text:
        fail(f"{rid} 的 edited_text 为空，请先完成人工编辑。")

    if not edit_type:
        fail(f"{rid} 的 edit_type 为空。")

    if not description:
        fail(f"{rid} 的 edit_description 为空。")

    if status != "completed":
        fail(f"{rid} 的 review_status 是 {status!r}，请改为 completed。")

# 生成正式 JSONL
jsonl_records = []

for row in rows:
    jsonl_records.append({
        "id": row["id"].strip(),
        "original_id": row["original_id"].strip(),
        "label": "ai",
        "group": "R3_manual_edit",
        "text": row["edited_text"].strip()
    })

JSONL_FILE.parent.mkdir(parents=True, exist_ok=True)

# 已有 JSONL 时不覆盖，避免误删旧实验结果
if JSONL_FILE.exists():
    fail(
        f"{JSONL_FILE} 已存在。为避免覆盖，请先检查并备份旧文件，"
        "再决定是否重新生成。"
    )

with JSONL_FILE.open("w", encoding="utf-8", newline="\n") as f:
    for record in jsonl_records:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

# 生成正式人工编辑日志
log_records = []

for row in rows:
    log_records.append({
        "id": row["id"].strip(),
        "original_id": row["original_id"].strip(),
        "editor": EDITOR,
        "edit_type": row["edit_type"].strip(),
        "edit_description": row["edit_description"].strip(),
        "review_status": "completed"
    })

LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

# 如果已有日志，先备份，绝不直接丢弃旧内容
if LOG_FILE.exists():
    backup = LOG_FILE.with_name(
        f"manual_edit_log_backup_{datetime.now():%Y%m%d_%H%M%S}.csv"
    )
    shutil.copy2(LOG_FILE, backup)
    print(f"原有日志已备份：{backup}")

with LOG_FILE.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "id",
            "original_id",
            "editor",
            "edit_type",
            "edit_description",
            "review_status"
        ]
    )
    writer.writeheader()
    writer.writerows(log_records)

print("=" * 55)
print("R3 正式数据文件生成成功")
print("=" * 55)
print(f"人工编辑记录数：{len(rows)}")
print(f"JSONL 记录数：{len(jsonl_records)}")
print(f"JSONL 文件：{JSONL_FILE}")
print(f"编辑日志：{LOG_FILE}")
print("\nJSONL 第一条记录预览：")
print(json.dumps(jsonl_records[0], ensure_ascii=False, indent=2))
