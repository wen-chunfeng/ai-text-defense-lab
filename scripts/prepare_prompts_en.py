import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_FILE = ROOT / "data" / "raw" / "prompts_en.jsonl"

prompts = [
    ("P001", "The future of artificial intelligence is"),
    ("P002", "Climate change is affecting"),
    ("P003", "Education plays an important role in"),
    ("P004", "Modern transportation systems"),
    ("P005", "The development of renewable energy"),
    ("P006", "Social media has changed the way people"),
    ("P007", "The importance of cybersecurity in modern society"),
    ("P008", "Technology has transformed the healthcare industry"),
    ("P009", "Online learning provides students with"),
    ("P010", "The relationship between economic growth and environmental protection"),
    ("P011", "Artificial intelligence can help businesses"),
    ("P012", "The advantages and disadvantages of remote work"),
    ("P013", "Urbanization has created several challenges for"),
    ("P014", "Scientific research contributes to"),
    ("P015", "The role of government in protecting personal data"),
    ("P016", "Renewable energy sources such as solar and wind power"),
    ("P017", "The development of autonomous vehicles may"),
    ("P018", "Reading books can improve"),
    ("P019", "International cooperation is important for addressing"),
    ("P020", "The use of big data in decision-making")
]

if OUTPUT_FILE.exists():
    raise FileExistsError(
        f"文件已经存在，为避免覆盖：{OUTPUT_FILE}"
    )

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT_FILE.open("w", encoding="utf-8", newline="\n") as f:
    for prompt_id, prompt in prompts:
        record = {
            "id": prompt_id,
            "prompt": prompt
        }
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print("=" * 50)
print("英文提示词文件创建成功")
print("=" * 50)
print(f"提示词数量：{len(prompts)}")
print(f"输出文件：{OUTPUT_FILE}")
