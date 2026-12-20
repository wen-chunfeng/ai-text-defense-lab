
import urllib.request
from pathlib import Path

URL = (
    "https://huggingface.co/datasets/"
    "Hello-SimpleAI/HC3-Chinese/resolve/main/all.jsonl"
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "hc3_chinese.jsonl"

def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)

    if OUT.exists():
        print(f"数据文件已经存在：{OUT}")
        print("为避免覆盖，跳过下载。")
        return

    print("开始下载 HC3-Chinese...")
    print("下载地址：", URL)

    request = urllib.request.Request(
        URL,
        headers={"User-Agent": "AI-Text-Defense-Lab/1.0"}
    )

    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read()

    temp = OUT.with_suffix(".tmp")
    temp.write_bytes(data)

    if not data:
        temp.unlink(missing_ok=True)
        raise RuntimeError("下载文件为空")

    temp.replace(OUT)

    print("下载完成：", OUT)
    print("文件大小：", round(OUT.stat().st_size / 1024 / 1024, 2), "MB")

if __name__ == "__main__":
    main()