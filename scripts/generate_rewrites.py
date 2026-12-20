import sys
import json
import argparse
import time

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.rewrite_model import get_rewriter

def read_jsonl(path):

    records = []

    with path.open("r", encoding="utf-8-sig") as f:
        for line_number, line in enumerate(f, 1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"第 {line_number} 行 JSON 错误：{exc}"
                )

            records.append(record)

    return records

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="data/processed/ai_R1.jsonl",
    )

    parser.add_argument(
        "--strategy",
        choices=["M1", "M2", "M3"],
        required=True,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=30,
    )

    args = parser.parse_args()

    input_path = ROOT / args.input

    output_path = (
        ROOT
        / "results"
        / "rewrites"
        / f"{args.strategy.lower()}_results.jsonl"
    )

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    if output_path.exists():
        raise FileExistsError(
            f"输出文件已经存在，为防止覆盖：{output_path}"
        )

    records = read_jsonl(input_path)

    if args.limit > 0:
        records = records[:args.limit]

    rewriter = get_rewriter()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    success = 0
    failed = 0

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as output:

        for index, record in enumerate(records, 1):

            record_id = record.get("id", f"ROW-{index:06d}")

            text = (
                record.get("original_text")
                or record.get("text")
                or record.get("content")
                or ""
            )

            print(
                f"\n[{index}/{len(records)}] "
                f"ID={record_id}"
            )

            try:

                result = rewriter.rewrite(
                    text=text,
                    strategy=args.strategy,
                )

                result["id"] = record_id
                result["source"] = record.get("source")

                success += 1

            except Exception as exc:

                result = {
                    "id": record_id,
                    "original_text": text,
                    "strategy": args.strategy,
                    "status": "failed",
                    "error": str(exc),
                }

                failed += 1

                print("失败：", exc)

            output.write(
                json.dumps(
                    result,
                    ensure_ascii=False,
                )
                + "\n"
            )

            output.flush()

    print("\n" + "=" * 60)
    print("批量改写完成")
    print("总数：", len(records))
    print("成功：", success)
    print("失败：", failed)
    print("输出：", output_path)
    print("=" * 60)

if __name__ == "__main__":
    main()