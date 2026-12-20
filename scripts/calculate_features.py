import json
import re
import csv
import argparse

from pathlib import Path
from collections import Counter


ROOT = Path(__file__).resolve().parents[1]

CONNECTORS = [
    "首先",
    "其次",
    "最后",
    "此外",
    "因此",
    "然而",
    "同时",
    "总之",
    "综上所述",
    "值得注意的是",
]

PUNCTUATION = set(
    "，。！？；：、,.!?;:"
)


def split_sentences(text):

    parts = re.split(
        r"[。！？!?；;\n]+",
        text,
    )

    return [
        item.strip()
        for item in parts
        if item.strip()
    ]


def calculate_features(text):

    text = str(text or "").strip()

    sentences = split_sentences(text)

    paragraphs = [
        p.strip()
        for p in re.split(r"\n+", text)
        if p.strip()
    ]

    punctuation_count = sum(
        1 for char in text
        if char in PUNCTUATION
    )

    connector_count = sum(
        text.count(word)
        for word in CONNECTORS
    )

    return {
        "char_count": len(text),
        "sentence_count": len(sentences),
        "avg_sentence_length": (
            round(
                sum(map(len, sentences))
                / len(sentences),
                3,
            )
            if sentences else 0
        ),
        "paragraph_count": len(paragraphs),
        "punctuation_count": punctuation_count,
        "connector_count": connector_count,
        "connector_ratio": (
            round(connector_count / max(len(text), 1), 5)
        ),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True,
    )

    parser.add_argument(
        "--group",
        required=True,
    )

    args = parser.parse_args()

    input_path = ROOT / args.input

    output_path = (
        ROOT
        / "results"
        / "tables"
        / f"features_{args.group}.csv"
    )

    if output_path.exists():
        raise FileExistsError(
            f"输出已存在，不覆盖：{output_path}"
        )

    rows = []

    with input_path.open(
        "r",
        encoding="utf-8-sig",
    ) as f:

        for line_number, line in enumerate(f, 1):

            if not line.strip():
                continue

            record = json.loads(line)

            text = (
                record.get("rewritten_text")
                or record.get("original_text")
                or record.get("text")
                or ""
            )

            feature = calculate_features(text)

            feature["id"] = record.get(
                "id",
                f"ROW-{line_number:06d}",
            )

            feature["group"] = args.group

            rows.append(feature)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()) if rows else [
                "id",
                "group",
                "char_count",
                "sentence_count",
                "avg_sentence_length",
                "paragraph_count",
                "punctuation_count",
                "connector_count",
                "connector_ratio",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    print("分析完成")
    print("样本数：", len(rows))
    print("输出：", output_path)


if __name__ == "__main__":
    main()