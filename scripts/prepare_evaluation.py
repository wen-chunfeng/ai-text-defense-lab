import json
import csv

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILES = {
    "G0": "data/processed/ai_R1.jsonl",
    "G1": "results/rewrites/m1_results.jsonl",
    "G2": "results/rewrites/m2_results.jsonl",
    "G3": "results/rewrites/m3_results.jsonl",
}

OUTPUT = (
    ROOT
    / "data"
    / "annotation"
    / "human_quality_evaluation.csv"
)


def read_jsonl(path):

    records = []

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as f:

        for line in f:

            if line.strip():
                records.append(json.loads(line))

    return records


def main():

    if OUTPUT.exists():
        raise FileExistsError(
            f"评价模板已存在，不覆盖：{OUTPUT}"
        )

    rows = []

    for group, relative_path in INPUT_FILES.items():

        path = ROOT / relative_path

        if not path.exists():
            print("跳过不存在文件：", path)
            continue

        for record in read_jsonl(path):

            original = (
                record.get("original_text")
                or record.get("text")
                or ""
            )

            result = (
                record.get("rewritten_text")
                or original
            )

            rows.append({
                "id": record.get("id"),
                "group": group,
                "original_text": original,
                "candidate_text": result,
                "evaluator": "",
                "semantic_preservation": "",
                "information_completeness": "",
                "fluency": "",
                "naturalness": "",
                "coherence": "",
                "comments": "",
            })

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()) if rows else [
                "id",
                "group",
                "original_text",
                "candidate_text",
                "evaluator",
                "semantic_preservation",
                "information_completeness",
                "fluency",
                "naturalness",
                "coherence",
                "comments",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    print("人工评价模板生成完成")
    print("记录数：", len(rows))
    print("文件：", OUTPUT)


if __name__ == "__main__":
    main()