import argparse
import csv
import gc
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.detector_d1 import D1Detector
from models.detector_d2 import D2Detector
from models.detector_d3 import D3Detector


DETECTORS = {
    "D1": D1Detector,
    "D2": D2Detector,
    "D3": D3Detector,
}


def read_jsonl(path):
    records = []

    with path.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"JSONL 第 {line_number} 行解析失败：{exc}"
                )

            if not isinstance(record, dict):
                raise ValueError(
                    f"JSONL 第 {line_number} 行不是 JSON 对象"
                )

            records.append(record)

    return records


def read_csv(path):
    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        return list(csv.DictReader(file))


def read_records(path):
    suffix = path.suffix.lower()

    if suffix == ".jsonl":
        return read_jsonl(path)

    if suffix == ".csv":
        return read_csv(path)

    raise ValueError("输入文件只支持 .jsonl 或 .csv")


def get_text(record):
    for key in ("text", "original_text", "content"):
        value = record.get(key)

        if value is not None and str(value).strip():
            return str(value).strip()

    return ""


def serialize_csv_value(value):
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)

    return value


def write_results(records, output_path):
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if output_path.suffix.lower() == ".jsonl":
        with output_path.open(
            "w",
            encoding="utf-8"
        ) as file:
            for record in records:
                file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

    elif output_path.suffix.lower() == ".csv":
        if not records:
            raise ValueError("没有检测结果，无法生成 CSV")

        fieldnames = []

        for record in records:
            for key in record:
                if key not in fieldnames:
                    fieldnames.append(key)

        with output_path.open(
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
                extrasaction="ignore"
            )

            writer.writeheader()

            for record in records:
                writer.writerow({
                    key: serialize_csv_value(value)
                    for key, value in record.items()
                })

    else:
        raise ValueError("输出文件只支持 .jsonl 或 .csv")


def run_detection(
    input_path,
    output_path,
    selected_models,
    limit=0
):
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.is_absolute():
        input_path = ROOT / input_path

    if not output_path.is_absolute():
        output_path = ROOT / output_path

    if not input_path.exists():
        raise FileNotFoundError(
            f"输入文件不存在：{input_path}"
        )

    if input_path.resolve() == output_path.resolve():
        raise ValueError("输入文件和输出文件不能是同一个文件")

    # 默认禁止覆盖任何已有结果。
    if output_path.exists():
        raise FileExistsError(
            f"输出文件已经存在，为保护旧结果，拒绝覆盖：{output_path}"
        )

    records = read_records(input_path)

    if limit > 0:
        records = records[:limit]

    results = []

    for index, record in enumerate(records, 1):
        result = dict(record)

        text = get_text(record)

        result["detection_text_length"] = len(text)
        result["detection_errors"] = ""

        if not text:
            result["detection_errors"] = "empty_text"

        results.append(result)

    print("=" * 65)
    print("批量文本检测")
    print("输入文件：", input_path)
    print("样本数量：", len(results))
    print("检测模型：", ", ".join(selected_models))
    print("运行设备：", "CUDA" if torch.cuda.is_available() else "CPU")
    print("=" * 65)

    # 一次只加载一个模型，完成后释放，减少显存占用。
    for detector_name in selected_models:
        print(f"\n正在加载 {detector_name} ...")

        detector = None

        try:
            detector = DETECTORS[detector_name]()

            success = 0
            failed = 0

            for index, result in enumerate(results, 1):
                text = get_text(result)

                if not text:
                    failed += 1
                    continue

                try:
                    prediction = detector.predict(text)
                    result.update(prediction)
                    success += 1

                except Exception as exc:
                    error_message = (
                        f"{detector_name}: {type(exc).__name__}: "
                        f"{str(exc)[:200]}"
                    )

                    if result["detection_errors"]:
                        result["detection_errors"] += " | "

                    result["detection_errors"] += error_message
                    failed += 1

                print(
                    f"\r{detector_name} 进度："
                    f"{index}/{len(results)}",
                    end="",
                    flush=True
                )

            print()
            print(
                f"{detector_name} 完成："
                f"成功 {success}，失败 {failed}"
            )

        except Exception as exc:
            error_message = (
                f"{detector_name}_LOAD_ERROR: "
                f"{type(exc).__name__}: {str(exc)[:200]}"
            )

            print("\n模型加载失败：", error_message)

            for result in results:
                if result["detection_errors"]:
                    result["detection_errors"] += " | "

                result["detection_errors"] += error_message

        finally:
            if detector is not None:
                del detector

            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    write_results(results, output_path)

    success_count = sum(
        not result["detection_errors"]
        for result in results
    )

    failed_count = len(results) - success_count

    print("\n" + "=" * 65)
    print("批量检测完成")
    print("总样本数：", len(results))
    print("全部检测成功：", success_count)
    print("存在错误：", failed_count)
    print("结果保存位置：", output_path)
    print("=" * 65)


def main():
    parser = argparse.ArgumentParser(
        description="D1、D2、D3 统一批量检测入口"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="输入 JSONL 或 CSV 文件"
    )

    parser.add_argument(
        "--output",
        required=True,
        help="输出 JSONL 或 CSV 文件"
    )

    parser.add_argument(
        "--models",
        nargs="+",
        choices=["D1", "D2", "D3"],
        default=["D1", "D2", "D3"],
        help="选择检测模型，例如 D1 D3"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="最多检测多少条，0 表示全部"
    )

    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit 不能小于 0")

    run_detection(
        input_path=args.input,
        output_path=args.output,
        selected_models=args.models,
        limit=args.limit
    )


if __name__ == "__main__":
    main()
