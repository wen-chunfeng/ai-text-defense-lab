import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.rewrite_model import get_rewriter


def main():

    text = """
    人工智能技术的发展对现代社会产生了重要影响。
    它不仅改变了人们获取信息的方式，
    也对教育、医疗和工业生产等领域产生了深远影响。
    """

    rewriter = get_rewriter()

    for strategy in ["M1", "M2", "M3"]:

        print("\n" + "=" * 60)
        print("当前策略：", strategy)
        print("=" * 60)

        result = rewriter.rewrite(
            text=text,
            strategy=strategy,
        )

        print("原文：")
        print(result["original_text"])

        print("\n改写结果：")
        print(result["rewritten_text"])

        print("\n耗时：", result["elapsed_seconds"])
        print("状态：", result["status"])


if __name__ == "__main__":
    main()