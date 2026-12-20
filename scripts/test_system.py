import sys
import json

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.rewrite_model import get_rewriter


def test_import():

    print("[测试 1] 模块导入")

    from models import rewrite_model

    assert rewrite_model is not None

    print("通过")


def test_empty_input():

    print("[测试 2] 空文本检查")

    rewriter = get_rewriter()

    try:
        rewriter.rewrite(
            "",
            strategy="M1",
        )

    except ValueError:
        print("通过")
        return

    raise AssertionError("空文本没有被拦截")


def test_invalid_strategy():

    print("[测试 3] 非法策略检查")

    rewriter = get_rewriter()

    try:
        rewriter.rewrite(
            "测试文本",
            strategy="M9",
        )

    except ValueError:
        print("通过")
        return

    raise AssertionError("非法策略没有被拦截")


def test_rewrite():

    print("[测试 4] 模型实际生成")

    rewriter = get_rewriter()

    result = rewriter.rewrite(
        "人工智能正在改变现代社会的信息获取方式。",
        strategy="M1",
    )

    assert result["status"] == "success"
    assert result["rewritten_text"].strip()

    print("生成结果：")
    print(result["rewritten_text"])

    print("通过")


def main():

    test_import()
    test_empty_input()
    test_invalid_strategy()
    test_rewrite()

    print("\n所有改写模块测试通过")


if __name__ == "__main__":
    main()