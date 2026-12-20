import sys
import json

from pathlib import Path

import streamlit as st
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.rewrite_model import get_rewriter


st.set_page_config(
    page_title="AI文本自然化改写平台",
    page_icon="✍️",
    layout="wide",
)

st.title("AI 文本自然化改写与分析平台")

st.caption(
    "基于 Qwen2.5-1.5B-Instruct 的中文文本编辑工具"
)

st.warning(
    "改写结果需要人工核验。系统不会保证事实、语义和信息完整性自动无误。"
)


@st.cache_resource
def load_rewriter():
    return get_rewriter()


tab_rewrite, tab_batch, tab_about = st.tabs([
    "文本自然化改写",
    "批量改写",
    "使用说明",
])


with tab_rewrite:

    st.subheader("单文本改写")

    original_text = st.text_area(
        "输入需要编辑的文本",
        height=260,
        placeholder="请在这里输入中文文本……",
    )

    strategy = st.selectbox(
        "选择改写策略",
        options=["M1", "M2", "M3"],
        format_func=lambda x: {
            "M1": "M1 - 轻度自然化",
            "M2": "M2 - 结构优化",
            "M3": "M3 - 深度润色",
        }[x],
    )

    if st.button(
        "开始改写",
        type="primary",
        use_container_width=True,
    ):

        if not original_text.strip():
            st.error("请先输入文本。")

        else:

            try:

                with st.spinner("正在加载模型并生成文本……"):

                    rewriter = load_rewriter()

                    result = rewriter.rewrite(
                        original_text,
                        strategy=strategy,
                    )

                st.success("改写完成")

                left, right = st.columns(2)

                with left:
                    st.markdown("#### 原始文本")
                    st.text_area(
                        "原文",
                        value=result["original_text"],
                        height=300,
                        disabled=True,
                        key="original_output",
                    )

                with right:
                    st.markdown("#### 改写结果")
                    st.text_area(
                        "改写文本",
                        value=result["rewritten_text"],
                        height=300,
                        key="rewritten_output",
                    )

                st.markdown("#### 本次改写信息")

                info = pd.DataFrame([{
                    "策略": result["strategy"],
                    "模型": result["model"],
                    "设备": result["device"],
                    "耗时（秒）": result["elapsed_seconds"],
                    "原文字符数": result["input_chars"],
                    "改写字符数": result["output_chars"],
                }])

                st.dataframe(
                    info,
                    use_container_width=True,
                    hide_index=True,
                )

                st.download_button(
                    "下载本次改写结果",
                    data=json.dumps(
                        result,
                        ensure_ascii=False,
                        indent=2,
                    ),
                    file_name="rewrite_result.json",
                    mime="application/json",
                )

            except Exception as exc:

                st.error(f"改写失败：{exc}")


with tab_batch:

    st.subheader("批量改写")

    uploaded = st.file_uploader(
        "上传 JSONL 文件",
        type=["jsonl"],
    )

    batch_strategy = st.selectbox(
        "批量改写策略",
        options=["M1", "M2", "M3"],
        key="batch_strategy",
    )

    limit = st.number_input(
        "本次最多处理条数",
        min_value=1,
        max_value=1000,
        value=10,
    )

    if st.button("开始批量处理"):

        if uploaded is None:
            st.error("请先上传 JSONL 文件。")

        else:

            try:

                records = []

                for line_number, line in enumerate(
                    uploaded.getvalue().decode("utf-8-sig").splitlines(),
                    1,
                ):

                    if line.strip():
                        records.append(json.loads(line))

                records = records[:int(limit)]

                rewriter = load_rewriter()

                results = []

                progress = st.progress(0)

                for index, record in enumerate(records, 1):

                    text = (
                        record.get("original_text")
                        or record.get("text")
                        or ""
                    )

                    record_id = record.get(
                        "id",
                        f"ROW-{index:06d}",
                    )

                    try:

                        result = rewriter.rewrite(
                            text,
                            strategy=batch_strategy,
                        )

                        result["id"] = record_id

                    except Exception as exc:

                        result = {
                            "id": record_id,
                            "original_text": text,
                            "strategy": batch_strategy,
                            "status": "failed",
                            "error": str(exc),
                        }

                    results.append(result)

                    progress.progress(
                        index / max(len(records), 1)
                    )

                output = "\n".join(
                    json.dumps(
                        item,
                        ensure_ascii=False,
                    )
                    for item in results
                )

                st.success(
                    f"处理完成：{len(results)} 条"
                )

                st.download_button(
                    "下载批量改写结果",
                    data=output,
                    file_name="batch_rewrite.jsonl",
                    mime="application/json",
                )

            except Exception as exc:

                st.error(f"批量处理失败：{exc}")


with tab_about:

    st.subheader("使用说明")

    st.markdown("""
    ### M1：轻度自然化
    改善明显生硬、重复的表达。

    ### M2：结构优化
    调整句子结构和段落衔接。

    ### M3：深度润色
    综合改善表达、句式和可读性。

    ### 注意事项
    - 请检查改写后的事实和数据。
    - 原文不会被系统主动修改。
    - 模型生成结果不代表真实作者身份。
    - 改写质量需要结合人工评价。
    """)