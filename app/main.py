
import sys
import json
import math
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd
import torch
import matplotlib.pyplot as plt


# ============================================================
# 1. 项目路径与基础配置
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RESULT_DIR = ROOT / "results"
TABLE_DIR = RESULT_DIR / "tables"
FIGURE_DIR = RESULT_DIR / "figures"
DETECTION_DIR = RESULT_DIR / "detection"
REWRITE_DIR = RESULT_DIR / "rewrites"
ANNOTATION_DIR = DATA_DIR / "annotation"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


st.set_page_config(
    page_title="AI文本辅助分析平台",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. 页面样式
# ============================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 30px;
        font-weight: 700;
        color: #263B53;
        margin-bottom: 5px;
    }

    .sub-title {
        font-size: 14px;
        color: #788797;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 21px;
        font-weight: 650;
        color: #34495E;
        margin-top: 15px;
        margin-bottom: 12px;
    }

    .info-text {
        color: #788797;
        font-size: 13px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 3. 模型导入
# ============================================================

from models.detector_d1 import D1Detector
from models.detector_d2 import D2Detector
from models.detector_d3 import D3Detector
from models.rewrite_model import get_rewriter


# ============================================================
# 4. 模型加载缓存
# ============================================================

@st.cache_resource(show_spinner="正在加载 D1 检测模型...")
def load_d1():
    return D1Detector()


@st.cache_resource(show_spinner="正在加载 D2 检测模型...")
def load_d2():
    return D2Detector()


@st.cache_resource(show_spinner="正在加载 D3 检测模型...")
def load_d3():
    return D3Detector()


@st.cache_resource(show_spinner="正在加载 Qwen 改写模型...")
def load_rewriter():
    return get_rewriter()


# ============================================================
# 5. 通用文件读取函数
# ============================================================

def read_csv_safely(path):
    """
    尝试多种编码读取 CSV。
    不会修改原始文件。
    """

    encodings = [
        "utf-8-sig",
        "utf-8",
        "gb18030",
        "gbk"
    ]

    last_error = None

    for encoding in encodings:
        try:
            df = pd.read_csv(path, encoding=encoding)
            return df, encoding

        except UnicodeDecodeError as error:
            last_error = error

    raise RuntimeError(
        f"无法读取 CSV 文件：{path}\n{last_error}"
    )


def read_jsonl_safely(path):
    """
    逐行读取 JSONL，跳过无效 JSON 行并记录错误。
    """

    records = []
    errors = []

    with open(path, "r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError as error:
                errors.append({
                    "line": line_number,
                    "error": str(error)
                })

    return records, errors


def format_number(value, digits=4):
    if isinstance(value, (float, int)):
        if math.isfinite(float(value)):
            return round(float(value), digits)
        return str(value)

    return value


def save_json_download(data):
    return json.dumps(
        data,
        ensure_ascii=False,
        indent=2,
        default=str
    ).encode("utf-8")


# ============================================================
# 6. 首页
# ============================================================

def page_home():

    st.markdown(
        '<div class="main-title">AI 文本辅助分析平台</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">'
        'AI Text Analysis and Rewriting Platform'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        本平台整合中文 AI 文本检测、文本智能改写、
        实验结果分析和人工质量评价功能。
        """
    )

    st.divider()

    st.subheader("平台功能")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("检测模型", "3")
        st.caption("D1 / D2 / D3")

    with col2:
        st.metric("改写策略", "3")
        st.caption("M1 / M2 / M3")

    with col3:
        st.metric("人工评价记录", "150")
        st.caption("human_quality_evaluation.csv")

    st.divider()

    st.subheader("功能导航")

    col1, col2 = st.columns(2)

    with col1:
        st.info(
            "**AI 文本检测**\n\n"
            "使用 D1、D2、D3 对输入文本进行检测。"
        )

        st.success(
            "**文本智能改写**\n\n"
            "使用 Qwen 模型执行 M1、M2、M3 改写。"
        )

    with col2:
        st.warning(
            "**实验结果分析**\n\n"
            "查看检测实验、改写实验和人工评价结果。"
        )

        st.info(
            "**实验数据管理**\n\n"
            "查看现有数据集和实验结果文件。"
        )

    st.divider()

    st.subheader("运行环境")

    st.write({
        "Python": sys.version.split()[0],
        "PyTorch": torch.__version__,
        "CUDA": torch.cuda.is_available(),
        "项目路径": str(ROOT)
    })


# ============================================================
# 7. AI 文本检测页面
# ============================================================

def page_detection():

    st.title("AI 文本检测")

    st.write(
        "选择检测模型，输入文本后执行检测。"
        "不同模型的输出指标具有不同含义。"
    )

    text = st.text_area(
        "请输入待检测文本",
        height=220,
        placeholder="请在这里输入需要检测的中文文本..."
    )

    st.subheader("选择检测模型")

    col1, col2, col3 = st.columns(3)

    with col1:
        use_d1 = st.checkbox("D1 检测模型", value=True)

    with col2:
        use_d2 = st.checkbox("D2 检测模型", value=True)

    with col3:
        use_d3 = st.checkbox("D3 检测模型", value=True)

    if st.button("开始检测", type="primary"):

        if not text.strip():
            st.warning("请输入待检测文本。")
            return

        selected = []

        if use_d1:
            selected.append("D1")

        if use_d2:
            selected.append("D2")

        if use_d3:
            selected.append("D3")

        if not selected:
            st.warning("请至少选择一个检测模型。")
            return

        results = {}
        errors = {}

        progress = st.progress(0)

        for index, model_name in enumerate(selected):

            try:

                with st.spinner(f"正在执行 {model_name} 检测..."):

                    if model_name == "D1":
                        model = load_d1()
                        result = model.predict(text)

                    elif model_name == "D2":
                        model = load_d2()
                        result = model.predict(text)

                    else:
                        model = load_d3()
                        result = model.predict(text)

                    results[model_name] = result

            except Exception as error:

                errors[model_name] = (
                    f"{type(error).__name__}: {error}"
                )

            progress.progress((index + 1) / len(selected))

        st.session_state["last_detection"] = {
            "text": text,
            "results": results,
            "errors": errors,
            "time": datetime.now().isoformat()
        }

    detection = st.session_state.get("last_detection")

    if not detection:
        return

    st.divider()

    st.subheader("检测结果")

    results = detection["results"]
    errors = detection["errors"]

    if not results and errors:
        st.error("所有选中的模型均未成功执行。")

    if "D1" in results:

        result = results["D1"]

        st.markdown("### D1 检测结果")

        st.write(
            "预测类别：",
            result.get("D1_predicted_class")
        )

        if result.get("D1_label_mapping_verified"):

            st.write(
                "Human 概率：",
                format_number(result.get("D1_human_prob"))
            )

            st.write(
                "AI 概率：",
                format_number(result.get("D1_ai_prob"))
            )

        else:
            st.warning(
                "D1 当前类别映射未验证，"
                "以下仅展示模型原始类别概率。"
            )

        d1_probs = {
            key: value
            for key, value in result.items()
            if key.startswith("D1_class_")
            and key.endswith("_prob")
        }

        if d1_probs:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "类别": key,
                            "概率": value
                        }
                        for key, value in d1_probs.items()
                    ]
                ),
                use_container_width=True,
                hide_index=True
            )

    if "D2" in results:

        result = results["D2"]

        st.markdown("### D2 检测结果")

        st.write(
            "预测类别：",
            result.get("D2_predicted_class")
        )

        st.write(
            "模型标签：",
            result.get("D2_predicted_label")
        )

        st.warning(
            "D2 的 LABEL_0 / LABEL_1 尚未验证其 Human/AI 语义，"
            "因此不将其转换成 AI 或 Human 判断。"
        )

        d2_probs = {
            key: value
            for key, value in result.items()
            if key.startswith("D2_class_")
            and key.endswith("_prob")
        }

        if d2_probs:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "类别": key,
                            "概率": value
                        }
                        for key, value in d2_probs.items()
                    ]
                ),
                use_container_width=True,
                hide_index=True
            )

    if "D3" in results:

        result = results["D3"]

        st.markdown("### D3 检测结果")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "PPL",
                format_number(result.get("D3_ppl"), 3)
            )

        with col2:
            st.metric(
                "Mean NLL",
                format_number(result.get("D3_mean_nll"), 4)
            )

        with col3:
            st.metric(
                "有效 Token 数量",
                result.get("D3_token_count", 0)
            )

        st.write(
            "原始 Token 数量：",
            result.get("D3_original_token_count")
        )

        st.write(
            "是否截断：",
            result.get("D3_truncated")
        )

        st.info(
            "PPL 是语言模型困惑度指标，不是 AI 生成概率，"
            "不能单独作为 AI/Human 分类结论。"
        )

    if errors:

        st.divider()
        st.subheader("模型执行异常")

        for model_name, error in errors.items():
            st.error(f"{model_name}：{error}")

    if results:

        download_data = {
            "text": detection["text"],
            "results": results,
            "errors": errors,
            "time": detection["time"]
        }

        st.download_button(
            "下载检测结果 JSON",
            data=save_json_download(download_data),
            file_name="detection_result.json",
            mime="application/json"
        )


# ============================================================
# 8. 文本智能改写页面
# ============================================================

def page_rewriting():

    st.title("文本智能改写")

    st.write(
        "使用 Qwen2.5-1.5B-Instruct "
        "执行 M1、M2、M3 三种改写策略。"
    )

    strategy_options = {
        "M1 - 轻度自然化": "M1",
        "M2 - 结构优化": "M2",
        "M3 - 深度改写": "M3"
    }

    tab1, tab2 = st.tabs([
        "单文本改写",
        "批量改写"
    ])

    # --------------------------------------------------------
    # 单文本改写
    # --------------------------------------------------------

    with tab1:

        original_text = st.text_area(
            "原始文本",
            height=220,
            placeholder="请输入需要改写的文本..."
        )

        strategy_label = st.selectbox(
            "改写策略",
            list(strategy_options.keys())
        )

        strategy = strategy_options[strategy_label]

        if st.button(
            "开始改写",
            type="primary",
            key="single_rewrite"
        ):

            if not original_text.strip():
                st.warning("请输入原始文本。")

            elif len(original_text) > 6000:
                st.warning("输入文本超过模型设置的 6000 字符限制。")

            else:

                try:

                    rewriter = load_rewriter()

                    with st.spinner("正在执行文本改写..."):

                        result = rewriter.rewrite(
                            original_text,
                            strategy=strategy
                        )

                    st.session_state["last_rewrite"] = result

                except Exception as error:

                    st.error(
                        f"改写失败：{type(error).__name__}: {error}"
                    )

        result = st.session_state.get("last_rewrite")

        if result:

            st.divider()

            st.subheader("改写结果")

            st.text_area(
                "原始文本",
                value=result.get("original_text", ""),
                height=160,
                disabled=True
            )

            st.text_area(
                "改写文本",
                value=result.get("rewritten_text", ""),
                height=220,
                disabled=True
            )

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "改写策略",
                    result.get("strategy", "")
                )

            with col2:
                st.metric(
                    "输入字符数",
                    result.get("input_chars", 0)
                )

            with col3:
                st.metric(
                    "输出字符数",
                    result.get("output_chars", 0)
                )

            st.write(
                "模型：",
                result.get("model", "")
            )

            st.write(
                "设备：",
                result.get("device", "")
            )

            st.write(
                "耗时：",
                format_number(
                    result.get("elapsed_seconds", 0),
                    2
                ),
                "秒"
            )

            st.download_button(
                "下载改写结果 JSON",
                data=save_json_download(result),
                file_name="rewrite_result.json",
                mime="application/json"
            )

    # --------------------------------------------------------
    # 批量改写
    # --------------------------------------------------------

    with tab2:

        st.write(
            "上传 JSONL 文件，每行包含 original_text 或 text 字段。"
        )

        uploaded_file = st.file_uploader(
            "上传 JSONL 文件",
            type=["jsonl"],
            key="rewrite_jsonl"
        )

        batch_strategy_label = st.selectbox(
            "批量改写策略",
            list(strategy_options.keys()),
            key="batch_strategy"
        )

        batch_strategy = strategy_options[batch_strategy_label]

        if st.button(
            "开始批量改写",
            type="primary",
            key="batch_rewrite"
        ):

            if uploaded_file is None:

                st.warning("请先上传 JSONL 文件。")

            else:

                records = []

                for line_number, line in enumerate(
                    uploaded_file.getvalue().decode(
                        "utf-8-sig"
                    ).splitlines(),
                    start=1
                ):

                    if not line.strip():
                        continue

                    try:
                        record = json.loads(line)

                        original = record.get(
                            "original_text",
                            record.get("text", "")
                        )

                        if not isinstance(original, str):
                            raise ValueError("文本字段必须是字符串")

                        if not original.strip():
                            raise ValueError("文本内容为空")

                        if len(original) > 6000:
                            raise ValueError("文本超过 6000 字符限制")

                        records.append({
                            "line": line_number,
                            "original_text": original
                        })

                    except Exception as error:

                        st.warning(
                            f"第 {line_number} 行解析失败：{error}"
                        )

                if not records:

                    st.warning("没有找到有效文本记录。")

                else:

                    batch_results = []

                    try:

                        rewriter = load_rewriter()

                        progress = st.progress(0)

                        for index, record in enumerate(records):

                            try:

                                result = rewriter.rewrite(
                                    record["original_text"],
                                    strategy=batch_strategy
                                )

                                result["source_line"] = record["line"]
                                result["status"] = "success"

                                batch_results.append(result)

                            except Exception as error:

                                batch_results.append({
                                    "source_line": record["line"],
                                    "original_text": record["original_text"],
                                    "status": "failed",
                                    "error": str(error)
                                })

                            progress.progress(
                                (index + 1) / len(records)
                            )

                        st.session_state["last_batch_rewrite"] = (
                            batch_results
                        )

                    except Exception as error:

                        st.error(
                            f"批量改写初始化失败：{error}"
                        )

        batch_results = st.session_state.get(
            "last_batch_rewrite"
        )

        if batch_results:

            success_count = sum(
                1 for item in batch_results
                if item.get("status") == "success"
            )

            st.success(
                f"处理完成：成功 {success_count} 条，"
                f"失败 {len(batch_results) - success_count} 条。"
            )

            st.dataframe(
                pd.DataFrame(batch_results),
                use_container_width=True
            )

            jsonl_data = "\n".join(
                json.dumps(item, ensure_ascii=False, default=str)
                for item in batch_results
            )

            st.download_button(
                "下载批量改写 JSONL",
                data=jsonl_data.encode("utf-8"),
                file_name="batch_rewrite_results.jsonl",
                mime="application/json"
            )


# ============================================================
# 9. 实验结果分析页面
# ============================================================

def page_analysis():

    st.title("实验结果分析")

    tab1, tab2, tab3 = st.tabs([
        "检测实验",
        "改写实验",
        "人工质量评价"
    ])

    # --------------------------------------------------------
    # 检测实验
    # --------------------------------------------------------

    with tab1:

        st.subheader("检测实验结果")

        files = sorted(
            DETECTION_DIR.glob("*.jsonl")
        ) if DETECTION_DIR.exists() else []

        if not files:

            st.info("暂未找到检测实验 JSONL 文件。")

        else:

            selected = st.selectbox(
                "选择检测实验文件",
                files,
                format_func=lambda x: x.name
            )

            if st.button("读取检测实验数据"):

                records, errors = read_jsonl_safely(selected)

                st.session_state["analysis_detection"] = records

                if errors:
                    st.warning(f"存在 {len(errors)} 行解析异常。")

            records = st.session_state.get(
                "analysis_detection"
            )

            if records is not None:

                st.write("记录数量：", len(records))

                if records:
                    st.dataframe(
                        pd.DataFrame(records),
                        use_container_width=True
                    )

                    st.download_button(
                        "下载当前检测数据",
                        data="\n".join(
                            json.dumps(
                                x,
                                ensure_ascii=False,
                                default=str
                            )
                            for x in records
                        ).encode("utf-8"),
                        file_name="detection_data_export.jsonl"
                    )

    # --------------------------------------------------------
    # 改写实验
    # --------------------------------------------------------

    with tab2:

        st.subheader("改写实验结果")

        files = sorted(
            REWRITE_DIR.glob("*.jsonl")
        ) if REWRITE_DIR.exists() else []

        if not files:

            st.info("暂未找到改写实验 JSONL 文件。")

        else:

            selected = st.selectbox(
                "选择改写实验文件",
                files,
                format_func=lambda x: x.name,
                key="rewrite_analysis_file"
            )

            if st.button("读取改写实验数据"):

                records, errors = read_jsonl_safely(selected)

                st.session_state["analysis_rewrite"] = records

                if errors:
                    st.warning(f"存在 {len(errors)} 行解析异常。")

            records = st.session_state.get(
                "analysis_rewrite"
            )

            if records is not None:

                st.write("记录数量：", len(records))

                if records:
                    st.dataframe(
                        pd.DataFrame(records),
                        use_container_width=True
                    )

    # --------------------------------------------------------
    # 人工质量评价
    # --------------------------------------------------------

    with tab3:

        st.subheader("人工质量评价")

        evaluation_file = (
            ANNOTATION_DIR /
            "human_quality_evaluation.csv"
        )

        if not evaluation_file.exists():

            st.warning("未找到人工质量评价文件。")

        else:

            try:

                df, encoding = read_csv_safely(
                    evaluation_file
                )

                st.caption(f"文件编码：{encoding}")

                st.write(
                    f"总记录数：{len(df)}"
                )

                score_columns = [
                    "semantic_preservation",
                    "information_completeness",
                    "fluency",
                    "naturalness",
                    "coherence"
                ]

                missing = [
                    column
                    for column in score_columns
                    if column not in df.columns
                ]

                if missing:

                    st.error(
                        f"缺少必要评分字段：{missing}"
                    )

                elif "group" not in df.columns:

                    st.error("缺少 group 分组字段。")

                else:

                    numeric_df = df.copy()

                    for column in score_columns:
                        numeric_df[column] = pd.to_numeric(
                            numeric_df[column],
                            errors="coerce"
                        )

                    st.markdown("### 分组平均得分")

                    means = numeric_df.groupby(
                        "group"
                    )[score_columns].mean()

                    st.dataframe(
                        means.round(3),
                        use_container_width=True
                    )

                    st.markdown("### 分组评价统计")

                    summary = numeric_df.groupby(
                        "group"
                    )[score_columns].agg(
                        ["mean", "std", "count"]
                    )

                    st.dataframe(
                        summary.round(3),
                        use_container_width=True
                    )

                    st.markdown("### 五项指标对比")

                    st.bar_chart(
                        means.T,
                        use_container_width=True
                    )

                    st.markdown("### 原始评价数据")

                    st.dataframe(
                        df,
                        use_container_width=True
                    )

                    st.download_button(
                        "下载人工评价统计 CSV",
                        data=summary.to_csv().encode("utf-8-sig"),
                        file_name="quality_summary_export.csv",
                        mime="text/csv"
                    )

            except Exception as error:

                st.error(
                    f"人工评价数据读取失败：{error}"
                )

    # --------------------------------------------------------
    # 已有图表
    # --------------------------------------------------------

    st.divider()

    st.subheader("已有实验图表")

    if FIGURE_DIR.exists():

        figures = sorted(
            list(FIGURE_DIR.glob("*.png"))
            + list(FIGURE_DIR.glob("*.jpg"))
        )

        if figures:

            for figure in figures:

                with st.expander(figure.name):

                    st.image(
                        str(figure),
                        use_container_width=True
                    )

        else:

            st.info("当前没有找到实验图表。")


# ============================================================
# 10. 实验数据管理页面
# ============================================================

def page_data():

    st.title("实验数据管理")

    st.write(
        "本页面以只读方式浏览项目已有数据，不会修改原始文件。"
    )

    directory_options = {
        "原始数据": DATA_DIR / "raw",
        "处理后数据": DATA_DIR / "processed",
        "生成数据": DATA_DIR / "generated",
        "人工标注数据": DATA_DIR / "annotation",
        "检测结果": DETECTION_DIR,
        "改写结果": REWRITE_DIR,
        "实验统计表": TABLE_DIR
    }

    selected_name = st.selectbox(
        "选择数据目录",
        list(directory_options.keys())
    )

    selected_dir = directory_options[selected_name]

    if not selected_dir.exists():

        st.warning("该目录不存在。")
        return

    files = sorted(
        [
            file
            for file in selected_dir.iterdir()
            if file.is_file()
            and file.suffix.lower() in [
                ".csv", ".jsonl", ".json", ".txt"
            ]
        ]
    )

    if not files:

        st.info("当前目录没有可展示的数据文件。")
        return

    st.subheader("文件列表")

    file_info = []

    for file in files:

        file_info.append({
            "文件名": file.name,
            "大小 KB": round(file.stat().st_size / 1024, 2),
            "修改时间": datetime.fromtimestamp(
                file.stat().st_mtime
            ).strftime("%Y-%m-%d %H:%M:%S")
        })

    st.dataframe(
        pd.DataFrame(file_info),
        use_container_width=True,
        hide_index=True
    )

    selected_file = st.selectbox(
        "选择需要查看的文件",
        files,
        format_func=lambda x: x.name
    )

    st.divider()

    suffix = selected_file.suffix.lower()

    try:

        if suffix == ".csv":

            df, encoding = read_csv_safely(selected_file)

            st.caption(f"编码：{encoding}")

            st.write("记录数量：", len(df))

            st.dataframe(
                df,
                use_container_width=True
            )

        elif suffix == ".jsonl":

            records, errors = read_jsonl_safely(
                selected_file
            )

            st.write("记录数量：", len(records))

            st.dataframe(
                pd.DataFrame(records),
                use_container_width=True
            )

            if errors:
                st.warning(
                    f"有 {len(errors)} 行 JSON 解析失败。"
                )

        elif suffix == ".json":

            with open(
                selected_file,
                "r",
                encoding="utf-8-sig"
            ) as file:

                data = json.load(file)

            st.json(data)

        elif suffix == ".txt":

            content = selected_file.read_text(
                encoding="utf-8-sig"
            )

            st.text_area(
                "文件内容",
                content,
                height=400
            )

        st.download_button(
            "下载原始文件",
            data=selected_file.read_bytes(),
            file_name=selected_file.name
        )

    except Exception as error:

        st.error(
            f"文件读取失败：{type(error).__name__}: {error}"
        )


# ============================================================
# 11. 使用说明页面
# ============================================================

def page_help():

    st.title("使用说明")

    st.subheader("一、AI 文本检测")

    st.write(
        """
        平台包含三个检测模型：

        - D1：基于中文 RoBERTa 分类模型的检测方法。
        - D2：基于中文分类模型的检测方法。
        - D3：基于中文 GPT-2 语言模型的困惑度分析方法。

        三种模型的指标含义不同，结果应结合具体实验设计解释。
        """
    )

    st.subheader("二、文本智能改写")

    st.write(
        """
        平台使用 Qwen2.5-1.5B-Instruct 模型。

        - M1：轻度自然化。
        - M2：结构优化。
        - M3：深度改写。

        改写结果应结合语义保持和文本质量进行评价。
        """
    )

    st.subheader("三、实验结果分析")

    st.write(
        """
        平台读取已经生成的检测结果、改写结果、
        人工评价数据和实验图表。

        不会自动覆盖原始实验数据。
        """
    )

    st.subheader("四、注意事项")

    st.warning(
        """
        检测模型的输出不等于绝对事实判断。

        D2 的类别映射需要额外验证。

        D3 的 PPL 不是 AI 生成概率。

        人工评价指标应结合有效评分数量进行解释。
        """
    )


# ============================================================
# 12. 统一导航
# ============================================================

def main():

    st.sidebar.title("AI 文本辅助分析平台")

    page = st.sidebar.radio(
        "功能导航",
        [
            "平台首页",
            "AI 文本检测",
            "文本智能改写",
            "实验结果分析",
            "实验数据管理",
            "使用说明"
        ]
    )

    st.sidebar.divider()

    st.sidebar.caption(
        "AI Text Analysis Platform"
    )

    st.sidebar.caption(
        "本地模型运行 · 实验数据只读"
    )

    if page == "平台首页":
        page_home()

    elif page == "AI 文本检测":
        page_detection()

    elif page == "文本智能改写":
        page_rewriting()

    elif page == "实验结果分析":
        page_analysis()

    elif page == "实验数据管理":
        page_data()

    elif page == "使用说明":
        page_help()


if __name__ == "__main__":
    main()
