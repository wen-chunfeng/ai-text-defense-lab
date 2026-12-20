
import streamlit as st
import pandas as pd
import torch
import re

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForCausalLM
)

ROOT = Path(__file__).resolve().parents[1]

# ==============================
# 1. 模型配置
# ==============================

DETECTOR_NAME = (
    "Hello-SimpleAI/"
    "chatgpt-detector-roberta-chinese"
)

REWRITER_NAME = (
    "Qwen/"
    "Qwen2.5-1.5B-Instruct"
)

st.set_page_config(
    page_title="AI文本检测与辅助分析平台",
    page_icon="🔍",
    layout="wide"
)


# ==============================
# 2. D1 检测模型
# ==============================

@st.cache_resource
def load_detector():
    tokenizer = AutoTokenizer.from_pretrained(
        DETECTOR_NAME
    )

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        DETECTOR_NAME
    ).to(device).eval()

    return tokenizer, model, device


def detect(text):
    tokenizer, model, device = load_detector()

    enc = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=510
    ).to(device)

    with torch.inference_mode():
        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1)[0]

    return float(probs[0]), float(probs[1])


# ==============================
# 3. Qwen 文本改写模型
# ==============================

@st.cache_resource
def load_rewriter():
    """
    加载本地缓存或 Hugging Face 上的 Qwen 模型。
    首次加载可能需要一定时间。
    """

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        REWRITER_NAME
    )

    if device == "cuda":
        model = AutoModelForCausalLM.from_pretrained(
            REWRITER_NAME,
            torch_dtype=torch.float16
        ).to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            REWRITER_NAME,
            torch_dtype=torch.float32
        ).to(device)

    model.eval()

    return tokenizer, model, device


def rewrite_text(
    original_text,
    style,
    extra_requirements=""
):
    """
    使用 Qwen 对文本进行自然语言改写。
    不以规避 AI 检测为目标。
    """

    tokenizer, model, device = load_rewriter()

    style_instructions = {
        "自然表达": (
            "改善生硬、机械化的表达，使语言自然流畅，"
            "句式有适当变化，符合正常中文表达习惯。"
        ),

        "学术润色": (
            "保持学术表达的严谨性，改善句子衔接、"
            "逻辑连贯性和用词准确性，避免不必要的套话。"
        ),

        "简洁表达": (
            "删减重复、冗余和不必要的修饰，"
            "使表达更加清晰、简洁，但不能遗漏重要信息。"
        ),

        "正式书面表达": (
            "采用规范、清晰的书面语言，"
            "改善表达质量，避免过度口语化和生硬的模板句式。"
        )
    }

    style_instruction = style_instructions[style]

    prompt = f"""
你是一名中文文本编辑助手。请对用户提供的文本进行语言润色和改写。

改写目标：
{style_instruction}

必须遵守以下要求：
1. 保留原文的核心观点、事实和原本含义。
2. 不得编造数据、案例、来源或参考文献。
3. 不得随意改变专业术语、专有名词和关键数字。
4. 避免重复表达、空洞套话和不必要的修饰。
5. 改善句子之间的衔接，使全文读起来更加自然。
6. 不要为了改变 AI 检测结果而故意添加错误、口语或无意义内容。
7. 如果原文已经表达清楚，不需要强行改写。
8. 只输出改写后的正文，不要解释改写过程，不要添加标题或评价。

用户补充要求：
{extra_requirements if extra_requirements.strip() else "无"}

待改写文本：
{original_text}
"""

    messages = [
        {
            "role": "system",
            "content": (
                "你是一名严谨的中文编辑。"
                "你的任务是忠实于原文地改善语言表达。"
            )
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
        truncation=True,
        max_length=4096
    ).to(device)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.08,
            pad_token_id=tokenizer.eos_token_id
        )

    # 只解码模型新生成的内容
    generated_ids = output_ids[
        0,
        inputs["input_ids"].shape[1]:
    ]

    result = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    ).strip()

    if not result:
        raise RuntimeError(
            "模型没有生成有效内容，请调整输入后重试。"
        )

    return result


# ==============================
# 4. 文本统计
# ==============================

def text_features(text):
    sentences = [
        x.strip()
        for x in re.split(r"[。！？.!?]+", text)
        if x.strip()
    ]

    words = re.findall(r"\w+", text)

    return {
        "字符数": len(text),
        "句子数": len(sentences),
        "平均句长": round(
            len(text) / max(len(sentences), 1),
            2
        ),
        "词元统计近似值": len(words)
    }


# ==============================
# 5. 页面标题
# ==============================

st.title("AI 文本检测与辅助分析平台")

st.caption(
    "课程研究原型：提供文本改写、检测与实验分析，"
    "检测结果仅供研究参考。"
)


# ==============================
# 6. 页面标签
# ==============================

tab1, tab2, tab3, tab4 = st.tabs([
    "文本改写",
    "单文本检测",
    "实验结果分析",
    "使用说明"
])


# ==============================
# 7. 文本改写页面
# ==============================

with tab1:
    st.subheader("文本改写")

    st.write(
        "使用本地 Qwen 模型改善文本表达，"
        "尽量保持原文含义、事实和专业术语。"
    )

    original_text = st.text_area(
        "输入需要改写的文本",
        height=260,
        placeholder="请在这里粘贴需要润色或改写的文本……",
        key="rewrite_input"
    )

    col1, col2 = st.columns(2)

    with col1:
        rewrite_style = st.selectbox(
            "选择改写风格",
            [
                "自然表达",
                "学术润色",
                "简洁表达",
                "正式书面表达"
            ]
        )

    with col2:
        max_length_hint = st.selectbox(
            "改写长度倾向",
            [
                "保持原文长度",
                "适当精简",
                "适当展开"
            ]
        )

    extra_requirements = st.text_area(
        "其他要求（可选）",
        height=90,
        placeholder=(
            "例如：保留所有专业术语；"
            "不要改变段落结构；"
            "适合大学课程论文。"
        )
    )

    if st.button(
        "开始改写",
        type="primary",
        key="rewrite_button"
    ):
        if len(original_text.strip()) < 20:
            st.warning(
                "请输入至少 20 个字符的文本。"
            )
        else:
            length_instruction = {
                "保持原文长度": "尽量保持原文篇幅。",
                "适当精简": "在保留关键信息的前提下适当精简。",
                "适当展开": "只在确有必要时补充衔接表达，不得编造新事实。"
            }

            final_requirements = (
                extra_requirements.strip()
                + "\n"
                + length_instruction[max_length_hint]
            )

            with st.spinner(
                "正在加载 Qwen 并生成改写结果，请稍候……"
            ):
                try:
                    rewritten = rewrite_text(
                        original_text,
                        rewrite_style,
                        final_requirements
                    )

                    st.session_state["rewrite_result"] = rewritten
                    st.session_state["rewrite_source"] = original_text

                    st.success("改写完成！")

                except Exception as e:
                    st.error(
                        "改写失败，请检查模型是否下载完整、"
                        "模型是否能够正常加载。"
                    )
                    st.exception(e)

    if st.session_state.get("rewrite_result"):
        st.divider()

        st.subheader("改写结果")

        result = st.session_state["rewrite_result"]

        st.text_area(
            "改写后的文本",
            value=result,
            height=280,
            key="rewrite_output"
        )

        st.download_button(
            "下载改写结果 TXT",
            data=result.encode("utf-8"),
            file_name="rewritten_text.txt",
            mime="text/plain"
        )

        st.subheader("改写前后文本统计")

        before = text_features(
            st.session_state["rewrite_source"]
        )

        after = text_features(result)

        comparison = pd.DataFrame({
            "统计指标": list(before.keys()),
            "原文": list(before.values()),
            "改写后": list(after.values())
        })

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "提示：文本统计变化不代表文本质量一定提高。"
            "请检查改写结果是否保留原意、事实和专业术语。"
        )


# ==============================
# 8. 单文本检测页面
# ==============================

with tab2:
    st.subheader("文本检测")

    text = st.text_area(
        "输入待分析文本",
        height=240,
        placeholder="请粘贴需要分析的文本……",
        key="detect_input"
    )

    if st.button(
        "开始分析",
        type="primary",
        key="detect_button"
    ):
        if len(text.strip()) < 30:
            st.warning("文本过短，暂不进行分析。")
        else:
            with st.spinner("正在加载检测模型……"):
                try:
                    human_prob, ai_prob = detect(text)

                    st.subheader("D1 检测结果")

                    c1, c2 = st.columns(2)

                    c1.metric(
                        "Human 类别分数",
                        f"{human_prob:.4f}"
                    )

                    c2.metric(
                        "ChatGPT 类别分数",
                        f"{ai_prob:.4f}"
                    )

                    st.progress(
                        max(0, min(1, ai_prob))
                    )

                    features = text_features(text)

                    st.subheader("文本统计特征")

                    st.dataframe(
                        pd.DataFrame(
                            list(features.items()),
                            columns=["指标", "结果"]
                        ),
                        use_container_width=True,
                        hide_index=True
                    )

                    st.warning(
                        "检测分数不是作者身份的证明。"
                        "模型可能受到训练数据、文本主题、"
                        "文本长度和语言风格影响。"
                    )

                except Exception as e:
                    st.error(str(e))


# ==============================
# 9. 实验结果分析页面
# ==============================

with tab3:
    st.subheader("实验结果")

    files = sorted(
        (ROOT / "results/tables").glob("*scores.csv")
    )

    if not files:
        st.info("尚未生成检测结果 CSV。")
    else:
        selected = st.selectbox(
            "选择实验文件",
            files,
            format_func=lambda p: p.name
        )

        try:
            df = pd.read_csv(selected)

            st.write("样本数量：", len(df))

            st.dataframe(
                df,
                use_container_width=True
            )

            st.download_button(
                "下载当前结果 CSV",
                data=df.to_csv(
                    index=False
                ).encode("utf-8-sig"),
                file_name=selected.name,
                mime="text/csv"
            )

        except Exception as e:
            st.error(
                f"读取实验结果失败：{e}"
            )


# ==============================
# 10. 使用说明
# ==============================

with tab4:
    st.subheader("系统说明")

    st.markdown("""
    ### 当前系统功能

    1. 使用本地 Qwen2.5-1.5B-Instruct 进行中文文本改写。
    2. 支持自然表达、学术润色、简洁表达和正式书面表达。
    3. 使用 HC3 中文 RoBERTa 进行文本分类。
    4. 展示 Human 与 ChatGPT 类别分数。
    5. 统计文本长度、句子数和平均句长。
    6. 查看实验 CSV 文件。
    7. 导出改写文本和实验结果。

    ### 使用边界

    - 改写功能以改善语言质量为目标，不保证绕过 AI 检测。
    - 不得将检测分数当作作者身份的证明。
    - 改写结果需要人工检查事实和专业术语。
    - 不替代教师人工审核。
    - 模型输出可能存在错误、遗漏或误解。
    """)


# ==============================
# 11. 页面底部
# ==============================

st.divider()

st.caption(
    "AI Text Defense Lab | Course Research Prototype"
)
