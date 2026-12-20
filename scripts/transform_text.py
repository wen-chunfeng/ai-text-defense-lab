
import argparse
import json
import os
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM
)

ROOT = Path(__file__).resolve().parents[1]

QWEN = "Qwen/Qwen2.5-1.5B-Instruct"


# ==============================
# 1. 加载 Qwen 模型
# ==============================

def load_qwen():
    tokenizer = AutoTokenizer.from_pretrained(QWEN)

    model = AutoModelForCausalLM.from_pretrained(
        QWEN,
        torch_dtype=(
            torch.float16
            if torch.cuda.is_available()
            else torch.float32
        )
    )

    if torch.cuda.is_available():
        model = model.to("cuda")

    return tokenizer, model.eval()


# ==============================
# 2. 文本生成
# ==============================

def generate(tokenizer, model, prompt, max_new_tokens=700):
    device = next(model.parameters()).device

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    ids = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to(device)

    with torch.inference_mode():
        output = model.generate(
            ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    result = tokenizer.decode(
        output[0][ids.shape[1]:],
        skip_special_tokens=True
    )

    return result.strip()


# ==============================
# 3. R1：语义保持改写
# ==============================

def paraphrase(text, tokenizer, model):
    prompt = f"""
请将下面文本作为课程研究中的语义保持改写样本。

要求：
1. 保留原始观点和事实。
2. 不增加新事实。
3. 不改变结论。
4. 保持中文。
5. 只输出改写后的正文。

原文：
{text[:1800]}
"""

    return generate(tokenizer, model, prompt)


# ==============================
# 4. R2：加载回译模型
# ==============================

def load_backtranslation():

    zh_name = "Helsinki-NLP/opus-mt-zh-en"
    en_name = "Helsinki-NLP/opus-mt-en-zh"

    print("正在加载中文到英文模型...")

    zh_tok = AutoTokenizer.from_pretrained(zh_name)

    zh_model = AutoModelForSeq2SeqLM.from_pretrained(
        zh_name,
        weights_only=False
    ).eval()

    print("中文到英文模型加载完成。")

    print("正在加载英文到中文模型...")

    en_tok = AutoTokenizer.from_pretrained(en_name)

    en_model = AutoModelForSeq2SeqLM.from_pretrained(
        en_name,
        weights_only=False
    ).eval()

    print("英文到中文模型加载完成。")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    zh_model.to(device)
    en_model.to(device)

    print("模型运行设备:", device)

    return zh_tok, zh_model, en_tok, en_model, device



# ==============================
# 5. R2：中英往返翻译
# ==============================

def translate_in_chunks(text, tokenizer, model, device):
    """
    将文本分段翻译，避免超过 OPUS-MT 的位置编码长度限制。
    """

    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False
    )

    if not token_ids:
        raise ValueError("待翻译文本没有有效 token")

    chunk_size = 300
    translated_parts = []

    for start in range(0, len(token_ids), chunk_size):

        chunk_ids = token_ids[start:start + chunk_size]

        chunk_text = tokenizer.decode(
            chunk_ids,
            skip_special_tokens=True
        )

        if not chunk_text.strip():
            continue

        enc = tokenizer(
            chunk_text,
            return_tensors="pt",
            truncation=True,
            max_length=400
        ).to(device)

        with torch.inference_mode():
            output = model.generate(
                **enc,
                max_new_tokens=400,
                num_beams=1,
                do_sample=False
            )

        translated = tokenizer.decode(
            output[0],
            skip_special_tokens=True
        ).strip()

        if translated:
            translated_parts.append(translated)

    result = " ".join(translated_parts).strip()

    if not result:
        raise ValueError("分段翻译结果为空")

    return result


def backtranslate(text, models):

    zh_tok, zh_model, en_tok, en_model, device = models

    # 第一步：中文 -> 英文
    english_text = translate_in_chunks(
        text,
        zh_tok,
        zh_model,
        device
    )

    if not english_text:
        raise ValueError("中文到英文翻译结果为空")

    # 第二步：英文 -> 中文
    chinese_text = translate_in_chunks(
        english_text,
        en_tok,
        en_model,
        device
    )

    if not chinese_text:
        raise ValueError("英文到中文翻译结果为空")

    return chinese_text

# ==============================
# 6. 主程序
# ==============================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--method",
        required=True,
        choices=["paraphrase", "backtranslate"]
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    input_path = Path(args.input)

    if not input_path.is_absolute():
        input_path = ROOT / input_path

    output = Path(args.output)

    if not output.is_absolute():
        output = ROOT / output

    if not input_path.exists():
        raise FileNotFoundError(
            f"输入文件不存在：{input_path}"
        )

    # 读取原始数据
    with input_path.open(
        "r",
        encoding="utf-8"
    ) as f:

        records = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    if not records:
        raise ValueError("输入文件没有有效记录")

    print("输入文件:", input_path)
    print("原始记录数量:", len(records))

    # 根据方法加载模型
    if args.method == "paraphrase":

        tokenizer, model = load_qwen()

        transform = lambda text: paraphrase(
            text,
            tokenizer,
            model
        )

        group = "R1_paraphrase"

    else:

        models = load_backtranslation()

        transform = lambda text: backtranslate(
            text,
            models
        )

        group = "R2_backtranslate"

    # 临时输出文件，全部成功后再替换正式文件
    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_output = output.with_name(
        output.name + ".partial"
    )

    failed_output = output.with_name(
        output.name + ".failed.jsonl"
    )

    success_count = 0
    failed_count = 0

    with temp_output.open(
        "w",
        encoding="utf-8"
    ) as f_out, failed_output.open(
        "w",
        encoding="utf-8"
    ) as f_failed:

        for index, rec in enumerate(records, 1):

            try:

                if "id" not in rec or "text" not in rec:
                    raise ValueError("记录缺少 id 或 text 字段")

                original_text = str(rec["text"]).strip()

                if not original_text:
                    raise ValueError("原始文本为空")

                new_text = transform(original_text)

                if not new_text:
                    raise ValueError("转换结果为空")

                result = dict(rec)

                result["original_id"] = rec["id"]
                result["group"] = group
                result["text"] = new_text

                f_out.write(
                    json.dumps(
                        result,
                        ensure_ascii=False
                    ) + "\n"
                )

                success_count += 1

                print(
                    f"完成 {index}/{len(records)}"
                    f"（成功 {success_count}）"
                )

            except Exception as e:

                failed_count += 1

                error_record = {
                    "id": rec.get("id"),
                    "error": str(e)
                }

                f_failed.write(
                    json.dumps(
                        error_record,
                        ensure_ascii=False
                    ) + "\n"
                )

                print(
                    f"失败 {index}/{len(records)}："
                    f"{rec.get('id')} - {str(e)[:200]}"
                )

    # 只有全部记录成功，才生成正式数据文件
    print("\n========== 处理统计 ==========")

    print("原始记录:", len(records))
    print("成功记录:", success_count)
    print("失败记录:", failed_count)

    if failed_count > 0:

        print("\n处理未全部成功！")
        print("临时结果:", temp_output)
        print("失败记录:", failed_output)
        print("正式输出文件未更新。")

        raise RuntimeError(
            "存在失败记录，请检查失败日志后再处理。"
        )

    # 全部成功后，原子替换正式输出文件
    os.replace(temp_output, output)

    # 删除空的失败日志
    failed_output.unlink(missing_ok=True)

    print("\n全部记录处理成功！")
    print("保存文件:", output)
    print("最终记录数量:", success_count)


if __name__ == "__main__":
    main()
