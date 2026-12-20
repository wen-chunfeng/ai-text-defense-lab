import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "yuchuantian/AIGC_detector_zhv3"

LABELS = {
    0: "Human",
    1: "AI"
}

def main():
    print("=" * 60)
    print("D2 中文 AI 文本检测模型测试")
    print("=" * 60)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("运行设备：", device)

    print("\n正在加载 Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("正在加载模型...")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME
    )
    model.to(device)
    model.eval()

    test_texts = [
        "今天天气很好，我和朋友一起去公园散步，路上买了一杯奶茶，感觉很放松。",
        "人工智能技术的发展为社会带来了深刻的变化。通过不断优化算法和提升计算能力，人工智能正在多个领域发挥重要作用。"
    ]

    print("\n开始推理...")

    for i, text in enumerate(test_texts, 1):
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )
        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        with torch.inference_mode():
            outputs = model(**inputs)
            probabilities = torch.softmax(
                outputs.logits,
                dim=-1
            )[0]

        predicted_id = int(torch.argmax(probabilities).item())

        print("\n" + "-" * 60)
        print(f"测试文本 {i}")
        print("文本：", text)
        print("预测类别：", LABELS[predicted_id])

        for label_id, probability in enumerate(probabilities):
            print(
                f"{LABELS[label_id]} 概率："
                f"{probability.item():.6f}"
            )

    print("\n" + "=" * 60)
    print("D2 推理测试完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
