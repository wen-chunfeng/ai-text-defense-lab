
import json
import math
import argparse

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

MODEL_NAME = "openai-community/gpt2"

GAMMA = 0.25
DELTA = 2.0
SEED = 42

device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)

model = GPT2LMHeadModel.from_pretrained(
    MODEL_NAME
).to(device).eval()

def green_list(previous_id, position, vocab_size):
    generator = torch.Generator().manual_seed(
        (previous_id * 100003 + position + SEED)
        % (2**31)
    )

    count = int(GAMMA * vocab_size)

    return torch.randperm(
        vocab_size,
        generator=generator
    )[:count].tolist()

def generate(prompt, watermarked=True, n_tokens=100):
    ids = tokenizer(
        prompt,
        return_tensors="pt"
    ).input_ids.to(device)

    vocab_size = model.config.vocab_size

    for position in range(n_tokens):
        with torch.inference_mode():
            logits = model(ids).logits[:, -1, :]

        logits = logits.clone()

        if watermarked:
            previous_id = ids[0, -1].item()

            green = green_list(
                previous_id,
                position,
                vocab_size
            )

            logits[0, green] += DELTA

        next_id = torch.argmax(
            logits,
            dim=-1,
            keepdim=True
        )

        ids = torch.cat([ids, next_id], dim=1)

    return ids[0].detach().cpu().tolist()

def detect(token_ids):
    green_count = 0
    total = 0

    vocab_size = model.config.vocab_size

    for index in range(1, len(token_ids)):
        previous_id = token_ids[index - 1]
        current_id = token_ids[index]

        position = index - 1

        green = green_list(
            previous_id,
            position,
            vocab_size
        )

        green_count += int(current_id in green)
        total += 1

    if total == 0:
        return {
            "green_ratio": 0,
            "z_score": 0,
            "token_count": 0
        }

    ratio = green_count / total

    z = (
        green_count - GAMMA * total
    ) / math.sqrt(
        total * GAMMA * (1 - GAMMA)
    )

    return {
        "green_ratio": ratio,
        "z_score": z,
        "token_count": total
    }

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    results = []

    with open(args.input, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)

            for marked in [False, True]:
                ids = generate(
                    rec["prompt"],
                    watermarked=marked
                )

                text = tokenizer.decode(
                    ids,
                    skip_special_tokens=True
                )

                score = detect(ids)

                results.append({
                    "id": rec["id"],
                    "group": (
                        "WM1" if marked else "WM0"
                    ),
                    "text": text,
                    **score
                })

    with open(args.output, "w", encoding="utf-8") as f:
        for row in results:
            f.write(
                json.dumps(row, ensure_ascii=False)
                + "\n"
            )

    print("水印实验完成")
    print("输出：", args.output)

if __name__ == "__main__":
    main()
