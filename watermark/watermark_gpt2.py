import torch, hashlib, math, json, argparse
from transformers import GPT2LMHeadModel, GPT2Tokenizer

tok = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2").eval()

def green_list(prev_id, pos, vocab_size, gamma=0.25):
    g = torch.Generator().manual_seed((prev_id * 100003 + pos) % (2**31))
    return torch.randperm(vocab_size, generator=g)[:int(gamma * vocab_size)]

def generate_watermarked(prompt, n_tokens=120, delta=2.0):
    ids = tok(prompt, return_tensors="pt").input_ids
    for i in range(n_tokens):
        logits = model(ids).logits[:, -1, :]
        gl = green_list(ids[0, -1].item(), i, logits.shape[-1])
        logits[0, gl] += delta
        nxt = torch.argmax(logits, dim=-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
    return tok.decode(ids[0], skip_special_tokens=True)

def detect_watermark(text, gamma=0.25):
    ids = tok(text, return_tensors="pt").input_ids[0]
    green, total = 0, 0
    for i in range(1, len(ids)):
        gl = set(green_list(ids[i-1].item(), i, model.config.vocab_size).tolist())
        total += 1; green += int(ids[i].item() in gl)
    ratio = green / max(total, 1)
    z = (ratio - gamma) / math.sqrt(gamma * (1 - gamma) / max(total, 1))
    return ratio, z

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)   # 含英文prompt的jsonl（无prompt则用text）
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    with open(a.output, "w", encoding="utf-8") as fo:
        for line in open(a.input, encoding="utf-8"):
            rec = json.loads(line)
            prompt = rec.get("prompt", rec.get("text", ""))[:60]
            text = generate_watermarked(prompt)
            ratio, z = detect_watermark(text)
            rec.update({"group": "WM", "text": text, "green_ratio": ratio, "z_score": z})
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(rec["id"], "green_ratio=%.3f z=%.2f" % (ratio, z))