import json, torch, datetime
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"  # 约 3GB，CPU 可跑
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).eval()

prompts = [json.loads(l)["question"] for l in open("data/raw/questions.jsonl", encoding="utf-8")]

with open("data/raw/ai.jsonl", "a", encoding="utf-8") as fp:
    for i, q in enumerate(prompts):
        msgs = [{"role": "user", "content": q + "（请用中文回答，300~600字）"}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=800, temperature=0.7, top_p=0.9, do_sample=True)
        text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
        rec = {"id": f"AI-local-{i}", "label": "ai", "generator": MODEL,
               "prompt": q, "temperature": 0.7,
               "timestamp": datetime.datetime.now().isoformat(), "text": text}
        fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{i+1}/{len(prompts)}")