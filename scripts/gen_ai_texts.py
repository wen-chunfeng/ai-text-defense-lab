import json, time, datetime
from openai import OpenAI

client = OpenAI(api_key="在这里填你的KEY", base_url="https://api.deepseek.com")  # base_url 换成你的服务商
models = ["deepseek-chat"]  # 可再加一个不同厂商的模型，如 "glm-4" 等

prompts = [json.loads(l)["question"] for l in open("data/raw/questions.jsonl", encoding="utf-8")]

with open("data/raw/ai.jsonl", "a", encoding="utf-8") as fp:
    for m in models:
        for i, q in enumerate(prompts):
            try:
                resp = client.chat.completions.create(
                    model=m,
                    messages=[{"role": "user", "content": q + "（请用中文回答，300~600字）"}],
                    temperature=0.7, max_tokens=800)
                rec = {
                    "id": f"AI-{m}-{i}", "label": "ai", "generator": m,
                    "prompt": q, "temperature": 0.7,
                    "timestamp": datetime.datetime.now().isoformat(),
                    "text": resp.choices[0].message.content,
                }
                fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"{m} {i+1}/{len(prompts)}")
                time.sleep(0.5)
            except Exception as e:
                print("ERROR:", m, i, str(e)[:100])