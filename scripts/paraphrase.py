import json, torch, argparse
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).eval()

PROMPT = """请在不改变原意的前提下，用完全不同的句式和词汇改写下面这段文字，
避免排比、避免"首先/其次/总而言之"等模板化连接词，允许少量口语化表达：
{text}
改写："""

def rewrite(text):
    msgs = [{"role": "user", "content": PROMPT.format(text=text[:1500])}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=800, temperature=0.8, top_p=0.9, do_sample=True)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True); ap.add_argument("--output", required=True)
    a = ap.parse_args()
    with open(a.output, "w", encoding="utf-8") as fo:
        for line in open(a.input, encoding="utf-8"):
            rec = json.loads(line)
            rec["group"] = "R1_paraphrase"
            try:
                rec["text"] = rewrite(rec["text"])
            except Exception as e:
                print("ERROR:", rec["id"], str(e)[:100]); continue
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print("done:", rec["id"])