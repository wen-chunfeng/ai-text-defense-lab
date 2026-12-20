import json, torch, argparse
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

zh2en_tok = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-zh-en")
zh2en = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-zh-en").eval()
en2zh_tok = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-zh")
en2zh = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-en-zh").eval()

def backtranslate(text):
    enc = zh2en_tok(text[:500], return_tensors="pt", truncation=True)
    with torch.no_grad():
        en = zh2en.generate(**enc, max_new_tokens=512)
    en_text = zh2en_tok.decode(en[0], skip_special_tokens=True)
    enc2 = en2zh_tok(en_text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        zh = en2zh.generate(**enc2, max_new_tokens=512)
    return en2zh_tok.decode(zh[0], skip_special_tokens=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True); ap.add_argument("--output", required=True)
    a = ap.parse_args()
    with open(a.output, "w", encoding="utf-8") as fo:
        for line in open(a.input, encoding="utf-8"):
            rec = json.loads(line)
            rec["group"] = "R2_backtranslate"
            try:
                rec["text"] = backtranslate(rec["text"])
            except Exception as e:
                print("ERROR:", rec["id"], str(e)[:100]); continue
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print("done:", rec["id"])