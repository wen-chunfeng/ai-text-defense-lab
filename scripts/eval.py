import pandas as pd, glob
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix

def evaluate(csv_path, score_col, thr=0.5):
    df = pd.read_csv(csv_path)
    y = (df["label"] == "ai").astype(int)
    s = df[score_col].astype(float)
    pred = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"file": csv_path.split("/")[-1], "detector": score_col, "n": len(df),
            "ACC": round(accuracy_score(y, pred), 4),
            "TPR": round(tp / (tp + fn), 4),
            "FPR": round(fp / (fp + tn), 4),
            "AUC": round(roc_auc_score(y, s), 4)}

if __name__ == "__main__":
    rows = []
    for f in sorted(glob.glob("results/tables/*scores.csv")):
        cols = [c for c in pd.read_csv(f).columns if c.startswith("D") and "ai" in c]
        for col in cols:
            rows.append(evaluate(f, col))
    out = pd.DataFrame(rows)
    out.to_csv("results/tables/all_eval.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))