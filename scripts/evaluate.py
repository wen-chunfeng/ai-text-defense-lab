
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results/tables"

FILES = [
    "base_scores.csv",
    "R1_eval.csv",
    "R2_eval.csv",
    "R3_eval.csv",
    "human_R1_eval.csv"
]

def evaluate_classifier(df, score_col, experiment):
    df = df.dropna(subset=[score_col, "label"]).copy()

    y = (df["label"] == "ai").astype(int).to_numpy()
    score = df[score_col].astype(float).to_numpy()

    if len(np.unique(y)) != 2:
        raise ValueError("评估数据必须同时包含 AI 和 Human")

    pred = (score >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "experiment": experiment,
        "detector": score_col,
        "n": len(df),
        "AI_n": int((y == 1).sum()),
        "Human_n": int((y == 0).sum()),
        "ACC": accuracy_score(y, pred),
        "Precision": precision_score(
            y, pred, zero_division=0
        ),
        "Recall": recall_score(
            y, pred, zero_division=0
        ),
        "F1": f1_score(
            y, pred, zero_division=0
        ),
        "FPR": fp / (fp + tn) if fp + tn else np.nan,
        "FNR": fn / (fn + tp) if fn + tp else np.nan,
        "AUC": roc_auc_score(y, score)
    }

def evaluate_ppl(df, experiment):
    df = df.dropna(subset=["D3_ppl", "label"]).copy()

    y = (df["label"] == "ai").astype(int).to_numpy()
    ppl = df["D3_ppl"].astype(float).to_numpy()

    if len(np.unique(y)) != 2:
        return None

    # PPL 没有固定的 AI 概率方向。
    # 同时报告两个方向，避免事先假定方向。
    auc_low_ppl = roc_auc_score(y, -ppl)
    auc_high_ppl = roc_auc_score(y, ppl)

    return {
        "experiment": experiment,
        "detector": "D3_ppl",
        "n": len(df),
        "AI_n": int((y == 1).sum()),
        "Human_n": int((y == 0).sum()),
        "ACC": np.nan,
        "Precision": np.nan,
        "Recall": np.nan,
        "F1": np.nan,
        "FPR": np.nan,
        "FNR": np.nan,
        "AUC_low_PPL_AI": auc_low_ppl,
        "AUC_high_PPL_AI": auc_high_ppl
    }

def main():
    results = []

    for filename in FILES:
        path = TABLES / filename

        if not path.exists():
            print("跳过不存在文件：", filename)
            continue

        df = pd.read_csv(path)

        experiment = filename.replace(
            "_eval.csv", ""
        ).replace("_scores.csv", "")

        if "D1_ai_prob" in df.columns:
            results.append(
                evaluate_classifier(
                    df, "D1_ai_prob", experiment
                )
            )

        if "D3_ppl" in df.columns:
            ppl_result = evaluate_ppl(df, experiment)

            if ppl_result:
                results.append(ppl_result)

    if not results:
        raise RuntimeError("没有可用的评估结果")

    output = pd.DataFrame(results)

    out_path = TABLES / "all_eval.csv"

    output.to_csv(
        out_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n实验评估完成")
    print(output.to_string(index=False))
    print("\n结果保存：", out_path)

if __name__ == "__main__":
    main()
