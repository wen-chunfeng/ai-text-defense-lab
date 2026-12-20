
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]

TABLES = ROOT / "results/tables"
FIGURES = ROOT / "results/figures"

FIGURES.mkdir(parents=True, exist_ok=True)

def save_baseline():
    human = pd.read_csv(
        TABLES / "human_scores.csv"
    )

    ai = pd.read_csv(
        TABLES / "ai_scores.csv"
    )

    human["group"] = "Human"
    ai["group"] = "AI"

    df = pd.concat(
        [human, ai],
        ignore_index=True
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    for group in ["Human", "AI"]:
        values = df.loc[
            df["group"] == group,
            "D1_ai_prob"
        ].dropna()

        ax.hist(
            values,
            bins=15,
            alpha=0.5,
            density=True,
            label=group
        )

    ax.set_title("D1 Baseline Score Distribution")
    ax.set_xlabel("AI Probability")
    ax.set_ylabel("Density")
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        FIGURES / "fig1_baseline.png",
        dpi=200
    )
    plt.close(fig)

def save_transform_comparison():
    files = {
        "R0": "ai_scores.csv",
        "R1": "ai_R1_scores.csv",
        "R2": "ai_R2_scores.csv",
        "R3": "ai_R3_scores.csv"
    }

    frames = []

    for group, filename in files.items():
        path = TABLES / filename

        if not path.exists():
            continue

        df = pd.read_csv(path)

        if "D1_ai_prob" not in df:
            continue

        df["group"] = group
        frames.append(df)

    if not frames:
        return

    data = pd.concat(frames)

    order = ["R0", "R1", "R2", "R3"]

    values = [
        data.loc[
            data["group"] == group,
            "D1_ai_prob"
        ].dropna().to_numpy()
        for group in order
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.boxplot(
        values,
        tick_labels=order
    )

    ax.set_title("AI Text Transformation Comparison")
    ax.set_xlabel("Experiment Group")
    ax.set_ylabel("D1 AI Probability")

    fig.tight_layout()
    fig.savefig(
        FIGURES / "fig2_transform.png",
        dpi=200
    )
    plt.close(fig)

def save_roc():
    df = pd.read_csv(
        TABLES / "base_scores.csv"
    )

    df = df.dropna(
        subset=["D1_ai_prob", "label"]
    )

    y = (df["label"] == "ai").astype(int)

    fpr, tpr, _ = roc_curve(
        y,
        df["D1_ai_prob"]
    )

    fig, ax = plt.subplots(figsize=(6, 6))

    ax.plot(fpr, tpr, label="D1")

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random"
    )

    ax.set_title("ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        FIGURES / "fig4_roc.png",
        dpi=200
    )
    plt.close(fig)

def save_watermark():
    path = TABLES / "watermark_results.jsonl"

    if not path.exists():
        print("跳过水印图：结果文件不存在")
        return

    df = pd.read_json(
        path,
        lines=True
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    for group in ["WM0", "WM1"]:
        values = df.loc[
            df["group"] == group,
            "z_score"
        ]

        ax.hist(
            values,
            bins=10,
            alpha=0.5,
            label=group
        )

    ax.set_title("Watermark Z-score Distribution")
    ax.set_xlabel("Z-score")
    ax.set_ylabel("Count")
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        FIGURES / "fig5_watermark.png",
        dpi=200
    )
    plt.close(fig)

def main():
    save_baseline()
    save_transform_comparison()
    save_roc()
    save_watermark()

    print("图表生成完成")
    print("目录：", FIGURES)

if __name__ == "__main__":
    main()
