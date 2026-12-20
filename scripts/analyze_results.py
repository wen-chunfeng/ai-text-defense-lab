import pandas as pd

from pathlib import Path
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT
    / "data"
    / "annotation"
    / "human_quality_evaluation.csv"
)

TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"


def main():

    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    df = pd.read_csv(INPUT,encoding="gb18030")

    score_columns = [
        "semantic_preservation",
        "information_completeness",
        "fluency",
        "naturalness",
        "coherence",
    ]

    for column in score_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    summary = (
        df.groupby("group")[score_columns]
        .agg(["mean", "std", "count"])
    )

    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary.to_csv(
        TABLE_DIR / "quality_summary.csv",
        encoding="utf-8-sig",
    )

    means = (
        df.groupby("group")[score_columns]
        .mean()
    )

    ax = means.plot(
        kind="bar",
        figsize=(11, 6),
    )

    ax.set_title("Rewrite Quality Evaluation")
    ax.set_xlabel("Group")
    ax.set_ylabel("Average Score")
    ax.set_ylim(0, 5)

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "quality_comparison.png",
        dpi=200,
    )

    plt.close()

    print("质量评价统计完成")
    print(summary)
    print("输出目录：", TABLE_DIR)
    print("输出目录：", FIGURE_DIR)


if __name__ == "__main__":
    main()