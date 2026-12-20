import pandas as pd, seaborn as sns, matplotlib.pyplot as plt

SCORE_COLS = ["D1_hc3_ai_prob", "D2_aigc_v3_ai_prob", "D3_ppl_ai_score"]

groups = {"R0": "results/tables/ai_scores.csv",
          "R1": "results/tables/ai_R1_scores.csv",
          "R2": "results/tables/ai_R2_scores.csv",
          "R3": "results/tables/ai_R3_scores.csv"}
frames = []
for g, p in groups.items():
    try:
        df = pd.read_csv(p); df["group"] = g; frames.append(df)
    except FileNotFoundError:
        print("skip", p)
all_df = pd.concat(frames)

long = all_df.melt(id_vars=["group"], value_vars=SCORE_COLS,
                   var_name="detector", value_name="ai_score")

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
for ax, col in zip(axes, SCORE_COLS):
    sns.barplot(data=long[long.detector == col], x="group", y="ai_score", ax=ax, errorbar="sd")
    ax.axhline(0.5, ls="--", c="red", lw=1); ax.set_title(col); ax.set_ylim(0, 1)
plt.tight_layout(); plt.savefig("report/figs/fig1_evasion_compare.png", dpi=200)
print("saved fig1")

human = pd.read_csv("results/tables/human_scores.csv")
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, col in zip(axes, SCORE_COLS):
    for df, lab, c in [(human, "human", "green"),
                       (all_df[all_df.group == "R0"], "AI raw", "red"),
                       (all_df[all_df.group == "R1"], "AI paraphrased", "orange")]:
        if col in df.columns:
            sns.histplot(df[col].dropna(), stat="density", kde=True, label=lab, color=c, alpha=.4, ax=ax)
    ax.set_title(col); ax.legend()
plt.tight_layout(); plt.savefig("report/figs/fig2_distribution_overlap.png", dpi=200)
print("saved fig2")