import json
from pathlib import Path
import seaborn as sns
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
METRICS_PATH = OUT / "metrics.json"

def savefig(name):
    p = OUT / name
    plt.tight_layout()
    plt.savefig(p, dpi=150)
    plt.close()

def main():
    DATASET = "flights"
    if DATASET == "tips":
        df = sns.load_dataset("tips")
        sns.histplot(df["total_bill"]); savefig("total_bill_hist.png")
        sns.scatterplot(data=df, x="total_bill", y="tip", hue="time"); savefig("bill_vs_tip.png")
        summary = {"rows": int(len(df)), "cols": list(df.columns)}
    elif DATASET == "titanic":
        df = sns.load_dataset("titanic")
        sns.countplot(data=df, x="survived"); savefig("survived_count.png")
        sns.boxplot(data=df, x="class", y="age"); savefig("age_by_class.png")
        summary = {"rows": int(len(df)), "cols": list(df.columns), "missing_age": int(df["age"].isna().sum())}
    elif DATASET == "flights":
        df = sns.load_dataset("flights")
        sns.lineplot(data=df, x="year", y="passengers"); savefig("passengers_by_year.png")
        pivot = df.pivot(index="month", columns="year", values="passengers")
        sns.heatmap(pivot); savefig("heatmap_month_year.png")
        summary = {"rows": int(len(df)), "cols": list(df.columns)}
    else:
        raise ValueError("Unknown DATASET")

    METRICS_PATH.write_text(json.dumps(summary, indent=2))
    print(summary)

if __name__ == "__main__":
    main()
