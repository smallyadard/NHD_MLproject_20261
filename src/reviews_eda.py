# src/reviews_eda.py
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = ROOT / "data" / "processed" / "reviews_clean.csv"
FIG_DIR = ROOT / "reports" / "figures"
REPORTS_DIR = ROOT / "reports"
TARGET = "points"
KEYWORDS = ["bold", "full-bodied", "light", "crisp", "soft", "tannic", "fruity", "elegant"]


def describe_points(df: pd.DataFrame) -> None:
    print("Thống kê points:")
    print(df[TARGET].describe().round(2).to_string())
    print("\nPhân vị 5% và 95%:", df[TARGET].quantile([0.05, 0.95]).tolist())


def plot_points_hist(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(df[TARGET], bins=21, discrete=True, ax=ax, color="steelblue")
    ax.set_title("Phân bố điểm đánh giá")
    ax.set_xlabel("Points")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "reviews_points_hist.png", dpi=150)
    plt.close(fig)


def plot_price_vs_points(df: pd.DataFrame) -> None:
    sample = df.dropna(subset=["price"]).sample(n=min(20000, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(sample["log_price"], sample[TARGET], alpha=0.1, s=8)
    ax.set_xlabel("log(1 + giá)")
    ax.set_ylabel("Points")
    ax.set_title("Giá và điểm đánh giá (mẫu 20.000 dòng)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "reviews_price_vs_points.png", dpi=150)
    plt.close(fig)

    corr = df[["log_price", TARGET]].corr().iloc[0, 1]
    print(f"\nTương quan Pearson giữa log(giá) và points: {corr:.3f}")


def group_means(df: pd.DataFrame, col: str, top: int = 15) -> pd.DataFrame:
    g = (
        df.groupby(col)
        .agg(n=(TARGET, "size"), mean_points=(TARGET, "mean"), median_price=("price", "median"))
        .sort_values("n", ascending=False)
        .head(top)
        .round(2)
    )
    print(f"\nĐiểm trung bình theo {col} (top {top} theo số mẫu):")
    print(g.to_string())
    return g


def top_words(df: pd.DataFrame, n: int = 25) -> None:
    vec = CountVectorizer(stop_words="english", ngram_range=(1, 1), min_df=5)
    X = vec.fit_transform(df["description"])
    counts = np.asarray(X.sum(axis=0)).ravel()
    top_idx = counts.argsort()[::-1][:n]
    words = [(vec.get_feature_names_out()[i], counts[i]) for i in top_idx]
    print(f"\nTop {n} từ phổ biến trong mô tả:")
    print(pd.DataFrame(words, columns=["từ", "số lần"]).to_string(index=False))


def keyword_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Với mỗi từ khóa: so sánh điểm và log giá của nhóm có từ đó và nhóm không có."""
    text = df["description"].str.lower()
    rows = []
    for kw in KEYWORDS:
        mask = text.str.contains(rf"\b{re.escape(kw)}\b", regex=True)
        rows.append({
            "từ khóa": kw,
            "số mẫu": int(mask.sum()),
            "points (có)": round(df.loc[mask, TARGET].mean(), 2),
            "points (không)": round(df.loc[~mask, TARGET].mean(), 2),
            "log giá (có)": round(df.loc[mask, "log_price"].mean(), 2),
            "log giá (không)": round(df.loc[~mask, "log_price"].mean(), 2),
        })
    result = pd.DataFrame(rows)
    print("\nPhân tích từ khóa cảm quan:")
    print(result.to_string(index=False))
    result.to_csv(REPORTS_DIR / "keyword_analysis.csv", index=False)
    return result


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PROCESSED_PATH)

    describe_points(df)
    plot_points_hist(df)
    plot_price_vs_points(df)
    group_means(df, "country")
    group_means(df, "variety")
    top_words(df)
    keyword_analysis(df)

    print(f"\nĐã lưu biểu đồ vào {FIG_DIR} và bảng vào {REPORTS_DIR}")


if __name__ == "__main__":
    main()