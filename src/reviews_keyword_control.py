# src/reviews_keyword_control.py
import re
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = ROOT / "data" / "processed" / "reviews_clean.csv"
REPORTS_DIR = ROOT / "reports"
KEYWORDS = ["bold", "full-bodied", "light", "crisp", "soft", "tannic", "fruity", "elegant"]


def top_or_other(s: pd.Series, n: int) -> pd.Series:
    keep = s.value_counts().head(n).index
    return s.where(s.isin(keep), "Other")


def add_keyword_columns(df: pd.DataFrame) -> pd.DataFrame:
    text = df["description"].str.lower()
    for kw in KEYWORDS:
        col = "kw_" + re.sub(r"[^a-z]", "_", kw)
        df[col] = text.str.contains(rf"\b{re.escape(kw)}\b", regex=True).astype(int)
    return df


def main():
    df = pd.read_csv(PROCESSED_PATH)
    # Bỏ dòng thiếu giá để mọi mô hình dùng cùng một tập mẫu
    df = df.dropna(subset=["log_price"]).copy()
    df["country_g"] = top_or_other(df["country"], 15)
    df["variety_g"] = top_or_other(df["variety"], 30)
    df["taster_g"] = top_or_other(df["taster_name"], 20)
    df = add_keyword_columns(df)
    print(f"Số mẫu dùng trong phân tích: {len(df)}")

    base_formula = "points ~ log_price + C(country_g) + C(variety_g) + C(taster_g)"
    base = smf.ols(base_formula, data=df).fit()
    print(f"R² mô hình nền (giá + xuất xứ + giống nho): {base.rsquared:.4f}")

    rows = []
    for kw in KEYWORDS:
        col = "kw_" + re.sub(r"[^a-z]", "_", kw)
        raw = smf.ols(f"points ~ {col}", data=df).fit()
        adj = smf.ols(f"{base_formula} + {col}", data=df).fit()
        rows.append({
            "từ khóa": kw,
            "số mẫu": int(df[col].sum()),
            "hệ số thô": round(raw.params[col], 3),
            "hệ số sau kiểm soát": round(adj.params[col], 3),
            "p-value sau kiểm soát": f"{adj.pvalues[col]:.2e}",
            "R² tăng thêm": round(adj.rsquared - base.rsquared, 5),
        })

    result = pd.DataFrame(rows)
    print("\nTác động của từ khóa sau khi kiểm soát giá và xuất xứ:")
    print(result.to_string(index=False))
    result.to_csv(REPORTS_DIR / "keyword_adjusted.csv", index=False)
    print(f"\nĐã lưu {REPORTS_DIR / 'keyword_adjusted.csv'}")


if __name__ == "__main__":
    main()