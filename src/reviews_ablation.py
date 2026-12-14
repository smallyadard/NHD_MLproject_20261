# src/reviews_ablation.py
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.reviews_train import FEATURE_COLS, PROCESSED_PATH, RANDOM_STATE, TARGET, evaluate

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"

ORIGIN_COLS = ["country", "variety", "taster_name"]
MARKET_COLS = ["log_price", "vintage"]
TEXT_COL = "description"
ALPHA = 1.0
MAX_FEATURES = 5000  # phải khớp với giá trị dùng trong reviews_train.py

# Mỗi cấu hình là tập các nhóm đặc trưng đưa vào mô hình
CONFIGS = {
    "A: chỉ xuất xứ/giống/người nếm": {"origin"},
    "B: chỉ giá/năm": {"market"},
    "C: chỉ mô tả văn bản": {"text"},
    "D: tất cả": {"origin", "market", "text"},
    "D bỏ xuất xứ/giống/người nếm": {"market", "text"},
    "D bỏ giá/năm": {"origin", "text"},
    "D bỏ mô tả văn bản": {"origin", "market"},
}


def build_preprocessor(groups: set, max_features: int = MAX_FEATURES) -> ColumnTransformer:
    """Chỉ đưa vào các nhóm trong `groups`. Mọi bước fit nằm trong pipeline nên chỉ học từ tập train."""
    transformers = []
    if "market" in groups:
        numeric = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
        transformers.append(("num", numeric, MARKET_COLS))
    if "origin" in groups:
        transformers.append((
            "cat",
            OneHotEncoder(handle_unknown="ignore", min_frequency=20),
            ORIGIN_COLS,
        ))
    if "text" in groups:
        transformers.append((
            "txt",
            TfidfVectorizer(max_features=max_features, ngram_range=(1, 2),
                            stop_words="english", min_df=5),
            TEXT_COL,
        ))
    return ColumnTransformer(transformers)  # remainder="drop": cột không dùng bị bỏ


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PROCESSED_PATH)

    X = df[FEATURE_COLS]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    rows = []
    for name, groups in CONFIGS.items():
        pipe = Pipeline([
            ("prep", build_preprocessor(groups)),
            ("model", Ridge(alpha=ALPHA)),
        ])
        pipe.fit(X_train, y_train)
        metrics = evaluate(y_test, pipe.predict(X_test))
        n_features = pipe.named_steps["prep"].transform(X_test.head(1)).shape[1]

        rows.append({
            "config": name,
            "n_features": n_features,
            **{k: round(v, 4) for k, v in metrics.items()},
        })
        print(f"{name:35s} | features={n_features:5d} | R2={metrics['R2']:.4f}")

    result = pd.DataFrame(rows)
    full_r2 = result.loc[result["config"] == "D: tất cả", "R2"].item()
    result["delta_R2_vs_full"] = (result["R2"] - full_r2).round(4)

    print("\n=== Bảng ablation (Ridge, alpha=1.0, tập test) ===")
    print(result.to_string(index=False))

    result.to_csv(REPORTS_DIR / "reviews_ablation.csv", index=False)
    print(f"\nĐã lưu {REPORTS_DIR / 'reviews_ablation.csv'}")


if __name__ == "__main__":
    main()