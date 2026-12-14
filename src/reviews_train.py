# src/reviews_train.py
import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = ROOT / "data" / "processed" / "reviews_clean.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

TARGET = "points"
NUM_COLS = ["log_price", "vintage"]
CAT_COLS = ["country", "variety", "taster_name"]
TEXT_COL = "description"
FEATURE_COLS = CAT_COLS + NUM_COLS + [TEXT_COL]
RANDOM_STATE = 42


def build_preprocessor(max_features: int = 5000) -> ColumnTransformer:
    """Tiền xử lý nằm trong pipeline, nên mọi thống kê chỉ học từ tập train của mỗi fold."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = OneHotEncoder(handle_unknown="ignore", min_frequency=20)
    text = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        stop_words="english",
        min_df=5,
    )
    return ColumnTransformer([
        ("num", numeric, NUM_COLS),
        ("cat", categorical, CAT_COLS),
        ("txt", text, TEXT_COL),
    ])


def get_models():
    """Tên tham số có tiền tố 'model__' vì mô hình nằm sau bước 'prep' trong pipeline."""
    return {
        "Ridge": (
            Ridge(),
            {"model__alpha": [0.3, 1.0, 3.0]},
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {"model__max_depth": [None, 20], "model__min_samples_leaf": [1, 5]},
        ),
        "XGBoost": (
            XGBRegressor(
                random_state=RANDOM_STATE,
                objective="reg:squarederror",
                tree_method="hist",
                n_jobs=-1,
            ),
            {
                "model__n_estimators": [200, 400],
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [4, 6],
            },
        ),
    }


def evaluate(y_true, y_pred) -> dict:
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình dự đoán điểm Wine Reviews")
    parser.add_argument("--sample", type=int, default=None,
                        help="Số dòng lấy ngẫu nhiên để chạy thử nhanh (bỏ trống = toàn bộ)")
    parser.add_argument("--cv", type=int, default=5, help="Số fold kiểm định chéo")
    return parser.parse_args()


def main():
    args = parse_args()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PROCESSED_PATH)
    if args.sample:
        df = df.sample(n=args.sample, random_state=RANDOM_STATE)
        print(f"Chạy thử với {len(df)} dòng")

    X = df[FEATURE_COLS]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}\n")

    fitted, rows = {}, []
    for name, (estimator, grid) in get_models().items():
        print(f"--- {name} ---")
        start = time.time()
        pipe = Pipeline([
            ("prep", build_preprocessor()),
            ("model", estimator),
        ])
        search = GridSearchCV(
            pipe,
            grid,
            cv=args.cv,
            scoring="neg_mean_absolute_error",
            n_jobs=1,
            verbose=2,
        )
        search.fit(X_train, y_train)
        elapsed = time.time() - start

        best = search.best_estimator_
        fitted[name] = best
        test_metrics = evaluate(y_test, best.predict(X_test))

        row = {
            "model": name,
            "cv_MAE": round(-search.best_score_, 4),
            **{k: round(v, 4) for k, v in test_metrics.items()},
            "best_params": str(search.best_params_),
            "time_s": round(elapsed, 1),
        }
        rows.append(row)
        print(f"CV MAE = {row['cv_MAE']} | test MAE = {row['MAE']} | {elapsed:.0f}s\n")

    result = pd.DataFrame(rows).sort_values("cv_MAE").reset_index(drop=True)
    print("=== So sánh (chọn theo CV MAE) ===")
    print(result.to_string(index=False))

    result.to_csv(REPORTS_DIR / "reviews_model_comparison.csv", index=False)

    best_name = result.iloc[0]["model"]
    joblib.dump(fitted[best_name], MODELS_DIR / "reviews_best_model.pkl")
    print(f"\nMô hình tốt nhất theo CV: {best_name}")
    print(f"Đã lưu models/reviews_best_model.pkl và reports/reviews_model_comparison.csv")


if __name__ == "__main__":
    main()