# src/reviews_preprocessing.py
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "winemag-data-130k-v2.csv"
PROCESSED_PATH = ROOT / "data" / "processed" / "reviews_clean.csv"

TARGET = "points"
DROP_COLS = ["Unnamed: 0", "taster_twitter_handle", "region_2", "designation"]
CAT_COLS = ["country", "province", "region_1", "variety", "taster_name"]
VINTAGE_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
MAX_YEAR = 2026


def extract_vintage(title: str) -> float:
    """Lấy năm sản xuất từ tên rượu, ví dụ 'Nicosia 2013 Vulkà Bianco' -> 2013."""
    m = VINTAGE_RE.search(str(title))
    if m:
        year = int(m.group(1))
        if 1900 <= year <= MAX_YEAR:
            return float(year)
    return np.nan


def check_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Loại trùng theo (title, description), đồng thời kiểm tra các nhóm trùng có điểm mâu thuẫn không."""
    key = ["title", "description"]
    dup_groups = df[df.duplicated(subset=key, keep=False)].groupby(key)[TARGET]
    n_groups = dup_groups.ngroups
    n_conflict = (dup_groups.nunique() > 1).sum()
    print(f"Số nhóm trùng: {n_groups}")
    print(f"Trong đó số nhóm có điểm khác nhau: {n_conflict}")

    before = len(df)
    df = df.drop_duplicates(subset=key, keep="first")
    print(f"Đã loại {before - len(df)} bản ghi trùng")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    print(f"Số dòng ban đầu: {len(df)}")

    # 1. Loại dòng thiếu nhãn hoặc mô tả (hiện tại = 0, giữ để code an toàn)
    df = df.dropna(subset=[TARGET, "description"])

    # 2. Trích năm sản xuất (cần cột title, nên làm trước khi bỏ title)
    df["vintage"] = df["title"].apply(extract_vintage)

    # 3. Loại trùng theo (title, description), cần cột title
    df = check_duplicates(df)

    # 4. Bỏ các cột không dùng (kể cả title, sau khi đã dùng xong)
    df = df.drop(columns=[c for c in DROP_COLS + ["title"] if c in df.columns])

    # 5. Điền cột phân loại thiếu bằng "Unknown"
    df[CAT_COLS] = df[CAT_COLS].fillna("Unknown")

    # 6. Log giá; giữ NaN, sẽ điền trong pipeline trên tập train
    df["log_price"] = np.log1p(df["price"])

    print(f"Số dòng sau làm sạch: {len(df)}")
    return df.reset_index(drop=True)

def main():
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(RAW_PATH)
    df_clean = clean(raw)
    df_clean.to_csv(PROCESSED_PATH, index=False)
    print(f"\nĐã lưu {PROCESSED_PATH}")
    print(f"Tỷ lệ năm sản xuất thiếu: {df_clean['vintage'].isnull().mean():.2%}")
    print(f"Tỷ lệ giá thiếu: {df_clean['price'].isnull().mean():.2%}")


if __name__ == "__main__":
    main()