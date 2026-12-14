# src/reviews_inspect.py
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "winemag-data-130k-v2.csv"


def main():
    df = pd.read_csv(RAW_PATH)

    print("=== Kích thước ===")
    print(df.shape)

    print("\n=== Kiểu dữ liệu từng cột ===")
    print(df.dtypes)

    print("\n=== Số giá trị thiếu từng cột ===")
    print(df.isnull().sum())

    print("\n=== Thống kê điểm points ===")
    print(df["points"].describe())

    print("\n=== Số bản ghi trùng hoàn toàn ===")
    print(df.duplicated().sum())

    print("\n=== Số bản ghi trùng theo (title, description) ===")
    print(df.duplicated(subset=["title", "description"]).sum())

    print("\n=== 3 dòng đầu ===")
    print(df.head(3).T)


if __name__ == "__main__":
    main()