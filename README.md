# Dự đoán chất lượng rượu vang bằng học máy

## Cài đặt

### Yêu cầu

- Python 3.10 trở lên
- Git (nếu clone từ GitHub)
- Kết nối Internet để tải dữ liệu

### 1. Tải mã nguồn

```bash
git clone https://github.com/smallyadard/NHD_MLproject_20261.git
cd NHD_MLproject_20261/wine_quality_prediction
```

Hoặc tải file nén từ GitHub, giải nén, rồi mở terminal tại thư mục `wine_quality_prediction`.

### 2. Tạo và kích hoạt môi trường ảo

Windows (PowerShell):

```powershell
python -m venv venv
venv\Scripts\activate
```

macOS / Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

Khi kích hoạt thành công, đầu dòng lệnh có tiền tố `(venv)`.

### 3. Cài thư viện

```bash
pip install -r requirements.txt
```

### 4. Chuẩn bị dữ liệu

- **Wine Quality:** tự động tải khi chạy `python -m src.data_preprocessing`. Nếu không tải được, tải thủ công hai file `winequality-red.csv` và `winequality-white.csv` từ [UCI](https://archive.ics.uci.edu/dataset/186/wine+quality) và đặt vào `data/raw/`.
- **Wine Reviews:** tải `winemag-data-130k-v2.csv` từ [Kaggle](https://www.kaggle.com/datasets/zynicide/wine-reviews) và đặt vào `data/raw/`.

## Chạy chương trình

Chạy tất cả lệnh từ thư mục `wine_quality_prediction`, với môi trường ảo đã kích hoạt. Thứ tự chạy quan trọng vì mỗi bước dùng file do bước trước tạo ra.

### Bài toán 1: Wine Quality (khoảng 2 đến 3 phút)

```bash
python -m src.data_preprocessing
python -m src.eda
python -m src.train
python -m src.evaluate
```

Kết quả: `models/best_model.pkl`, `models/scaler.pkl`, `reports/model_comparison.csv`, và biểu đồ trong `reports/figures/`.

### Giao diện dự đoán

Chạy sau khi đã hoàn thành bài toán 1:

```bash
streamlit run app/streamlit_app.py
```

Trình duyệt tự mở tại `http://localhost:8501`. Nhập 11 chỉ số hóa học, chọn loại rượu, rồi nhấn **Dự đoán**.

### Bài toán 2: Wine Reviews

```bash
python -m src.reviews_preprocessing
python -m src.reviews_eda
python -m src.reviews_keyword_control
python -m src.reviews_train
python -m src.reviews_ablation
```

> **Lưu ý:** `src.reviews_train` chạy đầy đủ mất khoảng 4 đến 5 giờ, chủ yếu do Random Forest. Nên chạy thử trước với mẫu nhỏ:
>
> ```bash
> python -m src.reviews_train --sample 20000
> ```
>
> Chạy đầy đủ nên thực hiện khi không dùng máy cho việc khác và cắm sạc.
