# Phân loại tổn thương da từ ảnh soi da và chọn ngưỡng chuyển khám chuyên khoa

## Tổng quan

Dự án xây dựng mô hình phân loại 8 nhóm tổn thương da từ ảnh soi da (dermoscopy) và đưa ra khuyến nghị chuyển khám chuyên khoa cho tuyến y tế cơ sở. Dữ liệu gồm `25.331` ảnh RGB kích thước `224x224` từ bộ ISIC 2019, chia thành nhóm cần chuyển khám (`MEL`, `BCC`, `SCC`, `AK`) và nhóm lành tính (`NV`, `BKL`, `VASC`, `DF`).

Các thành phần chính của hệ thống:

- Giữ nguyên phân hoạch theo mã tổn thương (`lesion_id`) nhằm tránh rò rỉ ảnh cùng một tổn thương giữa `train`, `val` và `test`.
- Xử lý mất cân bằng lớp `53,9:1` (`NV` so với `DF`), tinh chỉnh mô hình thị giác kết hợp tùy chọn siêu dữ liệu bệnh nhân (`age_approx`, `sex`, `anatom_site_general`) và hiệu chỉnh xác suất bằng Temperature Scaling trên `val`.
- Cộng xác suất đã hiệu chỉnh của 4 lớp ác tính và tiền ác tính để chọn ngưỡng chuyển khám trên `val` đạt độ nhạy tối thiểu `0,90`, sau đó đánh giá trên `test` kèm khoảng tin cậy 95% theo cụm tổn thương.
- Ứng dụng Streamlit hiển thị Top-3 dự đoán, bản đồ chú ý Grad-CAM, trạng thái khuyến nghị chuyển khám và cảnh báo ảnh ngoài phân phối.

> **Lưu ý y tế:** Công cụ này chỉ phục vụ mục đích nghiên cứu hỗ trợ sàng lọc trên ảnh soi da (dermoscopy), chưa được kiểm định lâm sàng trên quần thể da châu Á và không thay thế chẩn đoán của bác sĩ chuyên khoa hoặc mô bệnh học.

## Cấu trúc dự án

```text
skin-lesion-classification/
├── README.md                 # Project overview and setup instructions
├── requirements.txt          # Python 3.10+ dependencies
├── pytest.ini                # Pytest discovery and slow test marker config
├── .gitignore                # Excludes raw data, embeddings, weights, and local secrets
├── data/
│   ├── README.md             # Data dictionary, download instructions, and CC BY-NC 4.0 credits
│   ├── raw/                  # Raw dataset (images/<split>/<class>/, masks/<split>/<class>/, labels.csv)
│   ├── processed/            # Preprocessed metadata and ROI crops
│   └── embeddings/           # Cached feature vectors from frozen backbones
├── notebooks/                # Exploration, training, and error analysis notebooks
├── src/                      # Core modules for data checks, preprocessing, training, and evaluation
├── tests/                    # Automated unit and dataset integrity tests
├── models/                   # Saved checkpoints and calibration/threshold configs
├── app/                      # Streamlit demo application
└── reports/                  # Figures, evaluation tables, and model card
```

## Cài đặt

### Yêu cầu

- Python `3.10` trở lên.
- CPU dùng cho phân tích dữ liệu, huấn luyện mô hình trên siêu dữ liệu, đánh giá kết quả và chạy ứng dụng Streamlit.
- GPU (như Colab hoặc Kaggle T4) dùng để tinh chỉnh các kiến trúc mạng sâu và trích xuất vector đặc trưng.

### Tạo môi trường ảo và cài thư viện (Windows PowerShell)

Chạy từ thư mục gốc của dự án:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Chuẩn bị dữ liệu

Chạy lệnh sau từ thư mục gốc dự án (sau khi kích hoạt `.venv`) để tải bộ dữ liệu [ISIC 2019 Preprocessed, Leakage-Free Split](https://www.kaggle.com/datasets/sudarsan007r/isic-2019-preprocessed-leakage-free-split) (`~0,35 GB`) vào `data/raw/` và tự động kiểm định `25.331` cặp ảnh/mặt nạ (`train = 20.308`, `val = 2.448`, `test = 2.575`), đúng `9` cột `labels.csv` và không trùng `lesion_id` giữa các tập:

```powershell
# Tải tự động (ưu tiên kagglehub, tự chuyển sang Kaggle CLI nếu cần) và kiểm định toàn vẹn
python -m src.data.download_data

# Chỉ kiểm định khi đã giải nén sẵn dữ liệu vào data/raw/
python -m src.data.download_data --verify-only
```

Nếu dùng Kaggle CLI, đặt khóa API cá nhân tại `%USERPROFILE%\.kaggle\kaggle.json` và không đưa tệp khóa vào Git. Xem chi tiết từ điển `9` cột, phân bố `8` lớp và lệnh chạy trên Google Colab hoặc Kaggle Notebook tại [data/README.md](data/README.md).

### Kiểm thử

Chạy kiểm thử tự động cho cấu hình, hàm cố định `seed = 42` và bộ kiểm định dữ liệu:

```powershell
# Chạy nhanh bộ unit test
pytest -m "not slow"

# Chạy toàn bộ test, bao gồm kiểm định header trên đủ 25.331 cặp ảnh và mặt nạ
pytest
```

## Giấy phép dữ liệu

Bộ dữ liệu phát hành theo giấy phép **CC BY-NC 4.0** (chỉ sử dụng phi thương mại), tổng hợp từ các nguồn ISIC 2019, HAM10000 (Tschandl et al.), BCN_20000 (Combalia et al.) và MSK (Codella et al.).
