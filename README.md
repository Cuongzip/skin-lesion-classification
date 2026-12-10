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
├── .gitignore                # Excludes raw data, embeddings, weights, and local secrets
├── data/
│   ├── raw/                  # Raw dataset (images/<split>/<class>/, masks/<split>/<class>/, labels.csv)
│   ├── processed/            # Preprocessed metadata and ROI crops
│   └── embeddings/           # Cached feature vectors from frozen backbones
├── notebooks/                # Exploration, training, and error analysis notebooks
├── src/                      # Core modules for data checks, preprocessing, training, and evaluation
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

Tải bộ dữ liệu [ISIC 2019 Preprocessed, Leakage-Free Split](https://www.kaggle.com/datasets/sudarsan007r/isic-2019-preprocessed-leakage-free-split) (`~0,35 GB`, gồm `20.308` ảnh `train`, `2.448` ảnh `val` và `2.575` ảnh `test`) và giải nén vào thư mục `data/raw/` sao cho có đủ `images/`, `masks/` và `labels.csv`.

## Giấy phép dữ liệu

Bộ dữ liệu phát hành theo giấy phép **CC BY-NC 4.0** (chỉ sử dụng phi thương mại), tổng hợp từ các nguồn ISIC 2019, HAM10000 (Tschandl et al.), BCN_20000 (Combalia et al.) và MSK (Codella et al.).
