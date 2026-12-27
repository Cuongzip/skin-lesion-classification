# Phân loại tổn thương da từ ảnh soi da và chọn ngưỡng chuyển khám chuyên khoa

## Tổng quan

Dự án xây dựng hệ thống phân loại 8 nhóm tổn thương da từ ảnh soi da (dermoscopy) và khuyến nghị chuyển khám chuyên khoa cho tuyến y tế cơ sở. Bộ dữ liệu gồm `25.331` ảnh RGB kích thước `224x224` từ ISIC 2019, chia thành nhóm cần chuyển khám (`MEL`, `BCC`, `SCC`, `AK`) và nhóm lành tính (`NV`, `BKL`, `VASC`, `DF`).

Các thành phần chính của hệ thống:

- Giữ nguyên phân hoạch theo mã tổn thương (`lesion_id`) với `train = 20.308`, `val = 2.448`, `test = 2.575` nhằm tránh rò rỉ ảnh cùng một tổn thương giữa các tập.
- Xử lý mất cân bằng lớp `53,9:1` (`NV` so với `DF`), tinh chỉnh 3 thế hệ mạng học sâu (`EfficientNet-B0`, `ConvNeXt-Tiny`, `ResNet-50`) kết hợp tùy chọn siêu dữ liệu bệnh nhân (`age_approx`, `sex`, `anatom_site_general`), tăng cường đối xứng `TTA 4x` và hiệu chỉnh xác suất bằng Temperature Scaling (`T* = 0,974349`) trên `val`.
- Cộng xác suất đã hiệu chỉnh của 4 lớp ác tính và tiền ác tính để khóa ngưỡng chuyển khám (`tau* = 0,323234`) trên `val` đạt độ nhạy tối thiểu `0,90`, sau đó đánh giá một lần trên `test` kèm khoảng tin cậy 95% theo cụm tổn thương (Cluster Bootstrap `B = 2.000`).
- Ứng dụng Streamlit hiển thị Top-3 chẩn đoán khả dĩ kèm phân phối 8 lớp đã hiệu chỉnh, bản đồ chú ý Grad-CAM, trạng thái khuyến nghị chuyển khám, tùy chọn phân đoạn Mini U-Net và cảnh báo ảnh ngoài phân phối (OOD).

> **Lưu ý y tế:** Công cụ này chỉ phục vụ mục đích nghiên cứu hỗ trợ sàng lọc trên ảnh soi da (dermoscopy), chưa được kiểm định lâm sàng trên quần thể da châu Á và không thay thế chẩn đoán của bác sĩ chuyên khoa hoặc mô bệnh học.

## Cấu trúc dự án

```text
skin-lesion-classification/
├── README.md                 # Tổng quan dự án, hướng dẫn cài đặt và tái lập thực nghiệm
├── requirements.txt          # Khai báo thư viện Python 3.10+ và cận phiên bản tương thích
├── pyproject.toml            # Cấu hình ruff (lint/format) và mypy (kiểm tra kiểu tĩnh)
├── pytest.ini                # Cấu hình phạm vi tìm test và marker slow
├── .gitignore                # Loại trừ dữ liệu thô, embeddings, trọng số và khóa bí mật
├── data/
│   ├── README.md             # Từ điển dữ liệu 9 cột, lệnh tải và trích dẫn CC BY-NC 4.0
│   ├── raw/                  # Dữ liệu gốc (images/<split>/<class>/, masks/<split>/<class>/, labels.csv)
│   ├── processed/            # Siêu dữ liệu đã tiền xử lý và ảnh cắt ROI
│   └── embeddings/           # Bộ nhớ đệm vector đặc trưng đóng băng (.npz)
├── notebooks/                # Chuỗi 5 notebook từ khám phá dữ liệu đến phân đoạn mở rộng
├── scripts/                  # Script chạy thực nghiệm GPU đối chứng rò rỉ và tác động EDA
├── src/                      # Mã nguồn lõi cho kiểm định dữ liệu, tiền xử lý, huấn luyện và đánh giá
├── tests/                    # Bộ kiểm thử đơn vị và kiểm định toàn vẹn dữ liệu
├── models/                   # Trọng số mô hình (.pt), logits (.npz) và cấu hình hiệu chỉnh/ngưỡng (.json)
├── app/                      # Ứng dụng demo hỗ trợ sàng lọc Streamlit và bộ ca mẫu
└── reports/                  # Biểu đồ, bảng đánh giá, tài liệu kỹ thuật, slide và Model Card
```

## Cài đặt

### Yêu cầu

- Python `3.10` đến `3.12` (khuyến nghị `3.12` để tương thích đầy đủ bánh xe `numpy<2.1.0`).
- CPU dùng cho phân tích dữ liệu, mô hình cơ sở dạng bảng và đặc trưng đóng băng, đánh giá bảng biểu, chạy kiểm thử và khởi chạy ứng dụng Streamlit.
- GPU CUDA (như NVIDIA RTX hoặc Google Colab / Kaggle T4) dùng để trích xuất vector đặc trưng đóng băng và tinh chỉnh các kiến trúc mạng học sâu.

### Tạo môi trường ảo và cài thư viện (Windows PowerShell)

Chạy từ thư mục gốc của dự án:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu chỉ cần môi trường CPU gọn nhẹ để đánh giá và chạy ứng dụng demo trên máy không có GPU, cài bánh xe PyTorch CPU trước khi cài phần còn lại:

```powershell
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0" "torchvision>=0.17.0"
pip install -r requirements.txt
```

### Chuẩn bị dữ liệu, embeddings và trọng số mô hình

1. **Tải bộ dữ liệu ISIC 2019 (`data/raw/`):** chạy từ thư mục gốc dự án để tải bộ [ISIC 2019 Preprocessed, Leakage-Free Split](https://www.kaggle.com/datasets/sudarsan007r/isic-2019-preprocessed-leakage-free-split) (`~0,35 GB`) và tự động kiểm định `25.331` cặp ảnh/mặt nạ (`train = 20.308`, `val = 2.448`, `test = 2.575`), đúng `9` cột `labels.csv` và không trùng `lesion_id`:

```powershell
# Tải tự động (ưu tiên kagglehub, tự chuyển sang Kaggle CLI nếu cần) và kiểm định toàn vẹn
python -m src.data.download_data

# Chỉ kiểm định khi đã giải nén sẵn dữ liệu vào data/raw/
python -m src.data.download_data --verify-only
```

Nếu dùng Kaggle CLI, đặt khóa API cá nhân tại `%USERPROFILE%\.kaggle\kaggle.json` và không đưa tệp khóa vào Git. Xem chi tiết tại [data/README.md](data/README.md).

2. **Bố trí hoặc trích xuất `data/embeddings/`:** sao chép các tệp đệm `mobilenetv3_large_100_{train,val,test}.npz`, `efficientnet_b0_{train,val,test}.npz`, `convnext_tiny_{train,val,test}.npz` từ kho lưu trữ trọng số của nhóm vào `data/embeddings/`, hoặc trích xuất lại trực tiếp từ `data/raw/`:

```powershell
python -m src.features.extract_embeddings --backbones mobilenetv3_large_100 efficientnet_b0 convnext_tiny --splits train val test
```

3. **Bố trí trọng số và cấu hình trong `models/`:** tải gói trọng số phát hành của nhóm (không lưu trong Git) và giải nén trực tiếp vào `models/` sao cho có đủ các tệp sau:
   - Trọng số mô hình chính: `convnext_multimodal_best.pt`, `effb0_multimodal_best.pt`, `w3_3_effb0_weighted_sampler.pt`, `resnet50_multimodal_best.pt`, `mini_unet.pt`.
   - Bộ tiền xử lý và cổng OOD khớp trên `train`: `metadata_preprocessor.joblib`, `ood_detector.npz`, `ood_detector_meta.json`.
   - Cấu hình và logits đã khóa: `calibration_temp.json`, `referral_config.json`, `val_logits.npz`, `test_logits.npz`.

## Tái lập thực nghiệm và thứ tự chạy notebook

### Chạy chuỗi 5 notebook theo đúng thứ tự

Thực thi lần lượt từng notebook từ đầu đến cuối trong `.venv`:

1. `notebooks/01_eda.ipynb`: kiểm toán chất lượng dữ liệu, phân bố theo nguồn bệnh viện (`HAM`, `BCN`, `MSK`), vị trí giải phẫu (`palms/soles`), phân tích mặt nạ và UMAP kép.
2. `notebooks/02_features.ipynb`: kiểm định rò rỉ dữ liệu, đối chứng 4 tầng đặc trưng (`FE-1` đến `FE-4`), cắt ROI theo mặt nạ và mô hình cơ sở trên `val`.
3. `notebooks/03_models.ipynb`: đối chứng xử lý lệch lớp, tinh chỉnh 2 giai đoạn 3 thế hệ kiến trúc, `TTA 4x`, hiệu chỉnh Temperature Scaling và đối chứng 2x2 (Không EDA không tinh chỉnh, Không EDA có tinh chỉnh, Có EDA không tinh chỉnh, Có EDA có tinh chỉnh) cho 3 kiến trúc CNN (`EfficientNet-B0`, `ResNet-50`, `ConvNeXt-Tiny`) cùng bảng chi tiết 26 cấu hình trên `val` (`reports/tables/eda_vs_no_eda_comparison.csv`, `reports/figures/eda_vs_no_eda_comparison.png`, `reports/figures/eda_vs_no_eda_comparison_macro_f1.png`).
4. `notebooks/04_error_analysis.ipynb`: đánh giá chính trên tập `test`, khoảng tin cậy 95% Cluster Bootstrap, phân tích tối thiểu `30` ca lỗi kèm Grad-CAM, đánh giá phân tầng và kiểm thử ảnh gốc chưa tiền xử lý.
5. `notebooks/05_bonus_unet_segmentation.ipynb`: huấn luyện và đánh giá Mini U-Net tự động phân đoạn, cắt ROI và so sánh trên `test`.

### Lệnh tái lập đánh giá và đối chứng từ dòng lệnh

```powershell
# Đánh giá chính trên tập test từ logits và ngưỡng chuyển khám đã khóa trên val
python -m src.evaluation.evaluate_test

# Chạy đối chứng rò rỉ chia ngẫu nhiên theo ảnh trên GPU (cần CUDA; thêm --allow-cpu nếu chỉ kiểm thử)
python scripts/run_sp9_leaky_efficientnet_gpu.py --num-workers 2 --seed 42

# Chạy hoặc nối tiếp đối chứng 2x2 trên val, xuất bảng 26 dòng và 2 biểu đồ 300 dpi (Balanced Accuracy và Macro-F1; cần CUDA)
python scripts/run_eda_vs_no_eda_gpu.py --num-workers 2 --seed 42

# Tái lập hoàn toàn từ đầu cả nhánh CPU lẫn toàn bộ 19 lượt CNN (không tái dùng CSV cũ hoặc checkpoint đã lưu)
python scripts/run_eda_vs_no_eda_gpu.py --recompute-cpu --no-resume --num-workers 2 --seed 42

# Chạy riêng một kiến trúc CNN (thêm --only-raw-tuning để chạy riêng nhánh Không EDA + Tinh chỉnh) và tự động tái dùng checkpoint khớp protocol đã lưu
python scripts/run_eda_vs_no_eda_gpu.py --only-cnn-run --only-raw-tuning --backbones efficientnet_b0 --num-workers 2 --seed 42
```

Lưu ý tái lập: khi truyền `--allow-custom-splits` hoặc bộ dữ liệu khác phân hoạch chuẩn `20.308 / 2.448 / 2.575`, script tự động tắt tái dùng CSV cũ để tránh trộn dữ liệu khác nguồn; để buộc tính lại hoàn toàn từ đầu trên bộ dữ liệu chuẩn, truyền tường minh `--recompute-cpu` và `--no-resume`. Hai biểu đồ chính 300 dpi được xuất tại `reports/figures/eda_vs_no_eda_comparison.png` (Balanced Accuracy) và `reports/figures/eda_vs_no_eda_comparison_macro_f1.png` (Macro-F1, có thể đổi bằng `--macro-f1-figure-path`).

## Khởi chạy ứng dụng demo hỗ trợ sàng lọc

Đảm bảo đã bố trí đủ trọng số và tệp cấu hình trong `models/` (ứng dụng vẫn chạy được ở chế độ dự phòng mẫu nếu thiếu một số tệp, nhưng cần đủ bộ `models/` để suy luận ảnh tải lên mới), sau đó chạy từ thư mục gốc dự án:

```powershell
streamlit run app/streamlit_app.py
```

Trình duyệt sẽ mở tại `http://localhost:8501`, hỗ trợ chọn `10` ca mẫu từ tập `test` (gồm cả ảnh ngoài phân phối OOD) hoặc tải lên ảnh `.jpg`/`.png` kèm tùy chọn nhập tuổi, giới tính và vị trí giải phẫu.

## Kiểm thử và kiểm tra chất lượng mã nguồn

```powershell
# Kiểm tra định dạng, lint và kiểu tĩnh
ruff check src tests app/streamlit_app.py scripts
ruff format --check src tests app/streamlit_app.py scripts
mypy src app/streamlit_app.py scripts

# Chạy nhanh bộ unit test
pytest -m "not slow"

# Chạy toàn bộ test, bao gồm kiểm định header trên đủ 25.331 cặp ảnh và mặt nạ
pytest
```

## Giấy phép dữ liệu

Bộ dữ liệu phát hành theo giấy phép **CC BY-NC 4.0** (chỉ sử dụng phi thương mại), tổng hợp từ các nguồn ISIC 2019, HAM10000 (Tschandl et al.), BCN_20000 (Combalia et al.) và MSK (Codella et al.).
