# Phân loại tổn thương da từ ảnh soi da và chọn ngưỡng chuyển khám chuyên khoa

## Tổng quan

Dự án xây dựng quy trình phân loại 8 nhóm tổn thương da từ ảnh soi da (dermoscopy) và khuyến nghị chuyển khám chuyên khoa cho tuyến y tế cơ sở trên bộ dữ liệu ISIC 2019 (`25.331` ảnh RGB `224x224`), chia thành nhóm cần chuyển khám (`MEL`, `BCC`, `SCC`, `AK`) và nhóm lành tính (`NV`, `BKL`, `VASC`, `DF`).

Các nguyên tắc và thành phần chính:

- Giữ nguyên phân hoạch theo mã tổn thương (`lesion_id`) với `train = 20.308`, `val = 2.448`, `test = 2.575` và gán cụm đơn lẻ (`singleton_<image>`) cho `2.084` ảnh khuyết mã nhằm tránh rò rỉ dữ liệu.
- Xử lý lệch lớp `53,87:1` (`NV` so với `DF`), tinh chỉnh hai giai đoạn trên ba họ kiến trúc (`EfficientNet-B0`, `ConvNeXt-Tiny`, `ResNet-50`) kết hợp tùy chọn siêu dữ liệu lúc khám (`age_approx`, `sex`, `anatom_site_general`), suy luận `TTA 4x` đối xứng và hiệu chỉnh xác suất bằng Temperature Scaling (`T* = 0,974349`) trên tập thẩm định.
- Cộng xác suất đã hiệu chỉnh của bốn lớp chuyển khám để khóa ngưỡng lớn nhất đạt độ nhạy tối thiểu `90%` trên tập thẩm định (`tau* = 0,323234`), sau đó đánh giá một lần trên tập kiểm thử kèm khoảng tin cậy `95%` theo cụm tổn thương (Cluster Bootstrap `B = 2.000`).
- Ứng dụng Streamlit hiển thị Top-3 và phân phối 8 lớp đã hiệu chỉnh, bản đồ chú ý Grad-CAM, khuyến nghị chuyển khám theo `tau*`, cảnh báo ảnh ngoài phân phối (OOD) và công tắc tham khảo phân đoạn Mini U-Net.

> **Cảnh báo y tế:** Công cụ hỗ trợ sàng lọc trên ảnh soi da, chưa kiểm định cho da châu Á, không thay thế chẩn đoán của bác sĩ chuyên khoa.

## Kết quả chính và nguồn đối chiếu

| Chỉ tiêu (tổ hợp 4 mô hình + `TTA 4x`, `T* = 0,974349`, `tau* = 0,323234`) | Tập thẩm định `val` (`2.448` ảnh, `1.393` cụm) | Tập kiểm thử `test` (`2.575` ảnh, `1.394` cụm) |
| :--- | :---: | :---: |
| Balanced Accuracy (8 lớp) | `65,32%` | `52,28%` (`95% CI [46,53%, 59,80%]`) |
| Macro-F1 (8 lớp) | `63,56%` | `52,37%` (`95% CI [46,45%, 58,07%]`) |
| Malignant ROC-AUC (nhóm 4 lớp) | `0,9262` | `0,9092` |
| ECE (sau hiệu chỉnh `T*`) | `0,0206` | `0,0314` |
| Độ nhạy chuyển khám nhóm 4 lớp (tại `tau*`) | `90,05%` (`760 / 844`, `FN = 84`) | `89,36%` (`857 / 959`, `95% CI [86,17%, 92,29%]`, `FN = 102` gồm `86` `MEL`) |
| Độ nhạy chuyển khám riêng `MEL` (tại `tau*`) | `81,61%` (`315 / 386`) | `80,50%` (`355 / 441`, `95% CI [73,78%, 86,45%]`) |
| `MEL` Recall (8 lớp, top-1 argmax) | `55,96%` | `59,64%` (`263 / 441`) |
| Độ đặc hiệu chuyển khám (tại `tau*`) | `79,43%` (`1.274 / 1.604`) | `72,52%` (`1.172 / 1.616`, `95% CI [68,75%, 76,10%]`) |
| Tỷ lệ và số ảnh chuyển khám (tại `tau*`) | `44,53%` (`1.090 / 2.448`) | `50,52%` (`1.301 / 2.575`, `95% CI [47,04%, 53,90%]`) |
| Giá trị dự báo dương `PPV` / âm `NPV` | `69,72%` / `93,81%` | `65,87%` / `91,99%` |

Nguồn đối chiếu đã lưu trong kho mã nguồn:

- Kết quả thẩm định: [calibration_val_summary.csv](reports/tables/calibration_val_summary.csv), [w3_2_temperature_scaling_val.csv](reports/tables/w3_2_temperature_scaling_val.csv), [referral_tradeoff_val.csv](reports/tables/referral_tradeoff_val.csv), [eda_vs_no_eda_comparison.csv](reports/tables/eda_vs_no_eda_comparison.csv).
- Kết quả kiểm thử chính: [test_evaluation_summary.json](reports/tables/test_evaluation_summary.json), [test_per_class_metrics.csv](reports/tables/test_per_class_metrics.csv), [test_bootstrap_ci.csv](reports/tables/test_bootstrap_ci.csv), [test_confusion_matrix_counts.csv](reports/tables/test_confusion_matrix_counts.csv).
- Kiểm chứng bổ trợ: đối chứng rò rỉ tại [leakage_comparison.csv](reports/tables/leakage_comparison.csv), phân tầng tại [slice_metrics.csv](reports/tables/slice_metrics.csv), `36` ảnh lỗi tại [error_taxonomy.csv](reports/tables/error_taxonomy.csv), `360` ảnh thô tại [raw_vs_preprocessed_test.csv](reports/tables/raw_vs_preprocessed_test.csv), kiểm chuẩn OOD tại [w5_2_ood_val_benchmark.csv](reports/tables/w5_2_ood_val_benchmark.csv) và ba chế độ cắt ROI tại [w5_1_roi_3modes_test.csv](reports/tables/w5_1_roi_3modes_test.csv).

## Cấu trúc dự án

```text
skin-lesion-classification/
├── README.md                 # Tổng quan, bảng kết quả chính, hướng dẫn cài đặt và tái lập
├── requirements.txt          # Khai báo thư viện Python 3.10-3.12
├── pyproject.toml            # Cấu hình ruff (lint/format) và mypy (kiểm tra kiểu tĩnh)
├── pytest.ini                # Cấu hình pytest và marker slow
├── data/                     # Hướng dẫn tải dữ liệu (data/README.md), raw/, processed/, embeddings/
├── notebooks/                # Chuỗi 6 notebook từ khám phá dữ liệu đến phân đoạn mở rộng
├── scripts/                  # Script GPU cho đối chứng rò rỉ và đối chứng 2x2 EDA
├── src/                      # Mã nguồn lõi: dữ liệu, đặc trưng, mô hình, huấn luyện, đánh giá, trình bày
├── tests/                    # Bộ kiểm thử đơn vị và kiểm định toàn vẹn
├── models/                   # Thư mục đặt trọng số (.pt), logits (.npz), tiền xử lý và cấu hình (.json)
├── app/                      # Ứng dụng Streamlit, 10 ca mẫu test (sample_cases.json) và 1 mẫu OOD riêng
└── reports/                  # Bảng kết quả (tables/), biểu đồ (figures/), báo cáo, slide và Model Card
```

## Chuỗi 6 notebook theo đúng thứ tự

1. [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb): kiểm toán chất lượng dữ liệu, cấu trúc đa ảnh theo tổn thương, thiên lệch nguồn bệnh viện (`HAM`, `BCN`, `MSK`), vị trí `palms/soles`, phân tích mặt nạ và UMAP kép.
2. [notebooks/02_features.ipynb](notebooks/02_features.ipynb): kiểm định rò rỉ, đối chứng 4 tầng đặc trưng (`FE-1` đến `FE-4`), cắt ROI theo mặt nạ Otsu và ba mô hình cơ sở trên tập thẩm định.
3. [notebooks/03_models.ipynb](notebooks/03_models.ipynb): đối chứng xử lý lệch lớp, tinh chỉnh hai giai đoạn ba họ kiến trúc, đa phương thức kèm Modality Dropout, `TTA 4x`, hiệu chỉnh `T*` và đối chứng 2x2 trên 3 kiến trúc CNN (`Balanced Accuracy` và `Macro-F1`).
4. [notebooks/04_evaluation.ipynb](notebooks/04_evaluation.ipynb): chỉ đọc, kiểm chứng lược đồ và trình bày trực tiếp các bảng/hình đánh giá đã lưu trong `reports/tables/` và `reports/figures/` (không mở lại logits kiểm thử hay khớp lại `T*`, `tau*`).
5. [notebooks/05_error_analysis.ipynb](notebooks/05_error_analysis.ipynb): phân tích `36` ảnh dự đoán sai trên tập kiểm thử, kiểm định định lượng Grad-CAM trước và sau cắt ROI, can thiệp phản thực tế tại `palms/soles` và đối chiếu cặp `360` ảnh thô ISIC/HAM.
6. [notebooks/06_bonus_unet_segmentation.ipynb](notebooks/06_bonus_unet_segmentation.ipynb): huấn luyện và đánh giá Mini U-Net tự động phân đoạn, cắt ROI và đối chiếu ba chế độ cắt trên tập thẩm định và tập kiểm thử.

## Cài đặt môi trường

Yêu cầu Python `3.10` đến `3.12` (khuyến nghị `3.12` do `numpy<2.1.0` chưa có gói cài đặt sẵn cho `3.13`). Chạy từ thư mục gốc dự án trên Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu chỉ cần môi trường CPU gọn nhẹ để xem notebook, chạy kiểm thử hoặc khởi chạy ứng dụng demo trên máy không có GPU, cài bản PyTorch CPU trước rồi cài phần còn lại:

```powershell
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0" "torchvision>=0.17.0"
pip install -r requirements.txt
```

## Ba mức tái lập và dữ liệu cần chuẩn bị

### Mức 1: xem và kiểm chứng kết quả có sẵn từ bản clone

Không cần tải ảnh gốc, trọng số hay GPU. Sau khi kích hoạt `.venv`, mở và chạy toàn bộ [notebooks/04_evaluation.ipynb](notebooks/04_evaluation.ipynb) để đọc trực tiếp các tệp CSV, JSON và hình ảnh đã lưu trong `reports/tables/` và `reports/figures/`, kiểm định lược đồ và tính nhất quán số liệu mà không ghi đè bất kỳ tệp nào.

### Mức 2: tái tạo bảng đánh giá từ logits đã khóa

Cần tệp nhãn `data/raw/labels.csv` và bộ tệp khóa trong `models/` (`test_logits.npz`, `calibration_temp.json`, `referral_config.json` gốc đã khóa; thêm `val_logits.npz` nếu muốn kiểm tra tùy chọn bước chọn ngưỡng). Để tái tạo bảng kiểm thử mà không ghi đè các tệp trong `reports/`, truyền thư mục đầu ra tạm trong khi vẫn dùng nguyên `models/referral_config.json` gốc:

```powershell
# Tái tạo đánh giá tập kiểm thử và Cluster Bootstrap (B = 2.000) từ test_logits.npz và referral_config.json gốc
python -m src.evaluation.evaluate_test --referral-config models/referral_config.json --output-tables-dir tmp_eval/tables --output-figures-dir tmp_eval/figures

# Tái tạo bảng đánh giá phân tầng theo nguồn, vị trí, tuổi và giới tính từ referral_config.json gốc
python -m src.evaluation.slice_audit --referral-config models/referral_config.json --output-csv tmp_eval/slice_metrics.csv
```

Kiểm tra tùy chọn bước khóa ngưỡng `tau*` trên `val` (chỉ để đối chiếu độc lập vào thư mục tạm, không thay thế `models/referral_config.json` gốc cho hai lệnh trên):

```powershell
python -m src.evaluation.thresholding --output-config tmp_eval/referral_config_check.json --output-figure tmp_eval/referral_tradeoff_val.png --output-curve-csv tmp_eval/referral_tradeoff_val.csv
```

### Mức 3: chuẩn bị dữ liệu, danh mục trọng số và chạy demo đầy đủ

1. **Tải bộ dữ liệu ISIC 2019 (`data/raw/`):** tải bộ [ISIC 2019 Preprocessed, Leakage-Free Split](https://www.kaggle.com/datasets/sudarsan007r/isic-2019-preprocessed-leakage-free-split) (`~0,35 GB`) và kiểm định `25.331` cặp ảnh/mặt nạ, `9` cột `labels.csv` cùng `0` mã `lesion_id` trùng giữa các tập (chi tiết tại [data/README.md](data/README.md)):

```powershell
python -m src.data.download_data
python -m src.data.download_data --verify-only
```

2. **Bộ nhớ đệm đặc trưng đóng băng (`data/embeddings/`, dùng cho UMAP, mô hình cơ sở và huấn luyện OOD):** đặt các tệp `<backbone>_{train,val,test}.npz` vào `data/embeddings/` hoặc trích xuất lại trực tiếp từ `data/raw/`:

```powershell
python -m src.features.extract_embeddings --backbones mobilenetv3_large_100 efficientnet_b0 convnext_tiny --splits train val test
```

3. **Danh mục trọng số và cấu hình trong `models/`:** kho Git không lưu trọng số mô hình và hiện chưa có liên kết tải công khai cho gói mô hình; cần nhận gói phát hành trực tiếp từ nhóm thực hiện và giải nén vào `models/`.

   Thứ tự 4 checkpoint và trọng số tổ hợp khóa trong `models/calibration_temp.json` (ứng dụng yêu cầu đủ cả `4` checkpoint để nạp thành công và bảo toàn hiệu lực của `T* = 0,974349` cùng `tau* = 0,323234`):

   | Thứ tự | Đường dẫn tệp trong `models/` | Kiến trúc và chế độ | Trọng số tổ hợp |
   | :---: | :--- | :--- | :---: |
   | 1 | `models/convnext_multimodal_best.pt` | `ConvNeXt-Tiny` đa phương thức (Gated Fusion) | `0,45` |
   | 2 | `models/effb0_multimodal_best.pt` | `EfficientNet-B0` đa phương thức (Gated Fusion) | `0,25` |
   | 3 | `models/w3_3_effb0_weighted_sampler.pt` | `EfficientNet-B0` chỉ ảnh (`WeightedRandomSampler`) | `0,20` |
   | 4 | `models/resnet50_multimodal_best.pt` | `ResNet-50` đa phương thức (Gated Fusion) | `0,10` |

   Các tệp đi kèm trong `models/`:

   - **Bắt buộc để khởi chạy demo:** `metadata_preprocessor.joblib`, `calibration_temp.json`, `referral_config.json` (cùng đủ `4` checkpoint ở bảng trên).
   - **Bắt buộc cho tái tạo bảng mức 2:** `test_logits.npz` (và `val_logits.npz` khi chạy kiểm tra tùy chọn bước chọn ngưỡng).
   - **Tùy chọn trong demo cho cảnh báo OOD:** `ood_detector.npz`, `ood_detector_meta.json` (kèm trọng số ImageNet của `convnext_tiny`).
   - **Tùy chọn trong demo cho phân đoạn ROI:** `mini_unet.pt`.

<details>
<summary>Lệnh tùy chọn chạy lại thí nghiệm đối chứng GPU (cần CUDA; ghi đầu ra và checkpoint sang thư mục tạm)</summary>

Hai lưu ý trước khi chạy:

- `scripts/run_sp9_leaky_efficientnet_gpu.py` kiểm định sẵn 2 hàng cơ sở đặc trưng đóng băng (`MobileNetV3-Large + LR` và `EfficientNet-B0 + LR`) ngay trên tệp `--output-csv` trước khi huấn luyện, rồi chỉ cập nhật lại hàng `EfficientNet-B0` tinh chỉnh trên bản sao tạm mà không đụng tệp gốc trong `reports/tables/`.
- `scripts/run_eda_vs_no_eda_gpu.py` xuất đủ bảng 13 dòng (12 cấu hình đối chứng 2x2 đa phương thức cho 3 kiến trúc `EfficientNet-B0 + Meta`, `ResNet-50 + Meta`, `ConvNeXt-Tiny + Meta` cùng 1 dòng tham chiếu tổ hợp đã khóa) và 2 biểu đồ 300 dpi khi có đủ `data/raw/` cùng các tệp khóa của tổ hợp (`models/val_logits.npz`, `models/calibration_temp.json`, `models/referral_config.json`). Khi truyền `--allow-custom-splits` hoặc bộ dữ liệu khác phân hoạch chuẩn `20.308 / 2.448 / 2.575`, script tự tắt tái dùng checkpoint cũ; để buộc huấn luyện lại toàn bộ 18 lượt đa phương thức từ đầu trên bộ chuẩn, truyền `--no-resume`. Cả hai script mặc định lưu checkpoint vào `models/`, nên cần truyền `--checkpoint-dir tmp_gpu/checkpoints` cùng các đường dẫn tạm riêng để không ghi đè trọng số và artifact đã khóa.

```powershell
# Tạo thư mục tạm cho checkpoint và chỉ sao chép bảng nền 2 hàng cơ sở khi tệp tạm chưa tồn tại
New-Item -ItemType Directory -Force -Path tmp_gpu/checkpoints | Out-Null
if (-not (Test-Path -LiteralPath tmp_gpu/leakage_comparison.csv)) {
    Copy-Item -LiteralPath reports/tables/leakage_comparison.csv -Destination tmp_gpu/leakage_comparison.csv
}

# 1. Đối chứng rò rỉ chia ngẫu nhiên theo ảnh trên GPU (chỉ thay hàng EfficientNet-B0 tinh chỉnh ở bản sao; thêm --allow-cpu nếu chỉ kiểm thử)
python scripts/run_sp9_leaky_efficientnet_gpu.py --checkpoint-dir tmp_gpu/checkpoints --output-csv tmp_gpu/leakage_comparison.csv --num-workers 2 --seed 42

# 2. Chạy hoặc nối tiếp đối chứng 2x2 đa phương thức trên val, xuất đủ bảng 13 dòng và 2 biểu đồ 300 dpi (cần đủ data/raw và val_logits/config của tổ hợp)
python scripts/run_eda_vs_no_eda_gpu.py --checkpoint-dir tmp_gpu/checkpoints --output-csv tmp_gpu/eda_vs_no_eda_comparison.csv --gpu-runs-csv tmp_gpu/eda_ctrl_gpu_runs.csv --figure-path tmp_gpu/eda_ba.png --macro-f1-figure-path tmp_gpu/eda_f1.png --num-workers 4 --seed 42

# 3. Tái lập hoàn toàn từ đầu toàn bộ 18 lượt đa phương thức (không tái dùng checkpoint cũ)
python scripts/run_eda_vs_no_eda_gpu.py --no-resume --checkpoint-dir tmp_gpu/checkpoints --output-csv tmp_gpu/eda_vs_no_eda_comparison.csv --gpu-runs-csv tmp_gpu/eda_ctrl_gpu_runs.csv --figure-path tmp_gpu/eda_ba.png --macro-f1-figure-path tmp_gpu/eda_f1.png --num-workers 4 --seed 42

# 4. Chạy riêng một kiến trúc đa phương thức (thêm --only-raw-tuning cho riêng nhánh Không EDA + Tinh chỉnh)
python scripts/run_eda_vs_no_eda_gpu.py --only-cnn-run --only-raw-tuning --backbones efficientnet_b0 --checkpoint-dir tmp_gpu/checkpoints --gpu-runs-csv tmp_gpu/eda_ctrl_gpu_runs.csv --num-workers 4 --seed 42
```

</details>

## Khởi chạy ứng dụng demo hỗ trợ sàng lọc

Chạy từ thư mục gốc dự án sau khi kích hoạt `.venv` và bố trí đủ các tệp bắt buộc trong `models/`:

```powershell
streamlit run app/streamlit_app.py
```

Ứng dụng mở tại `http://localhost:8501`, cung cấp `10` ca mẫu độc lập theo tổn thương từ tập `test` (khai báo tại `app/sample_cases.json`, đọc ảnh từ `data/raw/images/test/`) cùng `1` ảnh mẫu ngoài phân phối OOD riêng tại `app/assets/ood_sample_non_dermoscopic.png`, và hỗ trợ tải lên ảnh `.jpg`/`.png` kèm thông tin tùy chọn (tuổi, giới tính, vị trí giải phẫu).

Giới hạn và yêu cầu vận hành của ứng dụng demo:

- **Thành phần bắt buộc:** khi thiếu bất kỳ tệp nào trong `4` checkpoint tổ hợp, `models/metadata_preprocessor.joblib`, `models/calibration_temp.json` hoặc `models/referral_config.json`, ứng dụng dừng ngay ở màn hình báo lỗi kèm nút "Thử nạp lại mô hình" và không chạy chế độ xem trước 10 ca mẫu.
- **Thành phần tùy chọn:** khi thiếu `models/ood_detector.npz` hoặc không nạp được bộ mã hóa `convnext_tiny` đóng băng, ứng dụng vẫn chạy nhưng hiện cảnh báo và tắt cả cảnh báo OOD khoảng cách đặc trưng lẫn cảnh báo độ bất định entropy; khi thiếu `models/mini_unet.pt`, ứng dụng hiện cảnh báo và tắt công tắc cắt ROI Mini U-Net.
- **Phạm vi hiệu lực của `T*` và `tau*`:** nhiệt độ hiệu chỉnh `T* = 0,974349` và ngưỡng chuyển khám `tau* = 0,323234` chỉ được xác lập và khóa cho cấu hình chuẩn ảnh đầy đủ `224x224` kết hợp `TTA 4x`. Khi tắt `TTA 4x` hoặc bật chế độ cắt ROI Mini U-Net trong giao diện, xác suất và độ nhạy chuyển khám có thể lệch khỏi điểm vận hành đã khóa.
- **Giới hạn miền ảnh và lâm sàng:** ảnh chụp trực tiếp chưa qua chuỗi tiền xử lý tương đồng bộ dữ liệu huấn luyện làm giảm đáng kể độ nhạy chuyển khám (đã đo trên `360` ảnh thô tại [notebooks/05_error_analysis.ipynb](notebooks/05_error_analysis.ipynb)). Hệ thống chỉ hỗ trợ sàng lọc trên ảnh soi da, chưa kiểm định cho da châu Á và không thay thế chẩn đoán của bác sĩ chuyên khoa.

## Kiểm thử và kiểm tra chất lượng mã nguồn

Các lệnh khớp cấu hình kiểm tra tự động trong `.github/workflows/ci.yml`:

```powershell
ruff check src tests app/streamlit_app.py scripts
ruff format --check src tests app/streamlit_app.py scripts
mypy src app/streamlit_app.py scripts
pytest -m "not slow"
```

Để chạy cả nhóm kiểm thử chậm (gồm kiểm định tệp ảnh và mặt nạ trên `data/raw/`), chạy `pytest`.

## Giấy phép và nguồn dữ liệu

Bộ dữ liệu phát hành theo giấy phép **CC BY-NC 4.0** (chỉ sử dụng phi thương mại), tổng hợp từ bốn nguồn gốc: ISIC 2019, HAM10000 (Tschandl et al.), BCN20000 (Combalia et al.) và MSK (Codella et al.).
