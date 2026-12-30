# Phân loại tổn thương da và chọn ngưỡng chuyển khám

Dự án hỗ trợ sàng lọc tổn thương da từ ảnh soi da (224 × 224 RGB) kèm tuổi, giới tính, vị trí nếu có. Ứng dụng trả về ba lớp có xác suất cao nhất, Grad-CAM, khuyến nghị chuyển khám và cảnh báo ảnh ngoài phân phối (OOD).

![Giao diện Streamlit trên ca mẫu số 02 từ tập kiểm thử](reports/figures/streamlit_demo.png)

*Ở ca 02 (ISIC 2019, CC BY-NC 4.0), nốt ruồi lành tính (NV) có xác suất cao nhất (45,17%). Ứng dụng vẫn khuyến nghị chuyển khám vì tổng xác suất của bốn lớp cần chuyển khám đạt 44,34%, cao hơn ngưỡng 32,32%. Bản đồ Grad-CAM cho thấy những vùng tác động đến dự đoán.*

> **Lưu ý y tế:** Công cụ hỗ trợ sàng lọc trên ảnh soi da, chưa kiểm định cho da châu Á, không thay thế chẩn đoán của bác sĩ chuyên khoa. Nhóm mới đánh giá khả năng phát hiện trên 91 ảnh mẫu ngoài phân phối.

## Tổng quan và phương pháp

25.331 ảnh ISIC 2019 (HAM10000, BCN20000, MSK), chia theo `lesion_id`: 20.308 train, 2.448 val, 2.575 test. Nhóm gán cụm đơn lẻ cho 2.084 ảnh khuyết mã và chỉ khớp tiền xử lý trên train. Bài toán gồm 8 lớp (NV 50,83%, DF 239 ảnh): chuyển khám (MEL, BCC, SCC, AK) và lành tính (NV, BKL, VASC, DF). Xem [tài liệu dữ liệu](data/README.md).

```mermaid
flowchart LR
    A["Ảnh và thông tin tùy chọn"] --> B["Tổ hợp 4 mô hình"]
    B --> C["Xác suất 8 lớp đã hiệu chỉnh"]
    C --> D["Cộng xác suất MEL, BCC, SCC, AK"]
    D --> E["So với ngưỡng đã khóa"]
```

## Kết quả chính

Nhóm hiệu chỉnh xác suất bằng nhiệt độ `T*` = 0,974349 và chọn ngưỡng lớn nhất giữ độ nhạy ít nhất 90% trên tập thẩm định (`tau*` = 0,323234), rồi đánh giá một lần trên tập kiểm thử độc lập. Ngoặc vuông là CI 95% (Cluster Bootstrap, 1.394 cụm, B = 2.000).

| Chỉ số | Thẩm định (val) | Kiểm thử (test) |
| :--- | :---: | :---: |
| Balanced Accuracy | 0,6532 | 0,5228 [0,4653, 0,5980] |
| Macro-F1 | 0,6356 | 0,5237 [0,4645, 0,5807] |
| Độ nhạy chuyển khám | 90,05% (760/844) | 89,36% (857/959) |
| Độ đặc hiệu | 79,43% | 72,52% |
| Ca chuyển khám | 1.090/2.448 (44,53%) | 1.301/2.575 (50,52%) |

Nguồn: [đánh giá kiểm thử](reports/tables/test_evaluation_summary.json) và [Model Card](reports/model_card/MODEL_CARD.md) (số liệu từng lớp, đối chứng rò rỉ, phân tầng nguồn).

![Đường cong đánh đổi độ nhạy và tỷ lệ chuyển khám trên val](reports/figures/referral_tradeoff_val.png)

*Đường cong đánh đổi trên val (n = 2.448), đánh dấu `tau*` = 0,3232.*

## Giới hạn chính

- Trên 360 ảnh test, độ nhạy chuyển khám đạt 90,07% (tiền xử lý) và 75,18% (ảnh gốc), xem [bảng đối chiếu](reports/tables/raw_vs_preprocessed_test.csv).
- Mặt nạ Otsu đôi khi bám viền đen. Mô hình thiên lệch theo nguồn bệnh viện và vùng lòng bàn tay/bàn chân.
- Dữ liệu chủ yếu da sáng (Fitzpatrick I đến III), chưa kiểm định cho da châu Á.

## Cấu trúc dự án

- [app/](app/): Streamlit, 10 ca mẫu và 1 ảnh OOD.
- [data/](data/): tải dữ liệu, từ điển cột, embedding.
- [models/](models/): trọng số, cấu hình khóa, logits (ngoài Git).
- [notebooks/](notebooks/): notebook thực nghiệm.
- [reports/](reports/): biểu đồ, bảng, Model Card.
- [scripts/](scripts/): đối chứng GPU.
- [src/](src/): dữ liệu, huấn luyện, đánh giá, suy luận.
- [tests/](tests/): kiểm thử tự động.

## Cài đặt và chạy demo

Python 3.10 đến 3.12 (khuyến nghị 3.12). Linux/macOS dùng `source .venv/bin/activate`.

```powershell
git clone https://github.com/Cuongzip/skin-lesion-classification.git
cd skin-lesion-classification
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.data.download_data
```

Đã giải nén `data/raw/` thì thêm `--verify-only`. Kaggle CLI cần `%USERPROFILE%\.kaggle\kaggle.json`. Nhận gói trọng số nội bộ (không có link công khai) rồi đặt vào `models/`.

<details>
<summary>Tệp ngoài Git trong models/ và data/embeddings/</summary>

- Bắt buộc (`models/`): `convnext_multimodal_best.pt`, `effb0_multimodal_best.pt`, `w3_3_effb0_weighted_sampler.pt`, `resnet50_multimodal_best.pt`, `metadata_preprocessor.joblib`, `calibration_temp.json`, `referral_config.json`.
- Tùy chọn (`models/`): `ood_detector.npz`, `ood_detector_meta.json`, `mini_unet.pt`.
- Tái tạo bảng (`models/`): `val_logits.npz`, `test_logits.npz`.
- Tùy chọn (`data/embeddings/`): nhận từ nhóm hoặc chạy `python -m src.features.extract_embeddings`.

</details>

Sau khi đặt đủ dữ liệu và gói trọng số, chạy demo tại `http://localhost:8501`:

```powershell
streamlit run app/streamlit_app.py
```

10 ca mẫu test cần `data/raw/`, riêng 1 ảnh OOD có sẵn trong Git. Thiếu checkpoint phân loại hoặc tệp cấu hình bắt buộc sẽ dừng nạp. Thiếu `ood_detector.npz`, `mini_unet.pt` hoặc không tải được backbone phụ trợ `convnext_tiny` của bộ OOD sẽ cảnh báo và tắt riêng tính năng phụ tương ứng.

## Notebook thực nghiệm

1. [01_eda.ipynb](notebooks/01_eda.ipynb): EDA, thiên lệch nguồn, UMAP kép.
2. [02_features.ipynb](notebooks/02_features.ipynb): siêu dữ liệu, embedding, ROI, đa phương thức.
3. [03_models.ipynb](notebooks/03_models.ipynb): baseline, lệch lớp, tinh chỉnh 3 mạng đa phương thức, đối chứng EDA 2x2, hiệu chỉnh.
4. [04_evaluation.ipynb](notebooks/04_evaluation.ipynb): ngưỡng chuyển khám, test, bootstrap, rò rỉ, phân tầng.
5. [05_error_analysis.ipynb](notebooks/05_error_analysis.ipynb): 36 ca lỗi, Grad-CAM, lòng bàn tay/bàn chân, ảnh thô.
6. [06_bonus_unet_segmentation.ipynb](notebooks/06_bonus_unet_segmentation.ipynb): Mini U-Net cắt ROI.

## Tái lập và kiểm thử

Tái tạo đánh giá test ra thư mục tạm để giữ nguyên `reports/`. Cần có `data/raw/labels.csv`, `models/test_logits.npz`, `models/calibration_temp.json` và `models/referral_config.json`:

```powershell
python -m src.evaluation.evaluate_test --output-tables-dir tmp_eval/tables --output-figures-dir tmp_eval/figures
```

Kiểm thử và kiểm tra mã nguồn:

```powershell
ruff check src tests app scripts
ruff format --check src tests app scripts
mypy src app scripts
pytest -m "not slow"
pytest
```

## Giấy phép

Dữ liệu CC BY-NC 4.0 (phi thương mại): ISIC 2019, HAM10000 (Tschandl et al., 2018), BCN20000 (Combalia et al., 2019), MSK (Codella et al., 2018). Trích dẫn và khai báo AI ở [data/README.md](data/README.md) và [Model Card](reports/model_card/MODEL_CARD.md).
