# Hướng dẫn dữ liệu và từ điển trường thông tin (ISIC 2019)

Tài liệu này mô tả cấu trúc lưu trữ, quy trình tải tự động, từ điển dữ liệu 9 cột của `labels.csv`, quy ước chỉ số lớp theo hợp đồng bàn giao `H1` và điều khoản bản quyền cho bộ dữ liệu [ISIC 2019 Preprocessed, Leakage-Free Split](https://www.kaggle.com/datasets/sudarsan007r/isic-2019-preprocessed-leakage-free-split) (`sudarsan007r/isic-2019-preprocessed-leakage-free-split`).

## Tổ chức thư mục dữ liệu

Thư mục `data/` chia thành ba tầng tách biệt. Toàn bộ tệp ảnh, mặt nạ, dữ liệu cắt ROI và vector đặc trưng bị loại trừ khỏi Git qua `.gitignore`; kho mã chỉ theo dõi tệp hướng dẫn này và các tệp giữ chỗ `.gitkeep`.

```text
data/
├── README.md                 # Hướng dẫn tải dữ liệu, từ điển 9 cột và giấy phép CC BY-NC 4.0
├── raw/                      # Dữ liệu gốc tải từ Kaggle (không đưa lên Git)
│   ├── labels.csv            # Bảng siêu dữ liệu và phân hoạch 25.331 dòng x 9 cột
│   ├── images/<split>/<cls>/ # 25.331 ảnh soi da RGB 224x224 (.jpg)
│   └── masks/<split>/<cls>/  # 25.331 mặt nạ phân đoạn kênh xám 8-bit 224x224 (.png)
├── processed/                # Ảnh cắt ROI hoặc bảng đặc trưng đã qua tiền xử lý
└── embeddings/               # Bộ nhớ đệm vector đặc trưng đóng băng (<backbone>_<split>.npz)
```

## Cách tải và kiểm định toàn vẹn dữ liệu

Chạy lệnh từ thư mục gốc dự án `skin-lesion-classification/` sau khi kích hoạt môi trường ảo `.venv`:

```powershell
# Tải tự động (ưu tiên kagglehub, tự chuyển sang Kaggle CLI nếu cần) và kiểm định 25.331 cặp ảnh/mặt nạ
python -m src.data.download_data

# Chỉ chạy kiểm định toàn vẹn khi đã giải nén sẵn dữ liệu vào data/raw/
python -m src.data.download_data --verify-only

# Chọn tường minh công cụ tải trên Google Colab hoặc máy trạm đã cấu hình kaggle.json
python -m src.data.download_data --method kagglehub
python -m src.data.download_data --method cli
```

Trên Kaggle Notebook, nếu bộ dữ liệu đã gắn sẵn ở thư mục đầu vào chỉ đọc, truyền đường dẫn tương ứng qua tham số `--raw-dir`:

```bash
python -m src.data.download_data --verify-only --raw-dir /kaggle/input/isic-2019-preprocessed-leakage-free-split
```

Khi chạy kiểm định, `src/data/download_data.py` kiểm tra tự động năm điều kiện bắt buộc:

1. Tệp `labels.csv` có đúng `25.331` dòng, không trùng mã `image` và khớp chính xác thứ tự `9` cột chuẩn.
2. Phân hoạch dữ liệu khớp `train = 20.308` (`80,17%`), `val = 2.448` (`9,66%`) và `test = 2.575` (`10,17%`).
3. Tập các mã `lesion_id` khác rỗng (`11.847` tổn thương trên `23.247` dòng) rời nhau hoàn toàn giữa `train`, `val` và `test`.
4. Mọi đường dẫn `image_path` và `mask_path` là đường dẫn tương đối hợp lệ, khớp 1-1 với đúng `25.331` tệp `.jpg` trong `images/` và `25.331` tệp `.png` trong `masks/` (không thiếu và không thừa tệp mồ côi).
5. Toàn bộ `25.331` ảnh có kích thước `224x224` hệ màu `RGB` (3 kênh) và `25.331` mặt nạ có kích thước `224x224` kênh xám 8-bit (`L`).

## Từ điển dữ liệu 9 cột trong `labels.csv`

Bảng dưới đây thống kê kiểu dữ liệu, số lượng khuyết thực tế trên `25.331` dòng và quy tắc sử dụng trong pipeline học máy để chống rò rỉ dữ liệu:

| STT | Tên cột | Kiểu dữ liệu | Số dòng khuyết (%) | Miền giá trị và định dạng | Vai trò và quy tắc chống rò rỉ khi huấn luyện |
| :-: | :--- | :--- | :---: | :--- | :--- |
| 1 | `image` | `string` | `0` (`0,00%`) | Mã định danh ảnh duy nhất dạng `ISIC_xxxxxxx` (`25.331` giá trị phân biệt). | Khóa chính tra cứu tệp và đối chiếu dự đoán. Cấm đưa vào ma trận đặc trưng `X`. |
| 2 | `label` | `string` | `0` (`0,00%`) | Một trong `8` mã chẩn đoán: `MEL`, `NV`, `BCC`, `AK`, `BKL`, `DF`, `VASC`, `SCC`. | Biến mục tiêu `y`, ánh xạ sang số nguyên `0..7` duy nhất qua `CLASS_TO_IDX` trong `src/config.py`. |
| 3 | `split` | `string` | `0` (`0,00%`) | `train` (`20.308`), `val` (`2.448`), `test` (`2.575`). | Giữ cố định phân hoạch gốc. Chỉ gọi `.fit()` trên `train`; khóa tập `test` cho một lần đánh giá cuối. |
| 4 | `image_path` | `string` | `0` (`0,00%`) | Đường dẫn tương đối `images/<split>/<label>/<image>.jpg`. | Dùng để nạp ảnh soi da `224x224` RGB từ `data/raw/`. Không đưa chuỗi đường dẫn chứa tên lớp vào `X`. |
| 5 | `mask_path` | `string` | `0` (`0,00%`) | Đường dẫn tương đối `masks/<split>/<label>/<image>.png`. | Mặt nạ nhị phân (`255` là vùng tổn thương, `0` là nền) phục vụ cắt ROI và huấn luyện Mini U-Net trên `train`. |
| 6 | `lesion_id` | `string` | `2.084` (`8,23%`) | `11.847` mã tổn thương phân biệt mang tiền tố nguồn (`HAM_`, `BCN_`, `MSK...`). Khuyết `1.667` dòng ở `train`, `206` ở `val` và `211` ở `test`. | Khóa gom cụm cho `StratifiedGroupKFold` và Cluster Bootstrap. Mỗi dòng khuyết phải gán cụm riêng `"singleton_" + image` (không dùng `.fillna("unknown")`). Cấm đưa `lesion_id` và tiền tố bệnh viện vào `X`. |
| 7 | `age_approx` | `float` | `437` (`1,73%`) | Tuổi xấp xỉ theo bước nhảy `5` năm, gồm `18` mức từ `0` đến `85`. | Đặc trưng lâm sàng đầu vào tùy chọn. Tạo thêm cờ nhị phân `age_missing`, điền khuyết bằng trung vị tuổi tính riêng trên `train` và chuẩn hóa bằng `StandardScaler` khớp trên `train`. |
| 8 | `sex` | `string` | `384` (`1,52%`) | `male` (`13.286`), `female` (`11.661`), để trống khi không rõ. | Đặc trưng lâm sàng đầu vào tùy chọn. Chuyển giá trị trống hoặc `None` thành `"unknown"` trước khi mã hóa one-hot khớp trên `train`. |
| 9 | `anatom_site_general` | `string` | `2.631` (`10,39%`) | `8` vùng giải phẫu: `anterior torso` (`6.915`), `lower extremity` (`4.990`), `head/neck` (`4.587`), `upper extremity` (`2.910`), `posterior torso` (`2.787`), `palms/soles` (`398`), `oral/genital` (`59`), `lateral torso` (`54`). | Đặc trưng lâm sàng đầu vào tùy chọn. Chuyển giá trị trống hoặc `None` thành `"unknown"`. Lưu ý thiên lệch chọn mẫu bệnh viện tại `palms/soles` (tỷ lệ `MEL` cao bất thường so với cộng đồng). |

## Phân bố 8 lớp bệnh lý và hợp đồng chỉ số lớp `H1`

Để đồng bộ cột xác suất, logits và ngưỡng chuyển khám giữa hai thành viên, thứ tự chỉ số `0..7` được khóa cố định tại `CLASS_NAMES` trong `src/config.py`. Bốn lớp ác tính hoặc tiền ung thư (`MEL`, `BCC`, `SCC`, `AK`, tổng `9.340` ảnh, chiếm `36,87%`) thuộc nhóm khuyến nghị chuyển khám chuyên khoa (`REFERRAL_CLASSES`); bốn lớp còn lại (`NV`, `BKL`, `VASC`, `DF`, tổng `15.991` ảnh, chiếm `63,13%`) thuộc nhóm lành tính (`BENIGN_CLASSES`).

| Chỉ số `H1` | Mã lớp | Tên bệnh học lâm sàng | Nhóm quyết định | Train | Val | Test | Tổng cộng (%) |
| :-: | :-: | :--- | :--- | --: | --: | --: | --: |
| `0` | `MEL` | Melanoma (ung thư tế bào hắc tố) | Chuyển khám | `3.695` | `386` | `441` | `4.522` (`17,85%`) |
| `1` | `NV` | Melanocytic nevus (nốt ruồi sắc tố lành tính) | Lành tính | `10.284` | `1.284` | `1.307` | `12.875` (`50,83%`) |
| `2` | `BCC` | Basal cell carcinoma (ung thư biểu mô tế bào đáy) | Chuyển khám | `2.591` | `339` | `393` | `3.323` (`13,12%`) |
| `3` | `AK` | Actinic keratosis (dày sừng ánh sáng, tiền ung thư) | Chuyển khám | `725` | `57` | `85` | `867` (`3,42%`) |
| `4` | `BKL` | Benign keratosis-like lesions (dày sừng lành tính) | Lành tính | `2.115` | `248` | `261` | `2.624` (`10,36%`) |
| `5` | `DF` | Dermatofibroma (u xơ bì lành tính) | Lành tính | `186` | `31` | `22` | `239` (`0,94%`) |
| `6` | `VASC` | Vascular lesion (tổn thương mạch máu) | Lành tính | `186` | `41` | `26` | `253` (`1,00%`) |
| `7` | `SCC` | Squamous cell carcinoma (ung thư biểu mô tế bào vảy) | Chuyển khám | `526` | `62` | `40` | `628` (`2,48%`) |
| | **Tổng** | **Toàn bộ 8 lớp** | **36,87% chuyển khám** | **20.308** | **2.448** | **2.575** | **25.331 (100%)** |

Tỷ lệ mất cân bằng giữa lớp phổ biến nhất (`NV`, `12.875` ảnh) và lớp hiếm nhất (`DF`, `239` ảnh) là `53,87:1`. Vì vậy, dự án không dùng Accuracy đơn lẻ để chọn mô hình mà sử dụng Balanced Accuracy, Macro-F1 và độ nhạy nhóm chuyển khám đã hiệu chỉnh xác suất.

## Quy trình tiền xử lý sẵn của bộ dữ liệu và giới hạn kỹ thuật

Bộ dữ liệu Kaggle được tạo từ tập huấn luyện gốc của thử thách ISIC 2019 (`~9,1 GB`) qua năm bước xử lý OpenCV cố định:

1. Khử nhiễu bằng thuật toán Non-Local Means (`h = 5`, cửa sổ mẫu `7`, cửa sổ tìm kiếm `21`).
2. Cân bằng trắng theo phương pháp Shades-of-Gray (`p = 6`).
3. Tăng tương phản cục bộ CLAHE trên kênh độ sáng `L` của không gian màu LAB (`clip limit = 2.0`, lưới `8x8`).
4. Cắt vuông quanh tâm ảnh và thu phóng về `224x224` bằng nội suy diện tích (`INTER_AREA`).
5. Xóa lông kỹ thuật số theo thuật toán DullRazor (biến đổi hình thái học black-hat với nhân chữ thập `17x17`, ngưỡng `10`, giãn `3x3` và phục hồi vùng ảnh bằng phương pháp Telea).

Mặt nạ trong `masks/` được sinh tự động từ ảnh đã xóa lông bằng làm mờ Gauss `5x5`, phân ngưỡng Otsu, đóng mở hình thái học (`7x7`, `2` lượt) và giữ vùng liên thông lớn nhất. Do mặt nạ không phải nhãn vẽ tay của bác sĩ, một số ảnh có viền đen ống kính dày hoặc độ tương phản thấp sẽ cho mặt nạ quá nhỏ (`< 3%` diện tích) hoặc bao trùm gần hết khung ảnh (`> 92%` diện tích); các bước cắt ROI phải cài cơ chế quay về ảnh đầy đủ `224x224` trong hai trường hợp này.

Ngoài ra, dữ liệu tổng hợp từ châu Âu, Mỹ và Úc chủ yếu đại diện cho tông da sáng (Fitzpatrick I đến III), chưa phản ánh phân bố sắc tố nền và tỷ lệ melanoma đầu chi trên quần thể người Việt Nam và châu Á.

## Giấy phép và trích dẫn nguồn dữ liệu

Bộ dữ liệu được phân phối theo giấy phép **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**, chỉ phục vụ mục đích học thuật và nghiên cứu phi thương mại, kèm nghĩa vụ ghi công bốn nguồn dữ liệu gốc dưới đây:

1. **ISIC 2019 Challenge:** International Skin Imaging Collaboration (`https://challenge.isic-archive.com/data/#2019`).
2. **HAM10000 (ViDIR Group, Medical University of Vienna):** Tschandl, P., Rosendahl, C., & Kittler, H. (2018). *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Scientific Data, 5, 180161. `https://doi.org/10.1038/sdata.2018.161`
3. **BCN_20000 (Department of Dermatology, Hospital Clínic de Barcelona):** Combalia, M., Codella, N. C., Rotemberg, V., Helba, B., Vilaplana, V., Reiter, O., ... & Malvehy, J. (2019). *BCN20000: Dermoscopic lesions in the wild.* `arXiv:1908.02288` (cùng bản công bố Hernández-Pérez, C. et al., *Scientific Data*, 11, 641, 2024).
4. **MSK Dataset (Memorial Sloan Kettering Cancer Center):** Codella, N. C., Gutman, D., Celebi, M. E., Helba, B., Marchetti, M. A., Dusza, S. W., ... & Halpern, A. (2018). *Skin lesion analysis toward melanoma detection: A challenge at the 2017 International Symposium on Biomedical Imaging (ISBI), hosted by the International Skin Imaging Collaboration (ISIC).* IEEE 15th ISBI, pp. 168-172 (`arXiv:1710.05006`).
