# Hướng dẫn dữ liệu và từ điển trường thông tin (ISIC 2019 gốc 320x320)

Tài liệu này mô tả cấu trúc lưu trữ đang dùng trong `data/raw/`, lệnh tái tạo từ gói ISIC 2019 chính thức và bảng phân hoạch chống rò rỉ gốc, từ điển dữ liệu 9 cột của `labels.csv`, quy tắc chống dùng nhầm cache 224 cũ, cùng điều khoản giấy phép CC BY-NC 4.0.

## Tổ chức thư mục dữ liệu

Thư mục `data/` chia thành ba tầng tách biệt. Toàn bộ tệp ảnh, mặt nạ, dữ liệu cắt ROI, tệp `.zip` và vector đặc trưng bị loại trừ khỏi Git qua `.gitignore`; kho mã chỉ theo dõi tệp hướng dẫn này và các tệp giữ chỗ `.gitkeep`.

```text
data/
├── README.md                 # Hướng dẫn tái tạo, từ điển 9 cột và giấy phép CC BY-NC 4.0
├── raw/                      # Bộ ISIC 2019 gốc 320x320 đang dùng (không đưa lên Git)
│   ├── labels.csv            # Bảng siêu dữ liệu và phân hoạch 25.331 dòng x 9 cột
│   ├── build_manifest.json   # Thông số dựng, thống kê cảnh báo mask và dấu vân tay phân hoạch
│   ├── ATTRIBUTION.txt       # Ghi công gốc trích từ gói ISIC 2019 chính thức
│   ├── LICENSE.txt           # Điều khoản giấy phép CC BY-NC 4.0 gốc
│   ├── README.md             # Mô tả ngắn đi kèm gói dữ liệu cục bộ
│   ├── images/<split>/<cls>/ # 25.331 ảnh soi da RGB 320x320 lossless (.png)
│   └── masks/<split>/<cls>/  # 25.331 pseudo-mask nhị phân 0/255 kênh xám 320x320 (.png)
├── processed/                # Ảnh preview, ảnh cắt ROI hoặc bảng đặc trưng tiền xử lý
└── embeddings/               # Lưu ý: các tệp .npz hiện có từ giai đoạn trước là cache ảnh 224 cũ
```

## Cách tái tạo an toàn bằng một lệnh

Bộ dữ liệu `data/raw/` mới được dựng trực tiếp từ gói ảnh gốc `ISIC_2019_Training_Input.zip` (`9.771.618.190` byte, `25.331` ảnh), đọc tuần tự từ ZIP mà không giải nén toàn bộ, giữ nguyên phân hoạch không rò rỉ theo tổn thương gốc từ bộ Kaggle `sudarsan007r/isic-2019-preprocessed-leakage-free-split`. Không chạm vào bộ test ISIC chính thức (`8.238` ảnh).

Chạy một lệnh từ thư mục gốc dự án sau khi kích hoạt môi trường ảo `.venv` (ví dụ truyền đường dẫn cục bộ trên máy của từng thành viên):

```powershell
python -m scripts.build_isic320_raw `
  --zip-path <duong-dan-ISIC_2019_Training_Input.zip> `
  --ledger-csv <duong-dan-labels-goc-kaggle.csv> `
  --official-cache-dir <thu-muc-chua-csv-isic-chinh-thuc> `
  --swap
```

Nếu `data/raw/` chưa tồn tại, script dựng vào thư mục staging cùng ổ đĩa (`data/raw_staging_320`), kiểm tra toàn vẹn toàn bộ `25.331` cặp ảnh/mặt nạ, đối chiếu CSV chính thức (nếu có trong `--official-cache-dir`), kiểm tra khớp pixel lossless trên mẫu `train` rồi đổi tên thành `data/raw/`. Nếu `data/raw/` đang chứa bộ Kaggle 224 cũ, script yêu cầu chuyển sang bản dự phòng (mặc định `data/raw_kaggle224_backup`, không ghi đè thư mục đã tồn tại) và tự hoàn nguyên nếu bước đổi tên lỗi. Nếu `data/raw/` đã là bộ ISIC 320 hợp lệ, chạy lại lệnh trên sẽ chỉ chạy kiểm định (`verify-only`) mà không phá hoặc ghi đè dữ liệu.

Có thể truyền thêm `--preview-dir data/processed/isic320_train_preview` để xuất lưới mẫu `train` 8 lớp kèm overlay trong vùng ignored, và `--pack-zip <duong-dan-raw_isic2019_320.zip>` để đóng gói cục bộ cây `raw/` (ZIP64, `ZIP_STORED` cho tệp `.png`, tự kiểm tra CRC, SHA-256, MD5 và từ chối ghi đè tệp có sẵn).

## Liên kết `data/raw` trong git worktree

Khi dùng git worktree để tránh nhân đôi hơn `3 GiB` dữ liệu, có thể tạo directory junction cục bộ từ `<worktree>/data/raw` trỏ về đúng `<repo-chinh>/data/raw` mà không cần biến môi trường tạm hay đường dẫn cố định trong mã nguồn. Các hàm `resolve_project_path`, `format_display_path`, `resolve_eda_paths` và `describe_data_location` chỉ chấp nhận liên kết `data/raw` khi xác minh được quyền sở hữu hai chiều qua `.git/worktrees/<ten-worktree>/`, `data/raw` ở repo chính là thư mục thật, và đích cuối sau `.resolve()` vẫn nằm chặt bên trong `<repo-chinh>/data/raw`. Mọi junction khác, đường dẫn tuyệt đối, `..` hoặc liên kết lồng thoát khỏi `data/raw` đều bị từ chối; đường dẫn hiển thị luôn giữ dạng logic `data/raw/...`.

## Bảo vệ dữ liệu 320 khỏi bộ tải Kaggle 224 cũ

Script cũ `src/data/download_data.py` vẫn giữ chế độ `--verify-only` để kiểm tra `data/raw/` (tự nhận diện bộ ISIC 320 `.png` và kiểm tra nhị phân `0/255` của mặt nạ). Tuy nhiên, việc tải bộ Kaggle 224 cũ bị tắt theo mặc định và luôn bị từ chối nếu thư mục đích mang dấu hiệu ISIC 320 (`build_manifest.json` hoặc `image_path` kết thúc bằng `.png`), kể cả khi truyền `--force`. Nếu cần kiểm tra riêng bộ 224 cũ, phải trỏ sang thư mục trống tách biệt và truyền cờ `--allow-legacy-kaggle`.

```powershell
# Kiểm định bộ dữ liệu đang dùng trong data/raw/
python -m src.data.download_data --verify-only
```

## Cảnh báo phân biệt cache và mô hình 224 cũ

Các tệp vector đặc trưng trong `data/embeddings/` và các trọng số mô hình trong `models/` (`efficientnet_b0_best.pt`, `convnext_tiny_best.pt`, `resnet50_multimodal_best.pt`, `mini_unet.pt`, `ood_detector.npz`, `calibration_temp.json`, `referral_config.json`, ...) trên repo gốc được tạo từ ảnh Kaggle **224x224 đã CLAHE và xóa lông DullRazor**. Những tệp này không bị xóa để bảo toàn lịch sử thực nghiệm nhưng **không tương thích** với bộ ảnh gốc 320x320 mới. Trước khi chạy lại EDA, trích đặc trưng, huấn luyện hoặc cập nhật demo trên bộ 320, cần lưu cache mới tách tên riêng hoặc thư mục riêng có hậu tố `320`.

## Quy trình chuyển đổi ảnh và thuật toán pseudo-mask

### Ảnh RGB 320x320 lossless PNG

Từ từng ảnh gốc trong `ISIC_2019_Training_Input.zip`, quy trình thực hiện:

1. Xoay ảnh theo thẻ định hướng EXIF (`PIL.ImageOps.exif_transpose`) và chuyển hệ màu `RGB`.
2. Thu phóng toàn khung về đúng `320x320` bằng `cv2.INTER_AREA`, giữ nguyên toàn bộ khung hình gốc (không padding, không crop, không augment, không CLAHE, không cân bằng màu Shades-of-Gray, không xóa lông DullRazor).
3. Lưu dạng PNG lossless (`IMWRITE_PNG_COMPRESSION = 6`) để giữ nguyên từng giá trị pixel so với việc resize trực tiếp từ ZIP. Tổng dung lượng trên đĩa cho `25.331` ảnh RGB khoảng `3,19 GiB` (`3.429.726.764` byte) và `25.331` mặt nạ khoảng `29,67 MiB` (`31.114.333` byte).

Kiểm tra đối chiếu ngẫu nhiên `32` ảnh `train` (`4` ảnh mỗi lớp) trực tiếp với ZIP gốc cho sai khác tối đa `max_rgb_diff = 0` và `max_mask_diff = 0`. Toàn bộ `25.331` ảnh gốc trong gói training đều có `exif_rotated_count = 0` (không có ảnh yêu cầu xoay EXIF, nhưng bước `exif_transpose` vẫn được giữ để đảm bảo tái tạo nhất quán).

### Pseudo-mask tự động 320x320 và giới hạn

Mặt nạ trong `masks/` là **pseudo-mask tự động chưa có bác sĩ da liễu gán nhãn**, được sinh trên bản sao ảnh xám riêng của từng ảnh RGB 320x320 (không làm biến đổi pixel RGB lưu trữ):

1. Chuyển sang ảnh xám, làm mờ Gauss `5x5`.
2. Phát hiện viền đen ống soi nối với bốn cạnh ảnh (`gray <= 35` và `max(R, G, B) <= 45`), giãn vùng viền bằng nhân elip `9x9` (có chốt bảo vệ giữ tối thiểu `5%` diện tích hợp lệ).
3. Tính ngưỡng Otsu vùng tối chỉ trên các điểm ảnh hợp lệ không thuộc viền đen.
4. Đóng và mở hình thái học bằng nhân elip `7x7` (`2` lượt mỗi bước), sau đó xóa lại vùng viền đen đã giãn để tổn thương gần mép không dính vào viền ống soi.
5. Giữ thành phần liên thông 8 hướng lớn nhất (ưu tiên thành phần gần tâm hơn nếu diện tích đạt ít nhất `85%` thành phần lớn nhất) và lấp các lỗ kín bên trong thành phần chính.
6. Lưu dạng ảnh xám `L` PNG nhị phân chỉ gồm hai giá trị `0` và `255`.

Thống kê thực tế trên toàn bộ `25.331` mặt nạ đã kiểm định:

| Tập | Số lượng | Mask rỗng (`0%`) | `< 3%` | `> 92%` | Tổng fallback ROI (`<3%` hoặc `>92%`) | Phân vị p10 / p50 / p90 |
| :--- | --: | --: | --: | --: | --: | :---: |
| `train` | `20.308` | `45` (`0,22%`) | `1.439` (`7,09%`) | `16` (`0,08%`) | `1.455` (`7,16%`) | `3,93%` / `17,36%` / `46,13%` |
| `val` | `2.448` | `9` (`0,37%`) | `178` (`7,27%`) | `2` (`0,08%`) | `180` (`7,35%`) | `3,79%` / `17,18%` / `45,87%` |
| `test` | `2.575` | `13` (`0,50%`) | `205` (`7,96%`) | `4` (`0,16%`) | `209` (`8,12%`) | `3,41%` / `16,85%` / `47,78%` |

Kiểm tra trực quan lưới mẫu `train` 8 lớp cho thấy bộ phát hiện viền đen đã loại phần lớn bốn góc đen ống soi, tuy nhiên pseudo-mask vẫn có giới hạn: một số ảnh có bóng tối xám sát rìa lỗ ống soi (sáng hơn ngưỡng `35`), thước đo hoặc miếng dán màu có thể bị bắt nhầm; các tổn thương `AK`/`SCC` màu hồng hoặc vảy sáng ít tương phản có thể cho mặt nạ rỗng (`0%`) hoặc tràn toàn khung (`100%`). Vì vậy, pipeline cắt ROI giữ nguyên quy tắc quay về ảnh đủ khung khi diện tích mặt nạ dưới `3%` hoặc trên `92%`, không thay ảnh gốc bằng ảnh crop hay mặt nạ giả.

## Từ điển dữ liệu 9 cột trong `labels.csv`

Tệp `labels.csv` giữ nguyên thứ tự `25.331` dòng, `9` cột và nguyên trạng giá trị từng cột từ bảng phân hoạch gốc; chỉ đổi phần mở rộng của `image_path` từ `.jpg` sang `.png`. Dấu vân tay phân hoạch `partition_fingerprint_sha256` là `19400e84895889a658f233203a97b9ab41824435bc0a76362087ca5f10d8afc6`, mã băm `labels.csv` SHA-256 là `ab152504e064879e3ddced96f90e152e85343501ea65ab1b3a301d33556e048c`.

| STT | Tên cột | Kiểu dữ liệu | Số dòng khuyết (%) | Miền giá trị và định dạng | Vai trò và quy tắc chống rò rỉ khi huấn luyện |
| :-: | :--- | :--- | :---: | :--- | :--- |
| 1 | `image` | `string` | `0` (`0,00%`) | `25.331` mã ảnh duy nhất (gồm `2.074` mã có hậu tố `_downsampled`, không va chạm khi bỏ hậu tố). | Khóa chính tra cứu tệp. Cấm đưa vào ma trận đặc trưng `X`. |
| 2 | `label` | `string` | `0` (`0,00%`) | `8` mã chẩn đoán: `MEL`, `NV`, `BCC`, `AK`, `BKL`, `DF`, `VASC`, `SCC`. Khớp `100%` với `ISIC_2019_Training_GroundTruth.csv` (`0` dòng `UNK`). | Biến mục tiêu `y`, ánh xạ sang `0..7` qua `CLASS_TO_IDX` trong `src/config.py`. |
| 3 | `split` | `string` | `0` (`0,00%`) | `train` (`20.308`), `val` (`2.448`), `test` (`2.575`). | Giữ cố định phân hoạch gốc. Chỉ `.fit()` trên `train`; khóa `test` cho một lần đánh giá cuối. |
| 4 | `image_path` | `string` | `0` (`0,00%`) | Đường dẫn tương đối `images/<split>/<label>/<image>.png`. | Nạp ảnh RGB `320x320` lossless từ `data/raw/`. Không đưa tên thư mục lớp vào `X`. |
| 5 | `mask_path` | `string` | `0` (`0,00%`) | Đường dẫn tương đối `masks/<split>/<label>/<image>.png`. | Pseudo-mask nhị phân `0/255` phục vụ EDA, thử nghiệm cắt ROI và Mini U-Net trên `train`. |
| 6 | `lesion_id` | `string` | `2.084` (`8,23%`) | `11.847` mã tổn thương phân biệt (rời nhau hoàn toàn giữa `train`, `val`, `test`). | Khóa gom cụm `StratifiedGroupKFold` và Cluster Bootstrap. Mỗi dòng khuyết gán `"singleton_" + image`. Cấm đưa `lesion_id` và tiền tố nguồn vào `X`. |
| 7 | `age_approx` | `float` | `437` (`1,73%`) | Tuổi xấp xỉ bước `5` năm (`0` đến `85`). Khớp `100%` với `ISIC_2019_Training_Metadata.csv`. | Đặc trưng lâm sàng tùy chọn, điền khuyết bằng trung vị `train` kèm cờ `age_missing`. |
| 8 | `sex` | `string` | `384` (`1,52%`) | `male`, `female`, để trống khi không rõ. | Đặc trưng lâm sàng tùy chọn, chuyển giá trị trống thành `"unknown"`. |
| 9 | `anatom_site_general` | `string` | `2.631` (`10,39%`) | `8` vùng giải phẫu theo ISIC 2019. | Đặc trưng lâm sàng tùy chọn, chuyển giá trị trống thành `"unknown"`. |

## Phân bố 8 lớp và hợp đồng chỉ số `H1`

| Chỉ số `H1` | Mã lớp | Nhóm quyết định | Train | Val | Test | Tổng cộng (%) |
| :-: | :-: | :--- | --: | --: | --: | --: |
| `0` | `MEL` | Chuyển khám | `3.695` | `386` | `441` | `4.522` (`17,85%`) |
| `1` | `NV` | Lành tính | `10.284` | `1.284` | `1.307` | `12.875` (`50,83%`) |
| `2` | `BCC` | Chuyển khám | `2.591` | `339` | `393` | `3.323` (`13,12%`) |
| `3` | `AK` | Chuyển khám | `725` | `57` | `85` | `867` (`3,42%`) |
| `4` | `BKL` | Lành tính | `2.115` | `248` | `261` | `2.624` (`10,36%`) |
| `5` | `DF` | Lành tính | `186` | `31` | `22` | `239` (`0,94%`) |
| `6` | `VASC` | Lành tính | `186` | `41` | `26` | `253` (`1,00%`) |
| `7` | `SCC` | Chuyển khám | `526` | `62` | `40` | `628` (`2,48%`) |
| | **Tổng** | **36,87% chuyển khám** | **20.308** | **2.448** | **2.575** | **25.331 (100%)** |

Tỷ lệ mất cân bằng giữa `NV` và `DF` là `53,87:1`. Các mô hình và báo cáo tiếp tục dùng Balanced Accuracy, Macro-F1 và độ nhạy nhóm chuyển khám đã hiệu chỉnh xác suất.

## Giấy phép và trích dẫn nguồn dữ liệu

Bộ dữ liệu tuân theo giấy phép **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** cho mục đích học thuật và nghiên cứu phi thương mại. Nguồn phân hoạch chống rò rỉ theo tổn thương được giữ từ bộ Kaggle [ISIC 2019 Preprocessed, Leakage-Free Split](https://www.kaggle.com/datasets/sudarsan007r/isic-2019-preprocessed-leakage-free-split) (`StratifiedGroupKFold` 5 fold, `seed = 42`, giữ 1 fold chia đôi thành `val` và `test`). Ghi công bốn nguồn dữ liệu gốc:

1. **ISIC 2019 Challenge:** International Skin Imaging Collaboration (`https://challenge.isic-archive.com/data/#2019`).
2. **HAM10000 (ViDIR Group, Medical University of Vienna):** Tschandl, P., Rosendahl, C., & Kittler, H. (2018). *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Scientific Data, 5, 180161. `https://doi.org/10.1038/sdata.2018.161`
3. **BCN_20000 (Department of Dermatology, Hospital Clínic de Barcelona):** Combalia, M. et al. (2019). *BCN20000: Dermoscopic lesions in the wild.* `arXiv:1908.02288` (cùng bản công bố Hernández-Pérez, C. et al., *Scientific Data*, 11, 641, 2024).
4. **MSK Dataset (Memorial Sloan Kettering Cancer Center):** Codella, N. C. et al. (2018). *Skin lesion analysis toward melanoma detection: A challenge at the 2017 ISBI.* IEEE 15th ISBI, pp. 168-172 (`arXiv:1710.05006`).
