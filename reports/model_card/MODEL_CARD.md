# Phiếu mô tả mô hình (Model Card): Hệ thống phân loại tổn thương da và ngưỡng chuyển khám ISIC 2019

> **Cảnh báo an toàn y khoa:** Công cụ hỗ trợ sàng lọc trên ảnh soi da, chưa kiểm định cho da châu Á, không thay thế chẩn đoán của bác sĩ chuyên khoa.

Tài liệu này tóm tắt thông số kỹ thuật, dữ liệu, hiệu năng định lượng trên tập kiểm thử bị khóa, phân tích sai số và giới hạn lâm sàng theo chuẩn Model Cards (Mitchell et al., 2019).

## 1. Thông tin mô hình (Model details)

- **Bài toán và phiên bản:** Phân loại 8 nhóm tổn thương da trên ảnh soi da (`224x224` RGB) kèm bộ phát hiện ngoài phân phối (OOD) và khuyến nghị chuyển khám tuyến chuyên khoa cho nhóm 4 bệnh lý ác tính/tiền ác tính (`MEL`, `BCC`, `SCC`, `AK`). Định danh mô hình khóa: `ensemble_4models_tta4x`.
- **Kiến trúc tổ hợp 4 mô hình từ 3 họ mạng:** Tổ hợp trung bình trọng số logits trên ảnh đầy đủ `224x224` với tăng cường khi suy luận `4x` đối xứng (ảnh gốc, lật ngang, lật dọc, xoay 180 độ), kết hợp siêu dữ liệu bệnh nhân qua mạng Gated Fusion và Modality Dropout (`p = 0,3`) ở 3 mô hình đa phương thức:
  - `ConvNeXt-Tiny + Meta H3` (trọng số `0,45`): tinh chỉnh 2 giai đoạn (`WeightedRandomSampler` lũy thừa `0,6`, `label_smoothing = 0,05`, `drop_path = 0,2`).
  - `EfficientNet-B0 + Meta H3` (trọng số `0,25`): tinh chỉnh 2 giai đoạn (`WeightedRandomSampler` lũy thừa `0,5`).
  - `EfficientNet-B0 Visual` (trọng số `0,20`): chỉ dùng ảnh với `WeightedRandomSampler` (`0,5`).
  - `ResNet-50 + Meta H3` (trọng số `0,10`): kiến trúc thế hệ phần dư chuẩn với Gated Fusion (`WeightedRandomSampler` `0,6`).
- **Hậu xử lý và thành phần phụ trợ:**
  - Hiệu chỉnh xác suất bằng Temperature Scaling (`T* = 0,974349`, khớp duy nhất trên `val` theo NLL, `models/calibration_temp.json`).
  - Cổng OOD kết hợp khoảng cách Mahalanobis (`ngưỡng 39,7253`), khoảng cách Cosine (`0,5557`) trên đặc trưng `ConvNeXt-Tiny` đóng băng (`train`) và entropy chuẩn hóa (`0,78`, `AUROC = 1,0000` trên 91 ảnh ngoài phân phối, `1,76%` báo giả trên `val`).
  - Tùy chọn cắt ROI tự động bằng `Mini U-Net` (`MobileNetV2`, `~6,6M` tham số, `models/mini_unet.pt`, đạt `Dice = 0,9217` và `IoU = 0,8840` trên `test`).
- **Đường dẫn cấu hình tương đối:** `models/calibration_temp.json`, `models/referral_config.json`, `models/metadata_preprocessor.joblib`, `models/ood_detector.npz`, `app/streamlit_app.py`.

## 2. Mục đích sử dụng và phạm vi ngoài chỉ định (Intended use)

- **Người dùng và bối cảnh mục tiêu:** Bác sĩ tuyến cơ sở, điều dưỡng sàng lọc và nhóm nghiên cứu học máy y tế sử dụng như công cụ hỗ trợ phân tầng chuyển khám dựa trên tổng xác suất đã hiệu chỉnh `s_refer = p_MEL + p_BCC + p_SCC + p_AK` so với ngưỡng khóa `tau* = 0,323234` (chọn trên `val` tại mục tiêu `Sensitivity >= 0,90`).
- **Trường hợp ngoài phạm vi (Out-of-scope):** Không dùng để chẩn đoán xác định thay thế thăm khám lâm sàng và giải phẫu bệnh; không dùng cho ảnh chụp điện thoại thông thường không có kính soi da, ảnh vùng niêm mạc hoặc ngoài 8 lớp nhãn ISIC 2019; không tự động áp dụng lâm sàng cho quần thể người Việt Nam và châu Á khi chưa có dữ liệu kiểm định bản địa.

## 3. Dữ liệu, phân hoạch chống rò rỉ và bản quyền (Factors & data governance)

- **Bộ dữ liệu và phân hoạch gốc:** `25.331` ảnh soi da `224x224` chia không rò rỉ theo `lesion_id` gồm `train = 20.308`, `val = 2.448`, `test = 2.575` (`1.394` cụm tổn thương trên `test`). Tỷ lệ lệch lớp toàn tập là `53,87:1` giữa `NV` (`12.875` ảnh, `50,83%`) và `DF` (`239` ảnh, `0,94%`).
- **Kiểm định rò rỉ và xử lý khuyết mã:** Khẳng định giao tập `lesion_id` rỗng giữa `train`, `val`, `test`. Với `2.084` ảnh khuyết `lesion_id`, gán cụm đơn lẻ `"singleton_" + image` và quét trùng lặp bằng `pHash` kết hợp độ tương đồng cosine trên `MobileNetV3-Large`, phát hiện `9` cặp biên giới (`7` ảnh thuộc `test`, `2` ảnh thuộc `val`). Phân tích độ nhạy loại `7` ảnh nghi gần trùng trên `test` (`2.575 -> 2.568` ảnh, `1.394 -> 1.387` cụm, chi tiết tại `reports/tables/test_duplicate_sensitivity.csv`) xác nhận các chỉ số hầu như không đổi: `BalAcc 0,5228 -> 0,5231` (`+0,0004`), `Macro-F1 0,5237 -> 0,5241` (`+0,0004`), `MalSens 89,36% -> 89,45%` (`+0,08` điểm %), `Spec 72,52% -> 72,50%` (`-0,02` điểm %) và `RefRate 50,52% -> 50,58%` (`+0,06` điểm %). Chỉ dùng 3 trường lâm sàng hợp lệ khi khám (`age_approx`, `sex`, `anatom_site_general`, khớp biến đổi duy nhất trên `train`).
- **Bản quyền và nguồn dữ liệu gốc (CC BY-NC 4.0):** Bộ dữ liệu lưu hành phi thương mại theo giấy phép **CC BY-NC 4.0**, tổng hợp từ ISIC 2019, HAM10000 (Tschandl et al., 2018), BCN20000 (Combalia et al., 2019) và MSK (Codella et al., 2018).

## 4. Kết quả định lượng trên tập test bị khóa (Evaluation metrics)

### 4.1 Hiệu năng đa lớp, hiệu chỉnh và sàng lọc chuyển khám (`N = 2.575`, Cluster Bootstrap 95% CI, `B = 2.000`)

| Chỉ số tổng hợp / Sàng lọc tại `tau* = 0,323234` | Giá trị điểm | Khoảng tin cậy 95% | Ghi chú vận hành |
| :--- | :---: | :---: | :--- |
| Balanced Accuracy (8 lớp) | `0,5228` | `[0,4653, 0,5980]` | Accuracy tổng `0,7266`, Macro-F1 `0,5237` `[0,4645, 0,5807]` |
| Malignant Sensitivity (`MEL`, `BCC`, `SCC`, `AK`) | `89,36%` | `[86,17%, 92,29%]` | Phát hiện `857 / 959` ca ác tính/tiền ung thư, sót `102` ca |
| Melanoma Sensitivity (`MEL`) tại `tau*` | `80,50%` | `[73,78%, 86,45%]` | Chuyển khám `355 / 441` ca `MEL` (cứu `57` ca nhầm top-1) |
| Specificity / Referral Rate | `72,52%` / `50,52%` | `[68,75%, 76,10%]` / `[47,04%, 53,90%]` | Chuyển `1.301 / 2.575` ca (`PPV = 65,87%`, `NPV = 91,99%`) |
| Hiệu chỉnh xác suất (`ECE` / `Malignant ROC-AUC`) | `0,0314` / `0,9092` | `val ECE: 0,0231 -> 0,0206` | NLL `test = 0,7431`, Brier `test = 0,3778` |

### 4.2 Hiệu năng chi tiết theo 8 lớp (nhấn mạnh lớp hiếm `DF` và `VASC`)

| Lớp bệnh | Ảnh / Cụm | Recall (95% Cluster CI) | Precision | F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MEL` (Chuyển khám) | `441 / 159` | `0,5964` `[0,5000, 0,6831]` | `0,6074` | `0,6018` | `0,8902` | `0,6745` |
| `BCC` (Chuyển khám) | `393 / 145` | `0,7939` `[0,7222, 0,8583]` | `0,6681` | `0,7256` | `0,9549` | `0,7561` |
| `AK` (Chuyển khám) | `85 / 29` | `0,3765` `[0,2282, 0,5476]` | `0,3299` | `0,3516` | `0,9215` | `0,3269` |
| `SCC` (Chuyển khám) | `40 / 16` | `0,3250` `[0,1250, 0,5517]` | `0,2653` | `0,2921` | `0,9443` | `0,2643` |
| `NV` (Lành tính) | `1.307 / 867` | `0,8508` `[0,8178, 0,8829]` | `0,8735` | `0,8620` | `0,9443` | `0,9430` |
| `BKL` (Lành tính) | `261 / 153` | `0,4598` `[0,3838, 0,5388]` | `0,5634` | `0,5063` | `0,8744` | `0,5572` |
| `VASC` (Lành tính hiếm) | `26 / 12` | `0,4615` `[0,2142, 0,9286]` | `0,7059` | `0,5581` | `0,9747` | `0,6399` |
| `DF` (Lành tính hiếm) | `22 / 13` | `0,3182` `[0,0833, 0,6111]` | `0,2692` | `0,2917` | `0,9194` | `0,3791` |

Hai lớp hiếm `DF` (`22` ảnh) và `VASC` (`26` ảnh) có độ rộng khoảng tin cậy 95% rất lớn (`0,5279` và `0,7143`) và `PR-AUC` khiêm tốn (`0,3791` và `0,6399`) dù `ROC-AUC` vượt `0,91` do số mẫu âm tính lớn.

### 4.3 Phân tầng theo nhóm phụ và kiểm thử cặp ảnh thô (Mở rộng 2)

- **Nguồn bệnh viện:** `HAM` (`n=995`): `Bal Acc 0,5735`, `Mal Sens 86,03%`, `Referral Rate 28,44%`; `BCN` (`n=1.290`): `Bal Acc 0,4511`, `Mal Sens 92,31%`, `Referral Rate 73,02%`; `MSK` (`n=79`): `Bal Acc 0,6614`, `Mal Sens 60,87%`, `Referral Rate 27,85%`; `Unknown_Source` (`n=211`): `Bal Acc 0,6573`, `Mal Sens 58,62%`.
- **Vị trí giải phẫu, tuổi và giới:** Tại `palms/soles` (`n=92`), `Bal Acc` chỉ đạt `0,3190` với tỷ lệ chuyển khám `71,74%` (`NV` referral FPR `44,74%`: `50,0%` trên `BCN` `n=34` so với `0,0%` trên `HAM` `n=4`). Độ nhạy tăng theo tuổi (`<40` đạt `60,00%`, `40-65` đạt `84,93%`, `>65` đạt `97,39%` nhưng `Referral Rate` tăng tới `82,07%`); theo giới tính `male` đạt `Bal Acc 0,4947` (`Mal Sens 89,56%`) và `female` đạt `0,5573` (`89,21%`).
- **Mở rộng 2 trên `360` ảnh thô ISIC/HAM (`301` cụm tổn thương `test`, chỉ `center-crop` + `Resize`):** So với bản tiền xử lý Kaggle, `Balanced Accuracy` giảm từ `0,4771` xuống `0,3039` (`-0,1732`), `Macro-F1` từ `0,4853` xuống `0,3299`, `Malignant Sensitivity` từ `90,07%` xuống `75,18%`, `ECE` tăng từ `0,0728` lên `0,1835`, tỷ lệ đảo dự đoán top-1 đạt `34,17%` (`123 / 360`, McNemar `p = 8,78e-4`) và đảo quyết định chuyển khám đạt `18,06%` (`65 / 360`).

## 5. Phân tích lỗi, đường tắt, đạo đức y tế và khai báo minh bạch

- **Phân tích `36` ca lỗi phân tầng và kiểm định Grad-CAM (`48` ca):** Trong `36` ca lỗi độc lập cụm, `33,3%` (`12/36`) do tổn thương nhỏ hoặc sát viền đen ống kính, `30,6%` (`11/36`) do hình thái giao thoa (`amelanotic MEL`, `BCC/VASC`, `DF/NV`), `25,0%` (`9/36`) do mờ, lóa gel hoặc lông dày, và `11,1%` (`4/36`) do thước đo hoặc mực tím phẫu thuật (tương đồng phát hiện của Winkler et al., 2019). Sau khi khử nhiễu viền đen ống kính khỏi mặt nạ đánh giá, trên `48` ca kiểm định Grad-CAM (`36` ca sai + `12` ca đúng có nhiễu), ảnh đầy đủ đạt `41 / 48` ca (`85,4%`, độ phủ trung bình `0,6802`) tập trung từ `50%` trở lên vào tổn thương và vành lân cận; cắt ROI bằng `Mini U-Net` giữ nguyên tỷ lệ `41 / 48` (`85,4%`) nhưng nâng độ phủ trung bình lên `0,7177` (nhóm lỗi: `30 / 36`, `83,3%`, trung bình `0,6579 -> 0,6912`; nhóm đối chứng: `11 / 12`, `91,7%`, trung bình `0,7471 -> 0,7971`), riêng `3` ca viền tối (`ISIC_0063362`, `ISIC_0056431`, `ISIC_0064315`) giảm độ phủ do mặt nạ dự đoán của `Mini U-Net` còn bám góc đen.
- **Kiểm chứng đường tắt `palms/soles` (`N = 92`):** Can thiệp giữ nguyên pixel ảnh nhưng thay đổi `anatom_site_general` sang `"anterior torso"`, `"lower extremity"` và `"unknown"` làm giảm `P(MEL)` lần lượt `-0,1048` (`p = 8,15e-17`), `-0,1061` (`p = 1,19e-13`) và `-0,1514` (`p = 8,15e-17`), giảm `NV -> MEL` top-1 FPR từ `36,84%` xuống `18,42%` ở trạng thái `"unknown"`.
- **Giới hạn đạo đức và quần thể da châu Á:** Dữ liệu huấn luyện xuất phát từ Áo, Tây Ban Nha, Mỹ và Úc với đa số tông da sáng (Fitzpatrick I-III). Ở bệnh nhân Việt Nam và châu Á (Fitzpatrick III-V), nền da sẫm màu hơn và melanoma đầu chi phổ biến hơn (Daneshjou et al., 2022), do đó mô hình cần được tái hiệu chỉnh và kiểm định tiền cứu trên dữ liệu bản địa trước khi sử dụng ngoài môi trường nghiên cứu.
- **Khai báo sử dụng công cụ AI minh bạch:** Nhóm sử dụng trợ lý AI lập trình và rà soát cấu trúc mã nguồn cho các module hỗ trợ, kiểm thử đơn vị và biên tập tài liệu; toàn bộ thiết kế thực nghiệm chống rò rỉ dữ liệu, đối chiếu số liệu từ logs/CSVs thực thi và kết luận chuyên môn đều do nhóm trực tiếp kiểm chứng và chịu trách nhiệm.

## 6. Tài liệu tham khảo chính

1. Mitchell, M. et al. (2019). Model Cards for Model Reporting. ACM FAccT (FAT*), 220-229.
2. Tschandl, P. et al. (2018). The HAM10000 dataset. Scientific Data, 5, 180161.
3. Combalia, M. et al. (2019). BCN20000: Dermoscopic lesions in the wild. arXiv:1908.02288.
4. Codella, N. C. et al. (2018). Skin lesion analysis toward melanoma detection (ISIC 2017/2018). IEEE ISBI, 168-172.
5. Winkler, J. K. et al. (2019). Surgical skin markings and deep learning melanoma recognition. JAMA Dermatology, 155(10), 1135-1141.
6. Daneshjou, R. et al. (2022). Disparities in dermatology AI performance on a diverse, curated clinical image set. Science Advances, 8(32), eabq6147.
7. Guo, C. et al. (2017). On calibration of modern neural networks. ICML, 1321-1330.
8. Selvaraju, R. R. et al. (2017). Grad-CAM: Visual explanations from deep networks. IEEE ICCV, 618-626.
