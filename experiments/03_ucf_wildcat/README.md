# Experiment 3 · UCF với WILDCAT

[Báo cáo PDF](../../documents/report/ucf_wildcat.pdf) · [Kết quả gốc](results.json) · [Lần A](replicate/results.json) · [Tổ hợp](ensemble/results.json) · [Khoảng tin cậy AUC](auc_intervals.json)

## Câu hỏi và kết quả chính

Liệu việc chấm điểm từng vùng trước khi gộp có giúp UCF phát hiện dấu vết giả mạo trên dữ liệu ngoài FF++? Mục tiêu là tăng 5 **điểm phần trăm** ACC so với checkpoint FF-ALL cũ, đồng thời kiểm tra AUC, ACC cân bằng và kết quả trên UADFV.

Kết quả trên cùng 251.077 ảnh ngoài FF++, theo phần trăm. Dùng ngưỡng 0,5. Mỗi tập đóng góp 1/3 vào trung bình, bất kể số khung hình.

| Cách tính điểm | ACC | ACC cân bằng | AUC | AUC video | Nhận đúng thật | Nhận đúng giả |
|---|---:|---:|---:|---:|---:|---:|
| UCF gốc | 64,32 | 67,62 | 75,64 | 80,16 | 80,85 | 54,39 |
| Trung bình logit cục bộ | 64,82 | 67,71 | 75,66 | 80,00 | 79,88 | 55,54 |
| WILDCAT | 71,02 | 67,54 | 75,26 | 79,49 | 61,43 | 73,64 |
| Kết hợp | 68,38 | 68,20 | 75,54 | 79,88 | 71,31 | 65,09 |

WILDCAT tăng 6,70 điểm ACC (khoảng bootstrap 95% từ +6,24 đến +7,16), nhưng giảm 0,38 điểm AUC. 89,53% ảnh DFD là giả nên việc tăng tỷ lệ dự đoán giả có lợi cho ACC trên tập này. Trên [UADFV](holdout.json), ACC giảm từ 84,38% xuống 77,51%. Chỉ đổi ngưỡng UCF gốc để tối đa hóa ACC trên validation FF++ đã cho 71,21% ACC ngoài tập và 68,20% ACC cân bằng. Vì thế chưa thể quy mức tăng ACC cho năng lực phân biệt tốt hơn của WILDCAT.

## Phân tích bổ sung với hai checkpoint

Ở ngưỡng 0,5, bản kết hợp hai checkpoint và hai cách gộp (hybrid) đạt 69,75% ACC, 69,19% ACC cân bằng và 76,79% AUC. So với UCF gốc một checkpoint, chênh lệch tương ứng là +5,43, +1,56 và +1,15 điểm. Khoảng bootstrap 95% cho chênh lệch ACC là [+5,03, +5,85], cho AUC là [+0,79, +1,48]. Các khoảng này chưa hiệu chỉnh cho việc so sánh nhiều biến thể.

| Bộ test | ACC gốc | ACC tổ hợp hybrid | AUC gốc | AUC tổ hợp hybrid |
|---|---:|---:|---:|---:|
| Celeb-DF v2 | 56,97 | 65,18 | 71,74 | 73,74 |
| DFD | 72,66 | 79,10 | 84,11 | 84,71 |
| DFDC | 63,33 | 64,97 | 71,06 | 71,91 |
| UADFV riêng | 84,38 | 82,41 | 92,50 | 94,68 |

Tổ hợp hai UCF giữ nguyên pooling đã đạt 76,70% AUC. Chênh lệch AUC do thêm nhánh kết hợp chỉ +0,08 điểm khi tính từ số chưa làm tròn, khoảng 95% từ −0,001 đến +0,170 điểm. Với cùng hai checkpoint, chỉ đổi ngưỡng UCF theo ACC validation cho 71,11% ACC và 69,30% ACC cân bằng. Không có bằng chứng nhất quán rằng WILDCAT cải thiện khả năng xếp hạng. Chưa nên thay mặc định của baseline. Đặc biệt, phải kiểm tra tỷ lệ báo nhầm ảnh thật nếu dùng trên dữ liệu có ít ảnh giả.

## Đối chiếu paper và mã nguồn

- [Yan và cộng sự, UCF, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Yan_UCF_Uncovering_Common_Features_for_Generalizable_Deepfake_Detection_ICCV_2023_paper.pdf), hình 3–4 và công thức 9. Hai Xception không chia sẻ tham số. Một nhánh mã hóa nội dung, nhánh còn lại tách dấu vết chung và dấu vết đặc thù. Bộ giải mã dùng AdaIN để tự tái tạo và tái tạo chéo. Hai đầu phân loại học nhãn nhị phân và phương pháp làm giả. Hệ số của loss đặc thù, tái tạo và tương phản lần lượt là 0,1, 0,3 và 0,05. Margin bằng 3.
- Bảng 1 so sánh FF-ALL và bốn trường hợp bỏ từng phương pháp làm giả. Bảng 3 kiểm tra nén mạnh c40 và ba tập ngoài. Bảng 4–7 tách tác dụng của từng thành phần và so sánh backbone. [Phụ lục](https://openaccess.thecvf.com/content/ICCV2023/supplemental/Yan_UCF_Uncovering_Common_ICCV_2023_supplemental.pdf) có chi tiết hoán đổi đặc trưng, hình ảnh t-SNE, AP, EER và độ nhạy theo hệ số loss, margin. AUC FF-ALL công bố tính từ ba ô bảng 1 là 85,80%. Mức 82,80% của cột cuối bao gồm cả 4 cấu hình bỏ phương pháp.
- [Lần tái lập](../../documents/report/ucf_reproduction.pdf) đã huấn luyện 5 cấu hình c23 của DeepfakeBench. Chưa có điểm c40 và không biết chính xác danh sách ảnh test của tác giả. Mã địa phương giữ exit flow Xception rồi giảm 2.048 kênh xuống 512 bằng adjust_channel, khác sơ đồ phụ lục. Block chung tạo 256 kênh, MLP có hai lớp tuyến tính. Các thay đổi của thí nghiệm này nằm trong [wildcat.py](wildcat.py), giữ nguyên toàn bộ mô hình gốc.
- [Durand và cộng sự, WILDCAT, CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/papers/Durand_WILDCAT_Weakly_Supervised_CVPR_2017_paper.pdf), công thức (3). Ở đây dùng phép gộp không gian trên một bản đồ chênh lệch logit nhị phân. Đây là biến thể suy luận, không huấn luyện transfer layer đa bản đồ của paper. UCF gốc lấy trung bình 8×8 trước MLP. Nhánh mới dùng chính MLP đó tại 64 vị trí, chọn 16 điểm cao nhất và 16 thấp nhất, rồi lấy (trung bình cao + 0,25 × trung bình thấp) / 1,25. Mẫu số giữ thang điểm khi mọi vùng đồng thuận. Bản kết hợp lấy trung bình hai chênh lệch logit. Tỷ lệ 1/4, hệ số 0,25 và trọng số 1/2 cố định trước khi xem kết quả test.

## Cách chạy

Chạy trong thư mục này với môi trường deepfake-week5 của Experiment 1. Suy luận cần CUDA vì DeepfakeBench kiểm tra GPU ngay khi import. Đọc manifest gốc, truyền đường dẫn ổ đang gắn bằng --rgb-root. DFDC-test vẫn dùng liên kết có sẵn ở Experiment 1. Không cần thay đường dẫn trong các thí nghiệm cũ.

```bash
PY="$HOME/miniconda3/envs/deepfake-week5/bin/python"
DATA=/path/to/datasets
A=/path/to/second/ckpt_best.pth
BASE=../01_reproduce_ucf/runs/ucf_2026-12-01-19-24-36/test/FF-validation/ckpt_best.pth
export OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mplucf
"$PY" -m unittest -v
"$PY" extract.py --rgb-root "$DATA/rgb"
"$PY" holdout.py "$DATA"
"$PY" evaluate.py
"$PY" extract.py --rgb-root "$DATA/rgb" --checkpoint "$A" --output replicate/runs
"$PY" holdout.py "$DATA" --checkpoint "$A" --output replicate/runs
"$PY" evaluate.py --input replicate/runs --output replicate/results.json
"$PY" ensemble.py
"$PY" uncertainty.py
"$PY" report.py
```

Dự đoán trên khuôn mặt đã cắt và căn chỉnh. Mỗi dòng JSON trên stdout chứa điểm giả sau sigmoid cho bốn cách gộp. Có thể bỏ đối số checkpoint thứ hai để dùng một mô hình. Điểm này chưa được hiệu chỉnh thành xác suất đáng tin cậy cho từng người.

```bash
"$PY" predict.py ../01_reproduce_ucf/data/rgb/DFDC-test/frames/aalscayrfi/000.png --checkpoint "$BASE" --checkpoint "$A"
```

## Quy trình kiểm chứng

- Mỗi lượt chạy kiểm tra dự đoán gốc với UCFDetector trên batch đầu từng tập. Ảnh RGB 256×256, chuẩn hóa mean và std bằng 0,5. Đọc đủ từng manifest theo thứ tự cố định, dừng nếu ảnh bị lỗi. SHA-256 của checkpoint và manifest nằm trong JSON. Dùng float32, batch 96 và channels-last. Chênh lệch ACC giữa lần đo lại và log trước đó dưới 0,007 điểm trên từng tập. Các phép so sánh dùng baseline đo lại cùng lượt.
- ACC ở ngưỡng cố định dùng logit > 0. Hai biến thể kiểm soát chọn ngưỡng riêng cho mỗi cách tính điểm trên FF-validation. Trường val_threshold_acc dùng ngưỡng tối đa hóa ACC cân bằng. Trường val_acc_optimal_acc dùng ngưỡng tối đa hóa ACC thông thường. Cả hai dùng quy tắc ≥ của ROC. Không tối ưu ngưỡng trên test.
- Bootstrap ghép cặp theo video, lấy mẫu lại trong từng lớp, giữ mọi khung hình cùng video. Seed 1024. Khoảng 95% là phân vị 2,5% và 97,5%. Các video khác nhau có thể cùng danh tính. Khoảng tin cậy chỉ đo độ bất định khi lấy mẫu video, không đo biến thiên huấn luyện.
- Lần A và tổ hợp là kiểm tra bổ sung được quyết định sau khi đã thấy một phần kết quả. Hai lần dùng cùng seed, checkpoint khác nhau. Tổ hợp lấy trung bình đều chênh lệch logit theo ảnh trước sigmoid, đối chiếu cả với UCF một lần và tổ hợp UCF giữ pooling gốc. Tổ hợp cần hai lượt backbone. Không đưa UADFV vào trung bình ba tập. Đối chiếu kích thước và CRC của PNG với kho FF++ train chỉ kiểm tra trùng file, chưa xác minh trùng danh tính hoặc video nguồn.
