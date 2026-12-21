# Kết quả UCF và UCF + SBI

AUC và ACC theo khung hình, đơn vị %. Điểm thay đổi so với bản tái lập mới.

| Bộ dữ liệu | AUC paper | AUC tái lập | AUC + SBI | Δ AUC | ACC tái lập | ACC + SBI |
|---|---:|---:|---:|---:|---:|---:|
| Celeb-DF-v2 | 82.40 | 69.51 | 70.33 | +0.82 | 67.67 | 66.13 |
| DeepFakeDetection | 94.50 | 85.44 | 86.62 | +1.19 | 83.00 | 85.75 |
| DFDC | 80.50 | 70.23 | 68.13 | -2.09 | 63.53 | 61.77 |
| **Trung bình ba tập ngoài** | 85.80 | 75.06 | 75.03 | -0.03 | 71.40 | 71.22 |
| FF++ c23 test | — | 97.81 | 98.29 | +0.47 | 94.69 | 94.41 |
| UADFV | — | 84.29 | 77.06 | -7.24 | 76.09 | 68.89 |
| DFDCP | — | 74.02 | 79.25 | +5.23 | 67.90 | 71.15 |
| FF-validation | — | 98.27 | 98.46 | +0.19 | 95.42 | 94.65 |

Mục tiêu 90,80% AUC. Bản SBI chênh -15.77 điểm so với mục tiêu.
Khoảng bootstrap 95% cho thay đổi AUC của SBI so với tái lập mới là [-1.04, +0.94] điểm.
Chỉ chọn checkpoint theo FF++ validation. Mỗi cấu hình train một lần. Danh sách ảnh chính xác trong paper chưa được công bố trong tài liệu đang có.
