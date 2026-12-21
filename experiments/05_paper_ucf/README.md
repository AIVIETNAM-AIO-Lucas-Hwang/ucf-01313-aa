# Thí nghiệm 05 · Tái lập UCF và thêm Self-Blended Images

[Báo cáo PDF](../../documents/report/ucf_paper_sbi.pdf) · [Bảng kết quả](results/results.md) · [Số liệu chi tiết](results/results.json) · [Kiểm tra tổ hợp](results/ensemble.json)

Hai lượt train và test kết thúc ngày 21/12/2026. Bản tái lập đạt 75,06% AUC. Thêm SBI đạt 75,03%. Mức thay đổi −0,03 điểm, khoảng bootstrap 95% từ −1,04 đến +0,94 điểm. Kết quả chưa cho thấy SBI cải thiện tổng quát hóa. Thử nghiệm bổ sung sau khi xem kết quả dùng trung bình logit đều hai mô hình cho 76,62% AUC, còn cách mục tiêu 14,18 điểm. Tổ hợp này cần hai lượt suy luận. Chạy `python ensemble_check.py` rồi `python report.py` sau khi có kết quả để tạo lại phần bổ sung và báo cáo.

## Mốc so sánh

Đo **ROC AUC theo từng ảnh**, lấy trung bình không trọng số của Celeb-DF v2, DFD và DFDC. [UCF, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Yan_UCF_Uncovering_Common_Features_for_Generalizable_Deepfake_Detection_ICCV_2023_paper.pdf) bảng 1, dòng Ours, ba cột FF-ALL lần lượt là 82,4%, 94,5% và 80,5%. Trung bình là 85,8%, khớp bảng 4 của phụ lục. Đích là 90,8%, tức tăng 5 điểm phần trăm. Cột Avg. 82,8% ở bảng 1 bao gồm cả bốn biến thể bỏ từng phương pháp. ACC được ghi kèm ở ngưỡng cố định 0,5.

## Kiến trúc tái lập

- [Phụ lục, hình 1–2](https://openaccess.thecvf.com/content/ICCV2023/supplemental/Yan_UCF_Uncovering_Common_ICCV_2023_supplemental.pdf) cho thấy hai Xception khởi tạo cùng trọng số ImageNet nhưng không chia sẻ tham số. Dừng ở block 12, thu bản đồ 1024 × 8 × 8. Bỏ các tích chập separable ở cuối và lớp adjust_channel của DeepfakeBench.
- Mỗi nhánh common và specific gồm ba lớp Conv 1×1, 512 kênh, BN và ReLU, sau đó một Conv 1×1, 256 kênh và ReLU. Con số 512 là chiều trung gian. Chọn theo các khối và kích thước cơ sở trong hình khi mô tả bằng chữ không nhất quán. Hai đầu dùng average pooling, Linear 256 → 512 → 2 hoặc 5, ReLU như hình. Bias cuối khởi tạo 2 để ReLU hoạt động ngay. Khi suy luận chỉ chạy nhánh dấu vết chung.
- Bộ giải mã dùng hai tầng AdaIN, điều khiển bằng MLP từ dấu vết. Tự tái tạo và tái tạo chéo đều lấy ảnh mang nội dung làm đích. Theo công thức 9, hệ số loss chung, riêng, tái tạo, tương phản là 1, 0,1, 0,3 và 0,05. Margin bằng 3. Phép hoán đổi giữ nhãn riêng trong từng phương pháp và nhãn chung trong từng lớp thật hoặc giả. Xác suất 0,7 theo mã tham chiếu. Chiều trung gian decoder, nội suy và cách khởi tạo bias là lựa chọn triển khai do paper thiếu chi tiết.
- Hai lượt khởi tạo lại từ ImageNet. Cấu hình sbi thay ngẫu nhiên 50% cặp train bằng ảnh thật và bản tự ghép tạo tại thời điểm đọc. Mở rộng đầu specific thành 6 lớp để không gán ảnh tự ghép cho một phương pháp có sẵn. Theo [Shiohara & Yamasaki, CVPR 2022, mục 3](https://openaccess.thecvf.com/content/CVPR2022/papers/Shiohara_Detecting_Deepfakes_With_Self-Blended_Images_CVPR_2022_paper.pdf), dùng vùng bao lồi từ landmarks, thay đổi màu, độ nét và tỉ lệ, dịch chuyển, làm biến dạng mask và làm mượt hai lần. Biến thể này dùng nhiễu nội suy trên lưới và giữ số bước mỗi epoch như baseline. Hai mô hình dừng sớm ở các epoch khác nhau.

## Dữ liệu và kiểm soát thí nghiệm

[Kiểm tra dữ liệu](split_audit.json) dùng danh sách ID trong kho FF++ c23, không trùng video nguồn giữa các tập. Danh sách có 720 video nguồn train, 140 validation và 140 test. Phụ lục ghi 740 video train, khác danh sách thực tế. Mỗi video sử dụng tối đa 32 ảnh có sẵn từ lần tái lập trước. Giữ nguyên ảnh mặt RGB 256 × 256 đã cắt, chuẩn hóa về [−1, 1]. Đối chiếu CRC và dung lượng cache train và validation với kho ảnh, đo độ nghiêng đường nối hai mắt từ 22.993 bộ landmarks train. Không thể xác nhận quy trình căn chỉnh và chọn ảnh trùng hoàn toàn với bài gốc khi thiếu danh sách ảnh tác giả dùng.

Cả hai lượt dùng cùng các phép lật ngang, đổi sáng và tương phản, nén JPEG. Mỗi epoch 91.891 cặp, tối đa 16 thật và 16 giả mỗi batch. Dùng Adam 0,0002, weight decay 0,0005, BF16 trong lúc train, FP32 khi đánh giá. Seed 1024. Chọn checkpoint tốt nhất theo FF++ validation AUC. Đánh giá cuối epoch 1, sau đó giữa và cuối epoch. Dừng từ epoch 6 nếu AUC tốt nhất không tăng đủ 0,001 trong 3 epoch, tối đa 15 epoch. Mỗi cấu hình chạy một lần.

Sau khi cả hai lượt kết thúc, kiểm tra SHA-256 rồi mới chạy test. Đối chiếu manifest, nhãn và nhóm video với lần tái lập trước. FF++ test c23, UADFV và DFDC Preview được báo riêng. DFDC Preview chỉ dùng video có ảnh thuộc mục test trong dataset.json. Không dùng c23 thay cho kết quả c40 của paper. Khoảng bootstrap 95% cho chênh lệch được lấy từ 1.000 lần lấy mẫu lại video ghép cặp theo lớp, riêng UADFV lấy theo cặp nguồn. Khoảng này không bao gồm biến thiên giữa các lượt huấn luyện. Các tập ngoài đã từng được xem trong các thí nghiệm trước.

## Theo dõi và tái chạy

- Nhật ký train của hai cấu hình gồm [Tái lập](results/paper/train.jsonl) · [Cải tiến](results/sbi/train.jsonl)
- Hai tệp kết quả sau khi hoàn tất là `runs/results.md` và `runs/results.json`.
- Dùng `watch -t -n 2 python3 monitor.py` để xem tiến độ. Đóng monitor không dừng dịch vụ.
- `bash run.sh` chạy tuần tự, có khóa tránh chạy trùng và khôi phục từ epoch hoàn chỉnh gần nhất. Sau khi gián đoạn, chuỗi augmentation của các worker có thể khác. Thư mục runs lưu cả latest.pt để tiếp tục và best.pth để chấm. Đường dẫn dữ liệu gốc lấy từ UCF_DATA, mặc định `$HOME/datasets`.
- Môi trường Python dùng chung với các thí nghiệm trước. Cần dữ liệu, manifest, backbone và mã DeepfakeBench của thí nghiệm 01, tiện ích từ thí nghiệm 03–04. Chạy `python data.py` để kiểm tra lại dữ liệu, sau đó `python -m unittest -v` trong thư mục này.

## Dựng lại báo cáo đã công bố

Chạy `python report.py` với NumPy và Matplotlib từ thư mục thí nghiệm 05. Nếu chưa chạy thí nghiệm mới, chương trình đọc số liệu và nhật ký trong `results/`. Các tệp này lưu cấu hình và mã băm tại thời điểm huấn luyện. Bản mã công khai thay đường dẫn riêng của máy trong `data.py` bằng mặc định `$HOME/datasets`.

Để huấn luyện, chuẩn bị dữ liệu và trọng số ImageNet theo [thí nghiệm 01](../01_reproduce_ucf/README.md). Đặt `UCF_DATA` trỏ đến thư mục có `FaceForensics++.zip`, `UADFV.zip`, `DFDCP.zip` và `rgb/`. Đặt `UCF_PYTHON` trỏ đến Python trong môi trường CUDA. Giữ nguyên các manifest và liên kết DFDC-test của thí nghiệm 01 để có thể đối chiếu kết quả. Repo không chứa ảnh, checkpoint hay điểm dự đoán của từng ảnh.
