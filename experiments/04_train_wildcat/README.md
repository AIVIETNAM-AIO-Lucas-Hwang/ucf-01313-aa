# Thí nghiệm 04 · Huấn luyện lại UCF + WILDCAT

Mục tiêu là đo khả năng tổng quát hóa của **một mô hình huấn luyện lại** so với FF-ALL trong thí nghiệm 01. Đầu ra chính được chọn trước là hybrid của thí nghiệm 03, ngưỡng logit > 0 (xác suất > 0,5). Đích là +5 điểm phần trăm ACC trung bình trên Celeb-DF v2, DFD và DFDC. Đọc thêm AUC, ACC cân bằng, tỷ lệ nhận đúng riêng từng lớp, AUC video và hai tập kiểm tra bổ sung.

## Huấn luyện

- Hai Xception khởi tạo từ ImageNet, mọi nhánh UCF được cập nhật. Giữ loss nhị phân, phân loại phương pháp, tái tạo và tương phản của [UCF](https://openaccess.thecvf.com/content/ICCV2023/papers/Yan_UCF_Uncovering_Common_Features_for_Generalizable_Deepfake_Detection_ICCV_2023_paper.pdf). Ảnh đầu vào RGB 256 × 256. Mỗi batch đầy đủ có 16 ảnh thật chọn ngẫu nhiên và 16 ảnh giả.
- Tái sử dụng MLP nhị phân theo hai cách. Một cách lấy trung bình feature map trước MLP, cách còn lại áp MLP tại 64 vị trí. Theo công thức (3) của [WILDCAT](https://openaccess.thecvf.com/content_cvpr_2017/papers/Durand_WILDCAT_Weakly_Supervised_CVPR_2017_paper.pdf), lấy 16 chênh lệch logit giả trừ thật lớn nhất và 16 nhỏ nhất. Điểm vùng bằng (trung bình nhóm cao + 0,25 × trung bình nhóm thấp) / 1,25. Đầu hybrid lấy trung bình điểm vùng và chênh lệch logit toàn ảnh. Dropout 0,2 ở đầu nhị phân khi huấn luyện.
- Mask FF++ chỉ dùng cho ảnh giả lúc train. Augmentation ảnh và mask cùng biến đổi hình học. Thêm 0,05 × KL từ phân bố mask gộp 8 × 8 đến softmax không gian của chênh lệch logit. Bỏ qua mask rỗng hoặc toàn tiền cảnh. Dùng đặc trưng trước phép hoán đổi của UCF để khớp đúng ảnh. Mask có ý nghĩa khác nhau giữa các phương pháp, chỉ dùng làm hướng dẫn vùng.
- Seed 1024, Adam 0,0002, weight decay 0,0005, BF16 khi train và float32 khi validation/test. Có 91.891 cặp mỗi epoch, thực hiện một lượt qua tất cả ảnh giả. Dữ liệu FF++ c23 gồm 114.884 ảnh train và 22.354 ảnh validation. Kiểm tra mã video nguồn không giao nhau. Đánh giá cuối epoch 1, sau đó giữa và cuối mỗi epoch. Chọn cực đại AUC validation FF++, dừng sau ít nhất 6 epoch nếu không cải thiện đủ 0,001 trong 3 epoch, giới hạn 15 epoch.
- Đây là so sánh cả quy trình mới với baseline cũ. Khác biệt còn bao gồm mask, số học hỗn hợp và ngẫu nhiên khi train. Không thể quy toàn bộ thay đổi chất lượng cho riêng pooling.

## Thứ tự đánh giá

[run.sh](run.sh) chỉ chuyển sang đánh giá sau khi train thoát thành công, có trained.json và SHA-256 của best.pth khớp biên nhận. Mã đánh giá của thí nghiệm 03 đọc lại đúng trọng số UCF theo cấu trúc gốc rồi dùng đầu hybrid với cùng MLP. Không dùng mask hay ảnh thật tham chiếu lúc test. File heads.json mô tả các đầu trên **cùng checkpoint mới**. Phép so sánh với baseline cũ nằm trong [comparison.json](results/comparison.json).

So sánh trên từng ảnh khớp theo manifest. Trung bình ba tập ngoài theo trọng số bằng nhau. UADFV được kiểm tra theo cặp video, DFDC Preview dùng riêng mục test trong dataset.json và chỉ tính video có ảnh đã cắt. Không cộng hai tập này vào trung bình chính. Không giả định hai phiên bản DFDC độc lập về danh tính. Ngưỡng phụ tối đa hóa ACC cân bằng chỉ dùng validation FF++. Bootstrap ghép cặp 1.000 lần theo video trong từng lớp hoặc theo cặp nguồn UADFV, khoảng phân vị 95% chỉ phản ánh sai số lấy mẫu.

## Vận hành

Từ thư mục này, dùng môi trường và dữ liệu thí nghiệm 01, biến UCF_DATA mặc định là `$HOME/datasets`. Lệnh chạy và xem tiến độ như sau.

```bash
bash run.sh
tail -f runs/ff_all_1024/train.log
tail -f runs/ff_all_1024/pipeline.log
```

Khi khởi động lại sau gián đoạn, run.sh nạp latest.pt từ epoch hoàn tất gần nhất. Các worker augmentation khởi tạo lại nên chuỗi ảnh ngẫu nhiên có thể thay đổi. best.pth lưu trọng số có AUC validation cao nhất. File cache/ff_train_val.zip được tạo từ kho FF++ gốc, chỉ chứa ảnh và mask cần thiết. Không đưa cache, checkpoint và ảnh dữ liệu vào Git.
