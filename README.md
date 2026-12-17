# Báo cáo Buổi 8: AI hoạt động như thế nào? (Hệ chuyên gia → Học máy → Học sâu)

Môn: Nhập môn Trí tuệ nhân tạo (UET.AI2010) · Hạn nộp: 17/12/2026
Họ và Tên : Nguyễn Trần Gia Long
MSV 26022914

## 1. Nội dung đã thực hiện
- Chạy lại toàn bộ 14 script trong slide (`code/01_...` đến `code/14_...`). Kết quả lưu trong `results/`, khớp với kết quả trên slide.
- Làm hoạt động ở slide 83: demo phân loại Iris, so sánh k-NN và MLP (`code/15_iris_knn_vs_mlp.py`).
- Trả lời hai câu thảo luận và phần so sánh các phương pháp.

Cách chạy (từ thư mục gốc): `pip install numpy pandas scikit-learn matplotlib`, rồi `python code/15_iris_knn_vs_mlp.py`.

## 2. Kết quả các bài trong slide
| Script | Nội dung | Kết quả chính |
|---|---|---|
| 01 | Hồi quy tuyến tính (giờ học, số buổi vắng → điểm) | hệ số [0,88; −0,27], chặn 1,6; RMSE 0,71; R² 0,897 |
| 02 | Hạ gradient (1 đặc trưng) | w = 0,873; b = 0,915; MSE ≈ 0,652 |
| 03 | Hồi quy logistic (đậu/trượt) | accuracy 0,867; P(đậu \| 4 giờ) = 0,492 |
| 04 | k-NN tự cài (Iris, k=5) | accuracy 0,978 |
| 05 | Cây quyết định độ sâu 3 | accuracy 0,933; luật NẾU–THÌ in ra từ cây |
| 06 | k-means tự cài (khách hàng, k=3) | hội tụ sau 8 vòng; cụm 50/60/40 |
| 07 | Q-learning lưới 4×4 | chính sách tối ưu, tránh bẫy, đi tới đích |
| 08 | Perceptron | AND 1,00; OR 1,00; XOR 0,50 (không tách được tuyến tính) |
| 09 | Lan truyền tới và ngược (mạng 2–2–1) | p = 0,542; L = 0,210; ∂L/∂W₂ = (−0,147; −0,152) |
| 10 | Mạng 2–4–1 giải XOR | loss 0,2749 → 0,0006; dự đoán [0,02; 0,98; 0,98; 0,03] |
| 11 | So sánh trên make_moons | test: logistic 0,908; k-NN 0,950; cây 0,908; MLP 0,942 |
| 12 | MLP nhận dạng chữ số | train 1,0; test 0,976 |
| 13 | Tích chập Sobel | ảnh 8×8 → bản đồ đặc trưng 6×6 |
| 14 | Điều chuẩn | test: không điều chuẩn 0,850; weight decay 0,858; early stopping 0,800 |

## 3. Hoạt động: Iris, k-NN so với MLP
Cách làm: chia 70/30 (`random_state=42`, `stratify=y`), tập kiểm tra 45 mẫu. MLP có 2 lớp ẩn (16, 8) và dùng dữ liệu đã chuẩn hóa.

| Mô hình | Accuracy train | Accuracy test |
|---|---|---|
| k-NN (k=5) | 0,971 | **0,978** (44/45) |
| MLP (16, 8) | 0,990 | **0,956** (43/45) |
| Cây quyết định (độ sâu 3) | – | 0,933 |

Ma trận nhầm lẫn: k-NN sai 1 mẫu, MLP sai 2 mẫu. Cả hai đều nhầm virginica thành versicolor; setosa đúng 100%.

Nhận xét:
1. Chênh lệch giữa k-NN và MLP chỉ là 1 mẫu trên 45, chưa đủ cơ sở kết luận mô hình nào tốt hơn.
2. Kiểm tra chéo 5 phần cho kết quả gần bằng nhau: cây 0,960; k-NN 0,960; MLP 0,967 (độ lệch chuẩn ≈ 0,03). Iris nhỏ và dễ nên mô hình đơn giản đã đủ tốt.
3. Lỗi tập trung ở cặp versicolor và virginica vì hai loài này nằm sát nhau trong không gian đặc trưng.
4. Chuẩn hóa không phải lúc nào cũng có lợi. k-NN trên dữ liệu đã chuẩn hóa chỉ đạt 0,911, vì các đặc trưng Iris cùng đơn vị cm. MLP thì cần chuẩn hóa.
5. Luôn đánh giá trên dữ liệu chưa dùng để huấn luyện: điểm train của MLP (0,990) cao hơn test (0,956).

## 4. Thảo luận
**Khi nào dùng hệ chuyên gia thay vì học máy?** Khi luật rõ ràng, ổn định, phạm vi hẹp (tư vấn thuế, cấu hình máy tính, chẩn đoán lỗi thiết bị). Khi có ít dữ liệu nhãn nhưng có chuyên gia. Khi cần giải thích được từng bước suy luận và kiểm soát chặt hành vi hệ thống. Hạn chế: luật nhiều thì khó bảo trì, dễ mâu thuẫn; không xử lý tốt ảnh, tiếng nói, ngôn ngữ tự do.

**Vì sao học sâu cần nhiều dữ liệu và năng lực tính toán?** Mạng có hàng triệu đến hàng tỷ tham số, ít dữ liệu thì dễ quá khớp. Việc tự học đặc trưng (cạnh → nét → bộ phận → đối tượng) cần nhiều ví dụ đa dạng. Mỗi epoch gồm lan truyền tới, lan truyền ngược và cập nhật gradient trên mọi trọng số, và các phép nhân ma trận này chạy song song tốt trên GPU/TPU. Đổi lại là chi phí, điện năng và khó giải thích.

## 5. So sánh ba phương pháp
| Tiêu chí | Hệ chuyên gia | Học máy | Học sâu |
|---|---|---|---|
| Nguồn tri thức | Luật do chuyên gia viết | Học từ dữ liệu có cấu trúc | Tự học đặc trưng từ dữ liệu thô |
| Dữ liệu cần | Ít | Vừa phải | Rất nhiều |
| Giải thích | Rõ ràng | Trung bình | Khó |
| Chi phí cập nhật | Sửa luật thủ công | Huấn luyện lại | Huấn luyện lại, cần GPU |
| Phù hợp | Luật ổn định, phạm vi hẹp | Dữ liệu bảng, đủ nhãn | Ảnh, tiếng nói, ngôn ngữ |

Học sâu là một nhánh của học máy, học máy là một nhánh của AI. Hệ chuyên gia là một hướng AI khác, dựa trên luật. Cây quyết định nối hai hướng: nó cho luật NẾU–THÌ nhưng luật được học từ dữ liệu. Phương pháp phức tạp hơn không mặc định tốt hơn.

## 6. Kiến trúc mạng nơ-ron (LLO16)
- **Một nơ-ron:** y = f(w·x + b). Ví dụ x = (2; 1; 3), w = (0,5; −1; 0,2), b = 0,3 cho z = 0,9, ReLU = 0,9, sigmoid ≈ 0,711.
- **Mạng nhiều lớp:** lớp đầu vào → các lớp ẩn → lớp đầu ra. Cần hàm kích hoạt phi tuyến, nếu không nhiều lớp chỉ tương đương một phép biến đổi tuyến tính. Vì vậy perceptron không học được XOR, còn mạng 2–4–1 có lớp ẩn thì học được.
- **Lan truyền tới** (2–2–1, x = (1; 0), y = 1): h = (0,646; 0,668), p ≈ 0,542, L ≈ 0,210.
- **Lan truyền ngược:** dùng quy tắc chuỗi, ∂L/∂p = −0,916, ∂L/∂z₂ ≈ −0,227, ∂L/∂W₂ ≈ (−0,147; −0,152).
- **Huấn luyện:** lặp lại lan truyền tới → tính mất mát → lan truyền ngược → cập nhật w ← w − η·∇L. Tốc độ học η quá nhỏ thì chậm, quá lớn thì phân kỳ. Theo dõi mất mát trên tập kiểm định; dùng dừng sớm, weight decay hoặc dropout để hạn chế quá khớp.

## 7. Cấu trúc repo
```
code/      01–14: script trong slide; 15: demo Iris k-NN vs MLP
data/      iris.csv, diem_thi.csv, khach_hang.csv
results/   kết quả chạy thật của từng script
gen_data.py  sinh lại dữ liệu tự tạo (seed cố định)
```
