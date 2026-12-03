# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (trọng số COCO tiền huấn luyện, giữ nguyên cho `baseline`, `round0`, `round1`, `round2` với cấu hình cố định `epochs=50`, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp:** 30 ảnh cố định (từ 3 đoạn `R04`, `R05`, `R06`), tổng cộng 95 box: `car` = 80, `truck` = 4, `pedestrian` = 11.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng lệnh `python3 tools/al.py init --seed 42` để chọn ngẫu nhiên có phân tầng trải đều trên cả 7 đoạn ghi của tập `pool` (`R01`: 3, `R02`: 3, `R03`: 3, `R07`: 3, `R08`: 3, `R09`: 3, `R10`: 2), bảo đảm hai ảnh cùng đoạn cách nhau ít nhất 3 giây. Cách chọn này giúp tập train ban đầu đa dạng bối cảnh đường phố và góc nhìn thay vì tập trung vào một đoạn duy nhất, tạo nền tảng ổn định cho vòng 0 trước khi model tự chọn ảnh bất định.
- **Quy ước tôi tự thêm khi gán nhãn:** Tuân thủ chặt [docs/GUIDELINE.md](docs/GUIDELINE.md) xuyên suốt bộ test và các vòng train: ưu tiên giữ ngưỡng chiều cao tối thiểu 16 px (bỏ các xe ở quá xa mấp mé dưới 16 px hoặc chỉ là đốm mờ không rõ hình dạng), gán pickup thùng tiêu chuẩn là `car` và xe tải/van thùng kín là `truck`, chỉ ôm phần nhìn thấy khi vật bị che khuất một phần và bỏ hoàn toàn phản chiếu kính lái, xe buýt, rơ-moóc.

## 2. Kết quả từng phase

Bảng tổng hợp từ `results/summary.md` (tạo bằng `python3 tools/al.py summary`):

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.655 | 0.786 | 0.811 | 0.798 | 0.863 | 0.308 | 0.794 |
| round0 | 20 | 0.857 | 0.886 | 0.821 | 0.852 | 0.926 | 0.917 | 0.727 |
| round1 | 35 | 0.891 | 0.857 | 0.884 | 0.870 | 0.937 | 0.950 | 0.787 |
| round2 | 50 | 0.896 | 0.835 | 0.905 | 0.869 | 0.936 | 0.950 | 0.800 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 58 / 9 / 0 / 5 / 6 | `d19_085.jpg` (độ bất định `0.8946`, 9 box ứng viên ở `conf >= 0.05`): cảnh giao thông đông với nhiều lớp (`car` và `pedestrian`) cùng nhiều xe ở xa kích thước nhỏ gần ngưỡng 16–27 px, nên model xuất hiện nhiều dự đoán độ tin cậy quanh 0,5 (khi soát phải xóa 1 box thừa và chỉnh lại 1 box xe nhỏ). |
| round2 | 15 / 15 | 29 / 5 / 0 / 2 / 4 | `d19_286.jpg` (độ bất định `0.6662`, 4 box ứng viên ở `conf >= 0.05`): cảnh pha trộn `car` và `pedestrian` (lớp hiếm trong tập train), khiến độ tin cậy và biên box của người đi bộ cùng xe tầm trung vẫn còn dao động quanh 0,5 (khi soát giữ 2 box và chỉnh 1 box `car`). |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** Sau 50 ảnh train (`round2`), `mAP50` tăng mạnh từ `0.655` (`baseline`) lên `0.896` (`+0.241`), `Recall` tăng từ `0.811` lên `0.905` (`+0.094`), `Precision` tăng từ `0.786` lên `0.835` (`+0.049`) và `F1` tăng từ `0.798` lên `0.869` (`+0.071`). Cả ba lớp đều vượt `baseline`: `car` từ `0.863` lên `0.936` (`+0.073`), `truck` từ `0.308` lên `0.950` (`+0.642`), và `pedestrian` từ `0.794` lên `0.800` (`+0.006`, sau khi tụt nhẹ ở `round0` xuống `0.727` rồi hồi phục dần qua `round1` và `round2`).
- **Lớp cải thiện nhiều nhất và lớp kém nhất:**
  - Cải thiện nhiều nhất là **`truck`** (`AP50`: `0.308` → `0.950`, `+0.642`). Ở `baseline` COCO, model nhận nhầm rất nhiều xe pickup, SUV và van thành `truck` (`FP = 11` trên chỉ `4` nhãn thật). Ngay từ `round0`, việc fine-tune theo đúng quy ước của lab (pickup và van có kính là `car`) đã kéo `FP` của `truck` giảm mạnh từ `11` xuống `2–3` và đưa `AP50` lên `0.950`.
  - Kém nhất là **`pedestrian`** (`AP50 = 0.800`, `Recall = 0.545`, `TP = 6`, `FN = 5`, `FP = 1` ở `round2`). Nguyên nhân chính là mất cân bằng dữ liệu nặng: trong toàn bộ 50 ảnh train, tổng số box `pedestrian` chỉ có **8 box** (`round0`: 5, `round1`: 2, `round2`: 1), so với 137 box `car`. Khi fine-tune đầu phát hiện trên ít mẫu người đi bộ, model ban đầu bị quên một phần đặc trưng `person` của COCO (tụt `AP50` ở `round0`) và đến `round2` vẫn bỏ sót nhiều người nhỏ hoặc đứng xa.
- **Lỗi theo ID ảnh (trên `round2`, ngưỡng `conf >= 0.25`):**
  - **Ví dụ bỏ sót (FN):** `d19_042.jpg` — bỏ sót 1 `pedestrian` ở tọa độ `(368.0, 133.0, 381.0, 164.0)` (chiều cao 31 px, không có dự đoán nào trùng `IoU > 0`). Một trường hợp tương tự là `d19_214.jpg` (bỏ sót 1 `pedestrian` cao đúng 16 px ở `(78.0, 152.0, 83.0, 168.0)`). *Giả thuyết:* số mẫu `pedestrian` trong tập train quá ít (8 box/50 ảnh) và kích thước người nhỏ, hẹp theo chiều ngang nên đặc trưng ở độ phân giải 480×300 yếu, khiến điểm tin cậy rơi xuống dưới ngưỡng `0.25`.
  - **Ví dụ nhận nhầm (FP):** `d19_070.jpg` — model dự đoán nhầm 1 `truck` (`conf = 0.34`, tọa độ `(328.6, 125.7, 478.9, 198.2)`, cao 72.5 px) trùng chồng với một nhãn thật là `car` (`IoU = 0.91`). Ngoài ra, ở `d19_068.jpg` model dự đoán 1 `car` (`conf = 0.85`, cao 16.2 px) tại vùng xe rất xa không có nhãn thật. *Giả thuyết:* với `d19_070.jpg`, ranh giới ngoại hình giữa xe bán tải/SUV cỡ lớn (`car`) và xe tải (`truck`) vẫn còn nhầm lẫn do lớp `truck` chỉ có 9 box train; với `d19_068.jpg`, các xe ở xa mấp mé ngưỡng 16 px dễ gây chênh lệch giữa dự đoán của model và quyết định bỏ vật quá nhỏ của người gán.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0:**
  - Ở `round0` (phân tầng đều trên 7 đoạn ghi), mật độ trung bình là **2,3 box/ảnh** (46 box/20 ảnh).
  - Sang `round1`, chiến lược chọn theo độ bất định (top-3 box có `conf` gần 0,5) ưu tiên mạnh các khung hình đông vật thể và phức tạp hơn, tập trung nhiều vào `R07` (5 ảnh) và `R08` (4 ảnh) với mật độ **4,8 box/ảnh** (72 box/15 ảnh, gấp đôi `round0`) và độ bất định đỉnh `0.8946`.
  - Sang `round2`, độ bất định đỉnh giảm rõ rệt xuống `0.6662`, model dịch chuyển sang `R01` (4 ảnh) và `R03` (4 ảnh) với mật độ **2,4 box/ảnh** (36 box/15 ảnh), tập trung vào các tình huống biên còn sót lại. Nhờ vậy, mỗi lượt gán nhãn ở `round1` mang lại mức tăng `mAP50` lớn (`+0.034`), sau đó biên độ cải thiện chậm lại ở `round2` (`+0.005`).

## 5. Giới hạn

- **Giới hạn của bộ test 30 ảnh từ 3 đoạn ghi:** Bộ test nhỏ (30 ảnh, chỉ trích từ `R04`, `R05`, `R06`) làm chỉ số có phương sai lớn, đặc biệt với lớp hiếm: `truck` chỉ có **4 box thật** (chỉ 1 box sai hoặc đúng đã làm Recall thay đổi 25% và ảnh hưởng lớn đến AP50) và `pedestrian` chỉ có **11 box thật**. Do đó, chênh lệch nhỏ về `mAP50` giữa `round1` (`0.891`) và `round2` (`0.896`) chưa đủ để khẳng định cải thiện chắc chắn về mặt thống kê, và bộ test chỉ phản ánh điều kiện ánh sáng, thời tiết, bối cảnh của 3 đoạn ghi này chứ chưa đại diện cho mọi điều kiện lái xe thực tế.
- **Điểm dừng và kế hoạch nếu có thêm hai giờ:** Tôi dừng ở **`round2`** (50 ảnh train) vì cả hai vòng active learning bắt buộc đã hoàn tất, `mAP50` có dấu hiệu bão hòa (`0.891` → `0.896`, `+0.005`) trong khi `Precision` hơi giảm (`0.857` → `0.835`) do tăng nhẹ số `FP` trên lớp `car` và `truck`. Nếu có thêm hai giờ, tôi sẽ: (1) bổ sung chọn mẫu có ưu tiên lớp hiếm (nhắm vào các khung hình có ứng viên `pedestrian` và `truck` ở độ tin cậy trung bình) để cải thiện Recall của `pedestrian` (`0.545`) và giảm nhầm lẫn `car`/`truck`; (2) thực hiện thêm `round3` từ danh sách `selections/round3.txt` kết hợp rà soát kỹ nhất quán ngưỡng 16 px trên toàn tập train; và (3) tạo một tập validation tách riêng từ `pool` (không chạm bộ test cố định) để thử nghiệm thêm weight `yolo26s.pt` hoặc điều chỉnh siêu tham số huấn luyện.
