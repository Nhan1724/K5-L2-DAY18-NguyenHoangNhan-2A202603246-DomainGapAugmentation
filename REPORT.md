# Báo cáo Day 18

Mã số: 2A202603246
Link fork GitHub: https://github.com/Nhan1724/K5-L2-DAY18-NguyenHoangNhan-2A202603246-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): CPU của máy tôi

## 1. Dữ liệu và rà nhãn

Kết quả rà nhãn từ lệnh `python scripts/lab.py labels`:
- Tập `test_real` (24 ảnh, 109 `car` và 22 `person`): so với nhãn gán sẵn của YOLO26x, giữ nguyên **128**, chỉnh **1**, thêm **2**, xóa **14** (kiểm tra trên `results/test_labels.jpg`).
- Tập `real_train` (30 ảnh, 140 `car` và 15 `person`): so với nhãn gán sẵn, giữ nguyên **148**, chỉnh **2**, thêm **5**, xóa **27** (kiểm tra trên `results/train_labels.jpg`).

Lỗi phổ biến của nhãn gán sẵn là YOLO26x gán thừa nhiều vật thể quá nhỏ ở xa (dưới ~12×12 px), gán nhầm người đang đi xe đạp/xe máy hoặc xe buýt, đồng thời bỏ sót một số vật thể bị che khuất một phần hoặc đứng trong bóng râm. Khi rà, trường hợp khó quyết định gặp ở `r028.jpg` và `r020.jpg` (tập test), nơi nhiều ô tô đỗ san sát ở xa gần ngưỡng kích thước 12×12 px nên phải phóng to để giữ lại xe còn rõ hình dáng và xóa các vùng quá mờ; ngoài ra ở `r015.jpg` (tập test) và `r058.jpg` (tập train) có người đi bộ đứng lẫn với bóng râm và cột đèn.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 65.9

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 46.1 | 63.0 | 29.3 | 73.3 |
| synth_only | 33.9 | 46.6 | 21.1 | 99.8 |

Khi chỉ train trên 448 ảnh mô phỏng (`synth_only`), mô hình đạt 99.8 AP50 trên `test_synth` nhưng tụt xuống chỉ còn 33.9 AP50 trên `test_real`, tạo ra domain gap lên tới **65.9 điểm AP50** (recall chỉ đạt 32.1%). Quan sát `results/synth_only_misses.jpg`, ở ảnh `r028.jpg` (góc trên trái) mô hình bỏ sót hàng loạt ô tô đỗ trong bãi và người đi bộ nhỏ ở xa (khung đỏ), chỉ nhận diện được chiếc xe trắng lớn sát mép phải; ở `r020.jpg` (hàng giữa trái) bỏ sót xe van trắng và các xe ở hai bên rìa đường; ở `r015.jpg` (góc dưới phải) bỏ sót nhiều người đi bộ bên lề trái và xe bị che một phần. Khác biệt lớn giữa hai miền dữ liệu (thấy rõ khi so với `results/thu1_batch.jpg`) là ảnh mô phỏng CARLA có nền đường trống trải, ánh sáng 3D đồng nhất, nhiều cảnh đêm/sương mù và mỗi ảnh chỉ có 1–2 vật thể kích thước trung bình–lớn; trong khi ảnh thật có mật độ xe dày đặc, nhiều vật thể nhỏ ở xa, xe tải lớn và bóng cây đổ phức tạp.

## 3. Quá trình thử nghiệm

Tất cả các lượt đều dùng chung `iterations: 400`, `imgsz: 480`, `freeze: 10`, `real: 1` (30 ảnh thật) và `seed: 0`. Về chọn lọc dữ liệu mô phỏng, mình giữ lấy mẫu ngẫu nhiên từ 448 ảnh CARLA (chưa lọc điều kiện đêm/mưa/sương mù) và thử hai mức số lượng khác nhau là 200 ảnh (`thu1`) và 100 ảnh (`thu2`, `thu3`, `thu4`) để cân bằng với 30 ảnh thật.

- **thu1** (`real=1`, `synth.count=200`, không augmentation):
  - *Giả thuyết*: Thêm 200 ảnh mô phỏng vào 30 ảnh thật sẽ giúp tăng dữ liệu huấn luyện và cải thiện AP50 trên ảnh thật.
  - *Kết quả*: AP50 thật đạt **45.8** (`car`: 66.1, `person`: 25.6), thấp hơn `real_only` (46.1) 0.3 điểm; riêng `person` giảm từ 29.3 xuống 25.6. Soát `results/thu1_batch.jpg`, ảnh đưa vào train phần lớn là ảnh CARLA ban đêm, sương mù hoặc có xe buýt CARLA không gán nhãn, khiến tỷ lệ ảnh thật chỉ còn 30/230 (~13%) và mô hình bị kéo lệch về phân phối synthetic.
  - *Quyết định*: Giảm số lượng ảnh mô phỏng xuống còn 100 ảnh để tăng tỷ lệ ảnh thật trong mỗi batch.

- **thu2** (`real=1`, `synth.count=100`, không augmentation):
  - *Giả thuyết*: Giảm ảnh mô phỏng từ 200 xuống 100 sẽ giảm áp đảo của miền synthetic và giúp AP50 thật tăng so với `thu1` và `real_only`.
  - *Kết quả*: AP50 thật tăng mạnh lên **52.5** (`car`: 66.1, `person`: 38.9; tăng +6.4 điểm so với `real_only` và +6.7 điểm so với `thu1`). Kiểm tra `results/thu2_batch.jpg`, tỷ lệ ảnh thật trong batch tăng lên (như `r059.jpg`, `r046.jpg`), box và vật thể hiển thị chuẩn xác.
  - *Quyết định*: Giữ tỷ lệ 30 thật + 100 synth làm nền, bổ sung một phép augmentation đơn giản (`fliplr`) để đo riêng tác động của lật ngang.

- **thu3** (`real=1`, `synth.count=100`, `augment.fliplr=0.5`):
  - *Giả thuyết*: Lật ngang ngẫu nhiên với xác suất 0.5 tăng đa dạng hướng xe và người đi bộ mà không làm biến dạng hình học hay màu sắc của ảnh thật.
  - *Kết quả*: AP50 thật đạt **56.6** (`car`: 71.0, `person`: 42.2; precision 75.2%, recall 58.0%), tăng thêm +4.1 điểm so với `thu2`. Soát `results/thu3_batch.jpg`, các ảnh lật ngang (dễ nhận ra qua chữ CARLA bị đảo ngược trên xe buýt ở `train-s-01-0056.jpg` hay làn đường ở `r059.jpg`) vẫn giữ nguyên độ sắc nét và box ôm sát vật thể. Trên `results/thu3_misses.jpg`, số xe phát hiện đúng ở `r028.jpg`, `r015.jpg` và xe tải lớn tăng lên rõ rệt, dù vẫn còn sót một số người đi bộ nhỏ trong bóng râm và xe đỗ xa.
  - *Quyết định*: Thử kết hợp thêm augmentation nâng cao đổi phong cách bằng FDA (`offline`) để đưa màu sắc ảnh mô phỏng gần với ảnh thật hơn.

- **thu4** (`real=1`, `synth.count=100`, `augment.fliplr=0.5`, `offline: {copies: 1, style: "fda", apply_to: "synth"}`):
  - *Giả thuyết*: Áp dụng FDA (`style: "fda"`) tạo thêm 1 bản sao đổi phong cách cho mỗi ảnh mô phỏng sẽ thu hẹp domain gap màu sắc và cải thiện AP50 thật hơn nữa.
  - *Kết quả*: AP50 thật giảm xuống còn **49.3** (`car`: 65.8, `person`: 32.9). Soát `results/thu4_augmented.jpg` và `results/thu4_batch.jpg`, dù các box vẫn đúng vị trí nhưng FDA khi ghép phổ tần số thấp từ ảnh thật ban ngày sang ảnh CARLA ban đêm/sương mù (`train-s-01-0009_c1.jpg`, `train-s-02-0007_c1.jpg`) đã tạo ra các quầng sáng lóa loang lổ làm nhòe chi tiết đường và vật thể. Đồng thời, `copies: 1` nhân đôi lượng ảnh synthetic lên 200 (30 thật + 100 synth + 100 FDA), lặp lại nhược điểm loãng tỷ lệ ảnh thật như `thu1` (chỉ chạy 14 epoch thay vì 24 epoch như `thu3`).
  - *Quyết định*: Không dùng `thu4`, chọn cấu hình `thu3` làm cấu hình tốt nhất.

## 4. Kết quả và kết luận

Bảng tổng hợp từ `python scripts/lab.py compare`:

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 46.1 | 63.0 | 29.3 | 58.0 | 67.3 | 73.3 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 33.9 | 46.6 | 21.1 | 32.1 | 89.4 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 56.6 | 71.0 | 42.2 | 58.0 | 75.2 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 52.5 | 66.1 | 38.9 | 55.7 | 70.9 | 99.8 |
| thu4 | 30+100+100 | 400 | 480 | 10 | 49.3 | 65.8 | 32.9 | 55.0 | 73.5 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 45.8 | 66.1 | 25.6 | 55.0 | 71.3 | 99.8 |

Cấu hình đã chọn là **`thu3`** (`real: 1`, `synth.count: 100`, `augment.fliplr: 0.5`), đạt **56.6 AP50** trên tập ảnh thật (`car`: 71.0, `person`: 42.2), cải thiện **+10.5 điểm AP50** so với baseline `real_only` (46.1). Kết quả cho thấy việc giữ tỷ lệ ảnh mô phỏng vừa phải (100 ảnh so với 30 ảnh thật) kết hợp lật ngang đơn giản hiệu quả hơn việc thêm quá nhiều ảnh mô phỏng (`thu1`) hay dùng FDA lên cả ảnh đêm (`thu4`).

Giới hạn của bằng chứng: tập đánh giá `test_real` chỉ gồm 24 ảnh thật (với 109 `car` và chỉ 22 `person`), nên việc so sánh và chọn cấu hình liên tục trên cùng 24 ảnh này có nguy cơ quá khớp (overfit) vào bộ test nhỏ, đồng thời chênh lệch vài điểm AP50 có thể chịu ảnh hưởng từ ngẫu nhiên của `seed=0` khi lấy mẫu ảnh mô phỏng.
