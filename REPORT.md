# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603319
Link fork GitHub: https://github.com/zenlylove/K5-L2L3-Lab-Day18-PhamVuTungDuong-2A202603319-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân MacBook Pro Apple M1 Pro, train bằng GPU Apple qua `mps` (ultralytics 8.4.214, Python 3.12).

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả lệnh `labels`:

| Tập | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 107 | 26 | 132 | 0 | 1 | 11 |
| real_train (30 ảnh) | 138 | 13 | 146 | 0 | 5 | 31 |

Tôi xem từng ảnh ở cỡ phóng to 2 lần, ảnh nào nghi ngờ thì cắt và phóng to 5–8 lần để soi. Nhãn của YOLO26x có ba lỗi lặp lại. Lỗi thứ nhất là gán **người đang đi xe đạp thành `person`**: r011 (hai người đạp xe trên vỉa hè bên phải), r025 (người mặc áo trắng đạp xe bên trái), r031 (người đạp xe trên làn xe đạp), r033 và r034; tôi xóa các box này theo quy tắc lớp. Lỗi thứ hai là gán **mui xe của chính xe ghi hình thành `car`**: r019 và r030 ở tập test, còn ở tập train hầu như ảnh nào cũng có một đến hai box dài sát đáy ảnh (r045, r047, r050, r053, r054, r058, r061, r066, r068, r069 và các ảnh khác), chiếm phần lớn 31 box bị xóa. Lỗi thứ ba là box thừa hoặc trùng: biển báo xanh bị gán `car` ở r031, box kéo dài sang cả dãy xe đạp dựng cạnh xe ở r032, box chồng lên nửa trên chiếc Prius và một bụi cây bị gán `car` ở r077. Model cũng **bỏ sót** vật: người đi bộ áo trắng ở r026, xe tải trắng bị bụi cây che một phần ở r053, xe tải hộp ở r059, và hai người đi bộ ở r058 (box gốc chỉ ôm phần chân một người; tôi thay bằng hai box ôm từng người). Số "chỉnh" bằng 0 vì những box tôi sửa lệch nhiều so với box gốc (IoU < 0,5) nên lệnh đếm thành một xóa và một thêm.

Trường hợp khó quyết định nhất là **r029**: một người đứng trên vỉa hè, hai chân dạng hai bên một chiếc xe đạp. Người này không chạy xe nhưng đang ngồi trên xe chứ không đi bộ dắt xe, nên tôi xếp vào "người đang đi xe đạp" và xóa box. Ở **r021**, một bóng tối cạnh cột đèn có thể là người dắt xe, nhưng ảnh quá tối để chắc chắn nên tôi không thêm box. Các vật nhỏ hơn khoảng 12×12 pixel (xe rất xa ở r013, r057) tôi để không gán theo quy tắc.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 65.5

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 49.5 | 61.7 | 37.2 | 91.5 |
| synth_only | 34.3 | 49.6 | 19.0 | 99.8 |

Model chỉ train bằng ảnh mô phỏng gần như hoàn hảo trên 24 ảnh mô phỏng (AP50 99,8) nhưng chỉ đạt 34,3 trên ảnh thật, nên gap là 99,8 − 34,3 = 65,5 điểm. Recall trên ảnh thật chỉ 29,3% dù precision tới 88,6%: model ít báo sai, nhưng bỏ sót rất nhiều. Ngược lại, `real_only` với 30 ảnh vẫn đạt 91,5 trên ảnh mô phỏng, nên khoảng cách chủ yếu theo chiều mô phỏng → thật.

Trong `results/synth_only_misses.jpg`, ảnh **r028** (bãi đỗ xe) có gần như toàn bộ khung đỏ: hàng xe đậu nhỏ ở xa và nhóm người đứng giữa các xe đều bị bỏ sót. Model chỉ bắt được chiếc bán tải trắng lớn ở gần (khung xanh). Ở **r015**, hai chiếc xe trắng đậu sát mép phải, bị cắt mất một nửa, cũng bị sót. Nguyên nhân thấy rõ khi so với ảnh mô phỏng: phần lớn 448 ảnh CARLA có một xe buýt CARLA (không được gán nhãn) đứng ngang đường, một người ở giữa ảnh, cao 60–150 pixel, và tối đa một đến hai ô tô nhìn trọn vẹn từ bên hông (217 ảnh không có ô tô nào). Ảnh thật thì ngược lại: đông xe nhỏ 15–40 pixel ở xa, xe bị che hoặc bị cắt ở mép ảnh, người đi bộ nhỏ, cùng ánh nắng gắt và ngược sáng thay cho ánh sáng phẳng, bề mặt sạch của simulator. Vì vậy model synth học "vật lớn, rõ, ở giữa" và không tổng quát được sang vật nhỏ, bị che trong ảnh thật.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Mọi lượt dùng seed 0, 400 bước, imgsz 480, freeze 10, và chọn ảnh mô phỏng ngẫu nhiên theo seed trong cả 448 ảnh (không lọc ngày/đêm, mưa, sương và không dùng file loại ảnh). Mỗi lượt chỉ đổi một yếu tố so với lượt trước, trừ thu8 là lượt cố ý kết hợp. Tôi không sửa `scripts/augment.py`.

| Lượt | Thay đổi so với lượt trước | AP50 thật | car | person | Δ so với real_only |
|---|---|---:|---:|---:|---:|
| thu1 | real_only + 200 ảnh synth | 49.2 | 65.3 | 33.2 | −0.3 |
| thu2 | synth 200 → 100 | 50.8 | 63.8 | 37.9 | +1.3 |
| thu3 | thu2 + `fliplr` 0.5 | 52.8 | 68.1 | 37.6 | +3.3 |
| thu4 | thu3 + HSV, `translate` 0.1, `scale` 0.3 | 55.5 | 65.6 | 45.4 | +6.0 |
| thu5 | thu4 + `mosaic` 1.0 | 59.6 | 65.9 | 53.3 | +10.1 |
| thu6 | thu4 + dán xe/người vào ảnh thật (offline, 2 bản sao) | 62.7 | 71.4 | 54.0 | +13.2 |
| thu7 | thu4 + `real` 3 | 58.8 | 69.2 | 48.4 | +9.3 |
| thu8 | thu6 + `mosaic` 1.0 | 58.5 | 66.8 | 50.2 | +9.0 |
| thu9 | thu6 + `real` 3 | 63.1 | 70.2 | 56.0 | +13.6 |

**Trộn synthetic (thu1, thu2).** Giả thuyết: thêm ảnh mô phỏng sẽ cho thêm ví dụ người và xe. Với 200 ảnh (thu1), AP50 thật không tăng (49,2 so với 49,5). Car tăng 3,6 điểm nhưng person giảm 4 điểm, vì 200/230 ảnh là synth và ảnh người trong CARLA rất khác người đi bộ nhỏ ngoài đường thật. Giảm còn 100 ảnh (thu2) cho 50,8, nhỉnh hơn một chút. Từ đó tôi giữ 100 ảnh synth và chuyển sang augmentation. Mức chênh 1–2 điểm này nằm trong biên nhiễu của 24 ảnh test, nên kết luận chỉ là "tỉ lệ synth cao không giúp", không phải "100 tốt hơn 200".

**Augmentation đơn giản (thu3, thu4).** Lật ngang (thu3) tăng 2 điểm, chủ yếu ở car: đường phố gần đối xứng, mà xe đậu bên phải ở ảnh thật rất nhiều. Thu4 thêm HSV (đổi độ sáng, bão hòa) cùng dịch và thu phóng, đạt 55,5; person tăng mạnh từ 37,6 lên 45,4. Trong `results/thu4_batch.jpg`, ảnh r059 bị lật và thu nhỏ mà các box xe nhỏ vẫn ôm sát vật. Các ảnh CARLA bị thu nhỏ, lệch vào giữa nền xám và đổi độ sáng, box người vẫn đúng chỗ. Ở thu4 các phép biến đổi không làm hỏng box.

**Augmentation nâng cao.** Mosaic (thu5) đạt 59,6. Trong `results/thu5_batch.jpg`, mỗi ô ghép 4 ảnh (CARLA lẫn ảnh thật r046, r059), nên xe và người bị thu nhỏ. Một số vật bị cắt ở mép ô ghép (ví dụ dãy xe ở mép trên ô r046 phía dưới) thì box cũng bị cắt theo và vẫn khớp phần nhìn thấy. Dán vật thể (thu6, `paste_car` 4, `paste_person` 2, áp cho 30 ảnh thật, mỗi ảnh 2 bản sao = 60 ảnh thêm) cho kết quả tốt nhất ở bước này: 62,7. Trong `results/thu6_augmented.jpg`, xe và người CARLA được dán ở cỡ nhỏ, đặt đúng phối cảnh gần đường chân trời; một người mặc đồ cam đứng trên vỉa hè r045, một xe đen trước vạch qua đường r065. Đây đúng là loại vật nhỏ mà baseline bỏ sót. Vật dán vẫn trông "giả" (viền sắc, màu CARLA bão hòa hơn) nhưng box chính xác vì sinh ra cùng lúc với vật.

**Tỉ lệ ảnh thật và kết hợp.** Lặp ảnh thật ×3 (thu7) giúp thu4 thêm 3,3 điểm, nên tôi áp dụng cho thu6 thành thu9, đạt 63,1 (person 56,0, cao nhất). Gộp mosaic vào thu6 (thu8) lại *giảm* còn 58,5. Lý do có thể là mosaic thu nhỏ thêm những vật vốn đã được dán ở cỡ nhỏ, làm nhiều vật xuống dưới ngưỡng nhận ra được. Cũng có thể là lượt có 190 ảnh chỉ chạy khoảng 17 epoch, mosaic tắt ở 4 epoch cuối, và 4 điểm chênh cũng nằm trong biên nhiễu. Tôi dừng ở đây và không thêm mosaic vào thu9.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 49.5 | 61.7 | 37.2 | 51.9 | 72.6 | 91.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 34.3 | 49.6 | 19.0 | 29.3 | 88.6 | 99.8 |
| thu9 | 90+100+60 | 400 | 480 | 10 | 63.1 | 70.2 | 56.0 | 63.9 | 72.6 | 100.0 |
| thu6 | 30+100+60 | 400 | 480 | 10 | 62.7 | 71.4 | 54.0 | 62.4 | 70.9 | 100.0 |
| thu5 | 30+100+0 | 400 | 480 | 10 | 59.6 | 65.9 | 53.3 | 60.2 | 70.2 | 99.8 |
| thu7 | 90+100+0 | 400 | 480 | 10 | 58.8 | 69.2 | 48.4 | 59.4 | 72.5 | 100.0 |
| thu8 | 30+100+60 | 400 | 480 | 10 | 58.5 | 66.8 | 50.2 | 57.1 | 71.0 | 100.0 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 55.5 | 65.6 | 45.4 | 57.1 | 69.1 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 52.8 | 68.1 | 37.6 | 54.9 | 73.7 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 50.8 | 63.8 | 37.9 | 57.1 | 71.7 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 49.2 | 65.3 | 33.2 | 52.6 | 70.0 | 99.8 |

Cấu hình đã chọn: **thu9**

Cấu hình đã chọn là **thu9**: 30 ảnh thật lặp 3 lần, 100 ảnh CARLA, 60 bản sao ảnh thật có dán xe và người từ simulator, cùng lật ngang, HSV, dịch và thu phóng. Cấu hình này đạt AP50 63,1 trên 24 ảnh thật, **hơn `real_only` 13,6 điểm** (car +8,5; person +18,8), recall tăng từ 51,9% lên 63,9% mà precision giữ nguyên 72,6%. Bài học chính: chỉ đổ thêm ảnh synthetic không thu hẹp được domain gap (thu1 không hơn `real_only`). Phần cải thiện đến từ việc giữ nền ảnh thật và đưa vào đúng loại vật thể ảnh thật đang thiếu, là vật nhỏ, đa dạng ánh sáng và vị trí (lật, HSV, thu phóng, dán vật thể). Ảnh `results/thu9_misses.jpg` cho thấy lỗi còn lại vẫn là xe rất nhỏ ở xa trong bãi đỗ r028 và dãy xe đậu sát nhau ở r020.

Giới hạn: 24 ảnh thật vừa dùng để so sánh vừa dùng để chọn cấu hình, nên con số 63,1 bị lạc quan. Tôi đã chọn lượt cao nhất trong 9 lượt, nên một phần chênh lệch có thể là do may mắn trên đúng 24 ảnh này. Tập này chỉ có 26 người và 107 xe, một hai box đổi kết quả cũng làm AP50 person lệch vài điểm. Thu9 chỉ hơn thu6 0,4 điểm, mức này nằm trong nhiễu, và mỗi lượt chỉ chạy một seed. Để chắc chắn hơn cần chạy lại thu6, thu9 và `real_only` với vài seed khác, rồi kiểm trên tập ảnh thật riêng chưa dùng để chọn (như tập chấm riêng của Coach).
