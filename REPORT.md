# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603118
Link fork GitHub: https://github.com/trannam229/K5-L2L3-Lab-Day18-TranQuangNam-2A202603118-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): máy cá nhân MacBook chip Apple M4, train bằng GPU Apple qua PyTorch MPS (`device=mps`), ultralytics 8.4.214.

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả lệnh `python scripts/lab.py labels` (đếm sau khi bỏ box nhỏ hơn 144 px²):

| Tập | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 103 | 32 | 124 | 5 | 6 | 14 |
| real_train (30 ảnh) | 141 | 14 | 147 | 0 | 8 | 30 |

Tôi xem từng ảnh phóng to 3 lần, vùng khó thì cắt và phóng to thêm, tăng sáng với ảnh tối. Nhãn YOLO26x sai theo năm kiểu lặp lại. Thứ nhất, người đang đạp xe bị gán `person`: `r018`, `r025`, `r029`, `r031`, `r034`, tôi xóa theo quy tắc. Thứ hai, biển hiệu bị gán `car`: ba biển chữ "Google" ở `r029` và tấm biển xanh ở `r031`. Thứ ba, nắp capo xe ghi hình ở đáy ảnh bị gán `car`: `r019`, `r030` ở tập test và 30 box tương tự ở tập train (ví dụ `r045`, `r047`, `r066`). Đây là phần lớn số box xóa ở tập train. Thứ tư, box trùng hoặc mảnh vỡ: box nhỏ đè lên đèn hậu chiếc SUV ở `r019`, box trùng chiếc bán tải trắng ở `r058`, box kéo dài sang cả băng ghế ở `r032`. Thứ năm, model bỏ sót vật nhỏ hoặc bị che: người đứng cạnh xe trắng ở `r011`, người trong bóng tối ở `r015` và `r026`, người đứng dưới cột đèn ở `r032`, xe đầu kéo bị bụi cây che ở `r053`, bốn người đi bộ ở `r058` mà model chỉ bắt được một phần chân. Ở các ảnh có mặt người bị làm mờ (`r024`, `r025`, `r026`, `r058`), box gán sẵn cắt ngang dưới ô làm mờ, tôi kéo mép trên lên để box bao cả đầu.

Trường hợp khó nhất là `r033`: một người đứng giữa đường, hai tay cầm ghi đông xe đạp, hai chân chạm đất. Người đó không đạp xe nên tôi giữ nhãn `person`, trong khi người ngồi trên yên và đang chạy xe ở `r025` thì tôi xóa. Ở `r027`, một bóng đen cạnh cọc tiêu chỉ thấy rõ khi tăng sáng, tôi quyết định thêm `person` vì thấy được thân và chân. Ở `r021`, bóng người cạnh cột đèn quá mờ để phân biệt người đi bộ với người dắt xe, nên tôi không thêm.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 69.6

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 47.5 | 64.6 | 30.4 | 77.7 |
| synth_only | 30.2 | 47.7 | 12.6 | 99.8 |

Model chỉ học 448 ảnh CARLA đạt 99.8 AP50 trên ảnh mô phỏng nhưng chỉ 30.2 trên ảnh thật, nên gap là 99.8 − 30.2 = 69.6 điểm. Lớp `person` tụt mạnh nhất (12.6). Trong `results/synth_only_misses.jpg`, ảnh `r011` bỏ sót chiếc xe tải thùng trắng ở giữa đường và cả bốn người đi bộ nhỏ trên vỉa hè bên phải, chỉ tìm được chiếc xe con trắng phía trước. Ảnh `r015` bỏ sót chiếc xe trắng đậu sát mép phải, bị khung ảnh cắt mất nửa thân. Ảnh `r028` (bãi đỗ xe ngược sáng) bỏ sót gần hết xe tối màu và người đứng xa.

Khác biệt rõ nhất: xe trong CARLA gần như chỉ là sedan nhỏ, sạch, nằm xa, còn 249/448 ảnh có một chiếc xe buýt lớn không gán nhãn (đúng quy tắc vì buýt bị loại). Model synth vì vậy học rằng khối xe lớn màu trắng là nền, trong khi ảnh thật có xe tải, van, SUV đều gán `car`. Ảnh thật còn có nắp capo và vệt lóa kính chắn gió ở đáy khung, nhòe chuyển động, mặt người bị làm mờ và ánh sáng ngược, những thứ ảnh mô phỏng không có. Người trong CARLA là vài mẫu nhân vật lặp lại, áo quần đơn sắc, đứng một mình giữa đường, còn người thật đứng thành nhóm, bị che và lẫn với cây cối.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Mọi lượt dùng 30 ảnh thật đã rà, `iterations` 400, `imgsz` 480, `freeze` 10, seed 0, trừ khi ghi khác. Mốc so là `real_only` = 47.5.

**Chọn lọc synthetic.** Khi soát `offline/synth.html` và contact sheet các ảnh synth ban ngày, tôi thấy rất nhiều ảnh có xe buýt trắng chiếm nửa khung mà không có nhãn, cùng ba ảnh gán nhãn nắp capo là `car` (`mix-s-04-0023`, `train-s-03-0054`, `val-s-01-0001`). Để không phải bấm tay 448 ảnh, tôi chạy YOLO26n COCO gốc (lớp bus/truck, conf ≥ 0.4) trên ảnh synth, đánh dấu ảnh có xe buýt lớn hơn 8% khung, rồi đối chiếu bằng mắt với 40 ảnh đầu: khớp cả 40. Danh sách 252 ảnh bị loại nằm ở `experiments/synth_exclude.txt`, còn lại 196 ảnh. Bước này chỉ dùng ảnh synth, không dùng `test_real`.

| Lượt | Giả thuyết và thay đổi so với lượt trước | AP50 thật | Quyết định |
|---|---|---:|---|
| thu1 | Thêm 200 synth ngẫu nhiên | 43.4 | person tụt 30.4 → 20.8, giảm số synth |
| thu2 | 100 synth ngẫu nhiên | 48.5 | +1.0 so với real_only, giữ 100 làm nền |
| thu3 | thu2 + `fliplr` 0.5 (đơn giản) | 51.8 | +3.3, giữ lật ngang |
| thu4 | thu2 + lọc bỏ ảnh buýt/capo | 50.5 | +2.0, giữ bộ lọc |
| thu5 | thu4 + `fliplr` (kết hợp) | 49.6 | không cộng dồn, cho thấy nhiễu khoảng ±2 điểm |
| thu6 | thu5 + HSV, `scale` 0.5, `translate` 0.1 (đơn giản) | 54.4 | +4.8 so với thu5, person 33.9 → 41.2 |
| thu7 | thu5 + `mosaic` 1.0 (nâng cao) | **57.0** | tốt nhất, car 69.6 và person 44.4 |
| thu8 | thu5 + dán vật simulator vào bản sao ảnh thật (nâng cao) | 50.7 | +1.1, trong vùng nhiễu |
| thu9 | thu5 + `style: hist` cho bản sao synth (nâng cao) | 49.0 | −0.6, bỏ |
| thu10 | thu5 + lặp ảnh thật 3 lần | 49.9 | +0.3, bỏ |
| thu11 | thu6 + `mosaic` (kết hợp hai lượt tốt nhất) | 56.8 | ngang thu7 |
| thu12 | thu11 với `iterations` 800 | 56.7 | không cải thiện, mô hình đã bão hòa |
| thu13 | thu11 với 190 synth đã lọc | 52.2 | thêm synth lại hại, giữ 100 |

Lượt thu1 cho thấy khi synth chiếm 87% ảnh train, model kéo về phân bố mô phỏng: AP50 synth vẫn 99.8 nhưng person trên ảnh thật giảm gần 10 điểm. Giảm còn 100 ảnh (thu2) thì ảnh thật chiếm 23% và AP50 thật nhích lên 48.5. Lật ngang (thu3) có ích vì đường phố gần đối xứng trái phải, xe đỗ ở cả hai lề. Lọc ảnh buýt (thu4) tăng person từ 31.5 lên 34.9 vì 100 ảnh còn lại có nhiều người và xe nhìn rõ hơn. Khi gộp hai thay đổi này (thu5) kết quả lại thấp hơn từng thay đổi riêng, nên tôi coi các chênh lệch dưới 2–3 điểm là nhiễu, chỉ giữ thay đổi tăng rõ.

Augmentation đơn giản (thu6) đổi màu theo HSV và thu phóng 0.5–1.5 lần: trong `results/thu6_batch.jpg` ảnh `r046` và `train-s-02-0004` bị thu nhỏ còn khoảng một nửa giữa nền xám, xe và người thành vật rất nhỏ giống xe đỗ xa trong ảnh thật, còn `r059` bị phóng to và cắt mép. Box vẫn ôm đúng xe và người sau biến đổi. Batch này cũng cho thấy 100 ảnh synth đã lọc vẫn gồm cả cảnh đêm, sương và mưa (`train-s-01-0059`, `val-s-02-0002`) vì tôi chỉ lọc buýt chứ không lọc thời tiết. Mosaic (thu7) mạnh nhất: trong `results/thu7_batch.jpg` mỗi ô ghép 4 ảnh, ví dụ ô `r059` ghép dãy xe đỗ của ảnh thật `r059` với cảnh phố cọ của CARLA, nên một batch có cả bối cảnh thật lẫn synth, nhiều vật nhỏ và vật bị cắt ở mép, giống các ca bị sót ở `r015`. Box sau ghép vẫn khớp, các vùng đệm xám không có box thừa. Dán vật thể (thu8) không giúp: trong `results/thu8_augmented.jpg`, chiếc xe dán vào ảnh có chữ "SLOW" (`r055`) có ánh sáng và độ nét khác hẳn nền, còn người dán ở `r065` là nhân vật CARLA áo đỏ trông như sticker, nên model học thêm một kiểu vật ít gặp ở ảnh thật. Histogram matching (thu9) làm ảnh synth tối và ngả xanh theo ảnh thật (`results/thu9_augmented.jpg`) nhưng không thay đổi hình dạng vật, AP50 synth giảm còn 95.6 mà ảnh thật không tăng.

Cuối cùng, vì nhiễu lớn, tôi chạy lại hai cấu hình tốt nhất với seed 1 và 2 (bản sao cấu hình `thu7s1`, `thu7s2`, `thu11s1`, `thu11s2`). Đổi seed đổi cả 100 ảnh synth được chọn lẫn thứ tự train.

| Cấu hình | seed 0 | seed 1 | seed 2 | Trung bình |
|---|---:|---:|---:|---:|
| thu7 | 57.0 | 56.4 | 53.9 | 55.8 |
| thu11 | 56.8 | 55.5 | 52.9 | 55.1 |

Hai cấu hình chênh nhau chưa tới 1 điểm trung bình, còn dao động giữa các seed của cùng một cấu hình lên tới 3–4 điểm. Cả sáu lượt đều cao hơn `real_only` từ 5.4 đến 9.5 điểm.

Không sửa `scripts/augment.py`. Không dùng ảnh `test_real` để train, lấy màu hay cắt vật.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 47.5 | 64.6 | 30.4 | 52.6 | 70.3 | 77.7 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 30.2 | 47.7 | 12.6 | 29.6 | 88.9 | 99.8 |
| thu7 | 30+100+0 | 400 | 480 | 10 | 57.0 | 69.6 | 44.4 | 56.3 | 73.8 | 99.0 |
| thu11 | 30+100+0 | 400 | 480 | 10 | 56.8 | 67.6 | 46.0 | 59.3 | 73.4 | 99.3 |
| thu12 | 30+100+0 | 800 | 480 | 10 | 56.7 | 68.8 | 44.6 | 60.0 | 72.3 | 97.8 |
| thu7s1 | 30+100+0 | 400 | 480 | 10 | 56.4 | 70.8 | 42.0 | 55.6 | 77.3 | 97.8 |
| thu11s1 | 30+100+0 | 400 | 480 | 10 | 55.5 | 68.1 | 43.0 | 51.9 | 74.5 | 99.1 |
| thu6 | 30+100+0 | 400 | 480 | 10 | 54.4 | 67.6 | 41.2 | 59.3 | 74.1 | 99.8 |
| thu7s2 | 30+100+0 | 400 | 480 | 10 | 53.9 | 70.6 | 37.3 | 54.8 | 75.5 | 99.0 |
| thu11s2 | 30+100+0 | 400 | 480 | 10 | 52.9 | 64.6 | 41.2 | 54.8 | 71.2 | 99.5 |
| thu13 | 30+190+0 | 400 | 480 | 10 | 52.2 | 64.4 | 40.1 | 53.3 | 75.8 | 99.9 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 51.8 | 69.1 | 34.5 | 53.3 | 70.6 | 99.5 |
| thu8 | 30+100+30 | 400 | 480 | 10 | 50.7 | 65.0 | 36.4 | 54.8 | 69.2 | 97.5 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 50.5 | 66.1 | 34.9 | 53.3 | 67.3 | 99.5 |
| thu10 | 90+100+0 | 400 | 480 | 10 | 49.9 | 65.7 | 34.0 | 54.1 | 72.3 | 99.6 |
| thu5 | 30+100+0 | 400 | 480 | 10 | 49.6 | 65.3 | 33.9 | 54.1 | 70.9 | 99.8 |
| thu9 | 30+100+100 | 400 | 480 | 10 | 49.0 | 64.5 | 33.6 | 47.4 | 70.3 | 95.6 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 48.5 | 65.6 | 31.5 | 50.4 | 71.6 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 43.4 | 65.9 | 20.8 | 50.4 | 68.0 | 99.8 |

Cấu hình đã chọn: **thu7** (`experiments/thu7.json`: 30 ảnh thật + 100 ảnh synth đã lọc bỏ ảnh xe buýt và nhãn capo, `fliplr` 0.5, `mosaic` 1.0, 400 bước, `imgsz` 480, `freeze` 10, seed 0). AP50 trên 24 ảnh thật đạt 57.0, cao hơn `real_only` **+9.5 điểm** (car +5.0, person +14.0). Trung bình ba seed là 55.8, tức +8.3 điểm. Tôi chọn thu7 thay vì thu11 vì nó cao hơn ở cả ba seed và đơn giản hơn (ít phép biến đổi hơn). Domain gap trên ảnh synth của thu7 còn 99.0 − 57.0 = 42.0 điểm, so với 69.6 của `synth_only`.

Kết luận có số liệu: synth chỉ có ích khi ít và sạch. 200 synth ngẫu nhiên làm giảm 4.1 điểm, 190 synth đã lọc cũng thấp hơn 100 synth đã lọc 4.6 điểm. Phần tăng lớn nhất đến từ augmentation hình học và ghép ảnh (lật ngang, scale, mosaic), giúp lớp person tăng 10–15 điểm. Các cách "làm synth giống thật" (dán vật, đổi màu bằng histogram) không tạo khác biệt vượt nhiễu.

Giới hạn của bằng chứng: cả 17 lượt thử nghiệm đều được chọn và so trên cùng 24 ảnh `test_real` (32 người, 103 xe). Chọn lượt cao nhất trong nhiều lượt trên cùng tập nhỏ là đang khớp theo tập so sánh, nên 57.0 nhiều khả năng lạc quan hơn kết quả trên tập chấm riêng. Chỉ riêng đổi seed đã làm cùng một cấu hình dao động 3.1 điểm (53.9–57.0), và mỗi người bị sót hay tìm được làm AP50 person đổi khoảng 3 điểm, nên các chênh lệch dưới 3 điểm trong bảng (ví dụ thu3 với thu4, thu8 với thu10) không đủ để kết luận. Baseline `real_only` chỉ chạy một seed nên mức +9.5 cũng chịu cùng sai số. Cuối cùng, nhãn do một người rà, nên các ca khó như `r033` hay `r027` có thể khác với nhãn của Coach.
