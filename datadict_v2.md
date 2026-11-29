# Power Consumption of Tetouan City — Data Dictionary v2

Bộ dữ liệu ghi lại phụ tải của ba mạng phân phối điện tại Tétouan, Ma-rốc,
cùng các phép đo thời tiết. CSV trong dự án có **52.416 dòng, 9 cột**,
cách nhau **10 phút**, từ **01/01/2017 00:00** đến **30/12/2017 23:50**.
Tệp đã được kiểm tra và không có dòng trùng, mốc giờ trùng hoặc giá trị thiếu.

- **Tệp dữ liệu** `Data/Tetuan City power consumption.csv`
- **Nguồn** Abdulwahed Salam và Abdelaaziz El Hibaoui (2018),
  [Power Consumption of Tetouan City — UCI](https://doi.org/10.24432/C5B034).
- **Giấy phép** CC BY 4.0.

| Biến trong CSV | Nội dung | Đơn vị | Vai trò trong Task 2 |
|---|---|---|---|
| `DateTime` | Thời điểm ghi nhận, theo định dạng tháng/ngày/năm và giờ:phút | Ngày giờ | Sắp xếp, chia tập và căn mốc dự báo |
| `Temperature` | Nhiệt độ không khí tại Tétouan | °C | Đầu vào |
| `Humidity` | Độ ẩm tương đối tại Tétouan | % | Đầu vào |
| `Wind Speed` | Tốc độ gió | m/s | Đầu vào |
| `general diffuse flows` | Phép đo bức xạ khuếch tán tổng quát | W/m² | Đầu vào |
| `diffuse flows` | Phép đo bức xạ khuếch tán | W/m² | Đầu vào |
| `Zone 1 Power Consumption` | Phụ tải mạng phân phối Zone 1 | Thang gốc của CSV | Đầu vào và mục tiêu |
| `Zone 2  Power Consumption` | Phụ tải mạng phân phối Zone 2 | Thang gốc của CSV | Chỉ dùng để mô tả dữ liệu |
| `Zone 3  Power Consumption` | Phụ tải mạng phân phối Zone 3 | Thang gốc của CSV | Chỉ dùng để mô tả dữ liệu |


## Cấu hình Task 2

- **Mục tiêu** dự báo `Zone 1 Power Consumption` từ t+1 đến t+5,
  tức 10–50 phút sau thời điểm cuối của đầu vào.
- **Đầu vào** cả hai mô hình dùng cùng 12 bước lịch sử của Zone 1,
  `Temperature`, `Humidity`, `Wind Speed`, `general diffuse flows` và `diffuse flows`.
  Kích thước mỗi mẫu là `(12, 6)`.
- **Chia tập** Train 70%, Validation 15%, Test 15% theo thứ tự thời gian.
- **Chuẩn hóa** fit StandardScaler trên Train. Dùng scaler riêng của target
  để đưa dự báo và nhãn test về thang gốc.
- **Baseline** dùng giá trị mới nhất (Persistence) hoặc giá trị ở cùng giờ hôm trước.
- **Huấn luyện** SimpleRNN 64 units, tanh, Adam, MSE, tối đa 20 epoch, batch size 128.
  Khôi phục trọng số ở epoch tốt nhất theo validation loss. Hai cấu hình khác nhau ở khối Attention
  và đầu ra của khối này được nối vào decoder trước khi dự báo.
- **Đánh giá** R², NSE, MAE và RMSE trên toàn bộ Test và theo từng bước dự báo.

Mở `Task2_Encoder_Decoder_v2.ipynb` từ thư mục gốc dự án và chọn **Run All**.
Kernel cần có NumPy, Pandas, Matplotlib, Seaborn, scikit-learn và TensorFlow.
