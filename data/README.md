# Dữ liệu CAPTCHA

Dataset local là `archive.zip` ở root, không được đưa vào Git. Pipeline đọc ZIP trực tiếp,
không giải nén hoặc ghi đè ảnh. Có thể thay `data.source` bằng thư mục ảnh trong config.

- 10.000 JPEG RGB, W×H = 282×90; nhãn là stem tên file, dài 10 ký tự phân biệt hoa/thường.
- Alphabet: `0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz`.
- ZIP SHA-256: `101c494e779d48d797e6568c90bc480332eb337a39095b6eedd78e368f98d271`.
- Nguồn tải/license và độ đúng nhãn so với ảnh chưa được xác nhận; chưa có URL để tự tải.

Tạo manifest một lần theo README root: 7.000/1.500/1.500, seed 42. Manifest CSV lưu SHA-256
từng ảnh, ID, đường dẫn, nhãn và split; Dataset kiểm tra checksum khi đọc. Chép manifest cùng
dataset khi chia sẻ thí nghiệm. Không chạy lại để thay đổi split giữa các run. Nếu dữ liệu đổi,
tạo manifest tên mới. Test set chưa được dùng cho training hoặc diagnostic.
