# Quy tắc dự án CAPTCHA PyTorch

## Phạm vi

- Mục tiêu: CNN Encoder + LSTM Decoder + Attention cho CAPTCHA image-to-sequence.
- Đọc `docs/methodology.md`, README và `git status` trước khi sửa; giữ thay đổi của người khác.
- Pipeline PyTorch nằm trong `src/captcha_ocr`; đọc README để chạy CLI.
- Legacy TensorFlow được bảo toàn trong Git, không phải thiết kế chuẩn.
- Kết quả full training đầu tiên được ghi trong README.
- Tệp này là hướng dẫn hiện hành; chỉ sửa đúng phạm vi được giao.

## Cấu trúc hiện hành

```text
src/captcha_ocr/
  data.py          # manifest, Dataset, preprocessing
  tokens.py        # alphabet, encode/decode và teacher-forcing shift
  model.py         # CNN encoder, LSTM decoder, attention
  decoding.py      # autoregressive inference
  metrics.py       # OCR metrics và metrics phụ theo đề
  train.py         # train, validation, checkpoint
  evaluate.py      # load model, đánh giá và xuất prediction
  runtime.py       # config, seed và checkpoint helpers
  plotting.py      # xuất loss/OCR curves từ history
configs/           # cấu hình thí nghiệm
tests/             # kiểm tra hành vi quan trọng
notebook/          # tùy chọn cho khám phá, gọi package
archive.zip        # dataset local bất biến; có thể dùng data/raw/ thay thế
data/manifests/    # nhãn và split cố định
runs/<run_id>/     # config, history, checkpoint, metrics, predictions
docs/methodology.md
pyproject.toml
```

## Mã nguồn và lựa chọn thiết kế

- Core training/inference nằm trong `.py`; notebook không sao chép logic của package.
- Ưu tiên `nn.Module`, `Dataset`, `DataLoader` và vòng lặp PyTorch thông thường.
- Hàm có trách nhiệm rõ, tên có nghĩa, comment giải thích lý do; type hint ở API hữu ích.
- Tránh code chết, import thừa, logic lặp và lồng điều kiện khó đọc.
- Chia sẻ preprocessing, token mapping và decoding giữa train, evaluate và predict.
- Dùng đường dẫn tường minh từ cấu hình/CLI; báo lỗi rõ khi thiếu dữ liệu.
- Không thêm framework, registry, base class hoặc dependency khi cách đơn giản đã đủ.
- Backbone, số block/channels, kích thước ảnh, RGB/grayscale và hyperparameter có thể điều chỉnh.
- Có thể dùng CNN tự xây hoặc backbone như ResNet18; chọn theo chất lượng, chi phí và độ đơn giản.
- BiLSTM là tùy chọn; không mặc định bắt buộc hoặc cấm dùng.
- Khai báo dependency thực dùng và lưu phiên bản môi trường đủ để cài lại.
- Tính đúng khoa học quan trọng hơn tương thích với lỗi hoặc thiết kế legacy.

## Dữ liệu và đánh giá

- Giữ nguyên ảnh raw; ghi nguồn dữ liệu, quy tắc nhãn và phiên bản/split sử dụng.
- Giữ hoa/thường và số 0 đầu; kiểm tra ảnh đọc được, alphabet, độ dài và split không giao nhau.
- Kiểm tra trùng nội dung giữa split; xử lý theo nhóm nếu biết các ảnh có cùng nguồn liên quan.
- Báo mẫu lỗi, không âm thầm sửa nhãn hoặc loại mẫu khỏi kết quả.
- Đóng băng manifest; chỉ dùng train/validation để chọn preprocessing, model và hyperparameter.
- Tên file/nhãn chỉ phục vụ tra cứu và đánh giá, không là đặc trưng đầu vào model.
- Teacher forcing dùng cho train/loss; OCR metrics dùng autoregressive prediction không có nhãn thật.
- Dùng `model.eval()` và `torch.inference_mode()` khi đánh giá; không augmentation ngẫu nhiên.
- Exact sequence accuracy là metric chính; báo thêm character accuracy và corpus CER.
- Không gộp special token vào character accuracy hoặc nhầm teacher-forced accuracy với OCR accuracy.
- Báo R²/NSE/MAE/RMSE theo đề, nêu mapping ID và hạn chế; R² không phải Pearson r bình phương.

## Tái lập và theo dõi run

- Lưu manifest cố định; đặt và ghi seed cho Python, NumPy nếu dùng, PyTorch và DataLoader.
- Một seed đủ cho course project; chạy thêm seed khi cần đánh giá độ ổn định và có ngân sách.
- Không bắt buộc deterministic algorithms hay resume giống từng bit; báo giới hạn tái lập.
- Mỗi run có thư mục riêng; lưu config, seed, phiên bản Python/PyTorch và device.
- Ghi commit mã nguồn nếu có, split dùng, preprocessing và token mapping để hiểu và chạy lại run.
- Lưu history theo epoch, metrics và prediction từng ảnh bằng JSON/CSV; không cần dịch vụ tracking.
- So sánh thí nghiệm trên cùng split, định nghĩa metric và ngân sách hợp lý; ghi khác biệt quan trọng.

## Checkpoint

- Lưu `state_dict` và cấu hình đủ để tái dựng model, vocabulary và preprocessing.
- Chọn `best.pt` theo **validation loss thấp nhất**; nếu bằng nhau giữ checkpoint trước.
- Validation loss là cross entropy teacher-forced trên token target hợp lệ, cùng cách tính mỗi epoch.
- Load lại `best.pt` trước đánh giá test; exact-match không phải tiêu chí chọn checkpoint.
- `last.pt` và resume là tùy chọn; nếu hỗ trợ, lưu epoch, optimizer và scheduler đang dùng.
- Không ghi đè run khác; inference độc lập không phụ thuộc trạng thái notebook hoặc nhãn test.

## Kiểm thử và bàn giao

- Kiểm tra token round-trip/teacher-forcing shift, shape và thứ tự không gian của encoder.
- Test attention đúng trục, loss/gradient finite, greedy không dùng target và metrics với ví dụ biết đáp án.
- Smoke test một bước train và save/load để phát hiện lỗi pipeline trước run dài.
- Overfit 32 ảnh train là diagnostic hữu ích khi cần, không phải điều kiện cứng để tiếp tục.
- Không tự chạy training dài ngoài phạm vi nhiệm vụ; không báo kết quả chưa đo.
- Bàn giao nêu thay đổi, kiểm tra đã chạy và giới hạn; chỉ sửa tài liệu thì kiểm tra tài liệu là đủ.
