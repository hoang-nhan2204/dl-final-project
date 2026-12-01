# Phương pháp CAPTCHA image-to-sequence

## 1. Yêu cầu và trạng thái

Task 3 trong [đề bài](../Final%20Project%20Requirements%202026.pdf) yêu cầu dự đoán chuỗi từ ảnh
và báo **R², NSE, MAE, RMSE**; CNN encoder + RNN/LSTM decoder là kiến trúc gợi ý, attention
là tùy chọn của đề. [Mẫu báo cáo](../Final%20Major%20Assignment%20Report%202026.docx) yêu cầu
nguồn dữ liệu, split, kiến trúc, hyperparameter và kết quả test.

**Lựa chọn đã triển khai:** PyTorch, CNN residual Encoder + LSTM Decoder + additive attention.
Framework và cấu hình mạng cụ thể là lựa chọn dự án, không phải yêu cầu bắt buộc của đề.

Pipeline hiện ở `src/captcha_ocr`, chạy bằng CLI trong README; không phụ thuộc notebook.
Legacy TensorFlow đã xóa khỏi working tree sau khi đối chiếu với bản Git commit
`788cc2a32e0caa01f4fadd03b635ac186a291016`. Bản cũ không attention, bản mới có attention và BiLSTM;
chúng không là thiết kế chuẩn. Con số 12% trong tài liệu cũ thiếu log/checkpoint và còn gộp EOS.
Smoke/diagnostic và full training đầu đã hoàn tất với nguyên cấu hình đã chốt, không tuning.
Test set không được dùng. Kết quả kiểm chứng được tổng hợp trong [README](../README.md),
chi tiết từng run nằm trong artifacts local dưới `runs/`.

## 2. Dữ liệu và split

Kiểm tra `archive.zip` hiện có xác nhận:

- 10.000 ảnh JPEG RGB, kích thước **W×H = 282×90**.
- Stem tên file được dùng làm nhãn; tất cả dài 10 ký tự, phân biệt hoa/thường.
- Alphabet: `0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz` (62 ký tự).
- Không thấy ảnh hỏng hoặc trùng byte/pixel chính xác; chưa kiểm tra gần trùng.
- Chữ số xuất hiện thường hơn từng chữ cái; cần báo baseline thay vì chỉ so với đoán đều 62 lớp.

Nguồn tải, giấy phép và độ đúng của nhãn so với nội dung ảnh vẫn cần xác nhận. SHA-256 của ZIP:

```text
101c494e779d48d797e6568c90bc480332eb337a39095b6eedd78e368f98d271
```

CLI chuẩn bị dữ liệu tạo split **7.000 train / 1.500 validation / 1.500 test**: sort đường dẫn
rồi shuffle seed 42. Manifest local lưu ID, đường dẫn tương đối, label, split và SHA-256 ảnh;
Dataset kiểm tra checksum khi đọc. CLI từ chối ghi đè manifest; giữ split cố định giữa các run.
Kiểm tra giao nhau và trùng nội dung giữa các tập; nếu biết nhóm ảnh cùng nguồn sinh, cân nhắc
split theo nhóm. Random split không chứng minh khả năng tổng quát sang generator/font mới.

Giữ nhãn dạng string, bảo toàn số 0 đầu và hoa/thường. Báo lỗi khi ảnh không đọc được, nhãn ngoài
alphabet hoặc khác độ dài; không tự sửa hay âm thầm bỏ mẫu. Kiểm tra thủ công mẫu train/validation
để xác nhận nhãn. Không dùng tên file làm đặc trưng model hoặc test để quyết định phương pháp.

## 3. Kiến trúc hiện tại và lựa chọn có thể điều chỉnh

```text
Ảnh → preprocessing → CNN encoder → spatial features
                                    ↓
SOS / ký tự trước → embedding → LSTM decoder + attention → logits ký tự
```

### Ảnh và CNN encoder

Config `attention.json` hiện chọn RGB, resize bilinear H×W = 48×160, float32 chuẩn hóa
`pixel/255` rồi `(x-0.5)/0.5`; không augmentation. RGB giữ tín hiệu màu khi chưa có bằng chứng
màu vô ích. Train/validation/predict dùng chung preprocessing. Đây là cấu hình khởi đầu có thể
đổi, không phải khẳng định độ phân giải hoặc màu tối ưu.

Backbone là ba residual blocks có channels 32/64/128, mỗi block hai convolution 3×3, BatchNorm,
ReLU và skip projection; stride lần lượt (2,2), (2,2), (2,1). Feature map B×128×6×40 được lấy
trung bình theo chiều cao rồi transpose thành B×40×128. Ghép tọa độ ngang chuẩn hóa [-1,1] và
projection+tanh tạo memory B×40×128 để attention biết cả nội dung lẫn vị trí.

Lựa chọn này giữ 40 vị trí ngang cho 10 ký tự, ít tham số và chạy diagnostic CPU nhanh, không cần
torchvision hoặc tải pretrained weights. Đây là CNN residual nhỏ tự xây, không gọi là ResNet18
hoặc bản sao CNN TensorFlow. Vertical average có thể mất chi tiết và receptive field có thể chưa
đủ; cần validation/full training để đánh giá. Có thể thay bằng ResNet18, đổi kích thước/channels,
RGB/grayscale hoặc thêm BiLSTM nếu hợp lý; nếu pretrained phải ghi nguồn weights/normalization.
Không khóa các lựa chọn đó như yêu cầu khoa học.

### LSTM decoder và attention

Config chính dùng embedding 64, LSTMCell hidden 192, dropout output 0.2; hidden/cell ban đầu
là hai linear+tanh từ mean memory. Đây là hyperparameter có thể đổi. Với encoder features F_i
và query q_t = hidden trước bước hiện tại, additive attention tính:

```text
e[t,i] = vᵀ tanh(W_f F_i + W_q q_t + b)
alpha[t,:] = softmax(e[t,:], dim=spatial_position)
context[t] = sum_i alpha[t,i] F_i
```

Context ghép với embedding token trước để đưa vào LSTMCell (input feeding); context và hidden
mới ghép qua dropout+linear để tạo 62 logits. Attention chuẩn hóa trên vị trí ảnh. Encoder và
key projection chỉ tính một lần mỗi lần generate, giữ cùng recurrence khi train/inference.

### Token, teacher forcing và inference

Với dữ liệu dài cố định 10, lựa chọn tối giản là 62 lớp ký tự đầu ra và SOS chỉ dùng ở embedding
đầu vào; không cần EOS/PAD. Lưu mapping nhất quán; target `B×10`, dtype `torch.long`.
Teacher forcing dùng input `[SOS,c1,...,c9]` để học target `[c1,...,c10]`:
`p(y|x) = product_t p(y_t|x,y_<t)`. Dùng cross entropy trên logits, không softmax trước loss.
Teacher forcing đầy đủ là điểm khởi đầu đơn giản, có thể điều chỉnh nếu cần và ghi cấu hình.

Inference autoregressive không nhận nhãn: encode ảnh một lần, bắt đầu SOS, sinh argmax từng
bước rồi đưa ký tự vừa dự đoán vào bước sau, giữ state LSTM. Greedy decoding sinh 10 ký tự là
baseline phù hợp; không cần beam search ở bước đầu. Nếu chuyển sang EOS/nhãn biến độ dài, phải
quy định dừng, padding/mask và cách đánh giá; không tính special token là ký tự nhận dạng.

## 4. Huấn luyện và lựa chọn checkpoint

Optimizer, learning rate, batch size, số epoch, scheduler, dropout và gradient clipping là
hyperparameter có thể điều chỉnh trên validation; không có giá trị số bắt buộc trong đặc tả.
Lưu cấu hình thực chạy. Chỉ fit thống kê hoặc thành phần học từ dữ liệu trên train. Config chính
hiện dùng Adam lr=1e-3, batch 64, tối đa 100 epoch, clip norm 5, ReduceLROnPlateau factor 0.5 /
patience 5, early stopping patience 15; các giá trị này giữ nguyên trong full training đầu tiên.

Theo dõi train loss và **validation teacher-forced cross entropy**, lấy trung bình theo số token
target hợp lệ để batch cuối không bị tính trọng số sai. Validation loss phải dùng cùng định nghĩa
giữa các epoch. Lưu **best.pt khi validation loss giảm**, nếu bằng nhau giữ checkpoint trước.
Nếu dùng early stopping hoặc scheduler theo plateau, theo dõi validation loss và ghi cấu hình.
Exact-match là metric đánh giá chính nhưng **không dùng để chọn checkpoint**.

Dùng `model.eval()` và `torch.inference_mode()` cho validation/test. Tính OCR metrics bằng
prediction autoregressive, tách biệt với teacher-forced loss/accuracy. Sau khi chốt phương pháp,
load lại `best.pt` để đánh giá test; không dùng test chọn epoch, preprocessing hoặc hyperparameter.

Overfit **32 ảnh train** là diagnostic hữu ích khi nghi pipeline/model lỗi; có thể đơn giản hóa
regularization để kiểm tra. Không yêu cầu phải đạt 100% hoặc vượt qua bước này mới được train
đầy đủ. Kết quả tập nhỏ không dùng làm bằng chứng tổng quát hóa.

Chế độ `--overfit 32` dùng đúng 32 ảnh train cho cả cập nhật và reconstruction evaluation,
đặt scope `train_diagnostic`; selection loss khi đó là train reconstruction CE, không phải
validation loss độc lập. Chế độ này dừng khi tái dựng đủ 32/32 hoặc hết budget; checkpoint vẫn
chọn CE thấp nhất. Lần diagnostic ban đầu dùng config lưu trong run artifact: channels 16/32/64, hidden 128,
dropout 0, batch 32, lr=0.003, tối đa 300 epoch; không là kết quả của cấu hình chính hay đánh giá tổng quát hóa.

Một baseline majority theo vị trí (chưa có CLI riêng), chỉ lấy từ train, giúp phát hiện mô hình
chưa đọc ảnh. Khi so sánh kiến trúc hoặc attention/no-attention, giữ split, metrics và ngân sách
tương đương, ghi rõ khác biệt. Không cần ma trận ablation lớn hoặc nhiều seed cho course project.

## 5. Đánh giá

Đánh giá case-sensitive trên toàn bộ test bằng autoregressive predictions:

- **Exact sequence accuracy:** số ảnh dự đoán đúng toàn chuỗi / tổng số ảnh; metric chính.
- **Positional character accuracy:** số ký tự đúng vị trí / tổng số ký tự, với chuỗi dài 10.
- **Corpus CER:** tổng Levenshtein distance / tổng độ dài nhãn thật; tính substitution, insertion
  và deletion. CER không luôn bằng `1 - positional accuracy`, kể cả với chuỗi cùng độ dài.

Không bỏ mẫu dự đoán sai khỏi mẫu số. Nếu output vi phạm alphabet/độ dài đã chọn, báo lỗi pipeline
và giữ prediction để kiểm tra, không âm thầm lọc. Accuracy từng vị trí, confusion và attention map
là phân tích bổ sung khi hữu ích; attention đẹp không chứng minh nhận dạng đúng.

### R², NSE, MAE, RMSE theo đề

Do đề yêu cầu metrics hồi quy cho đầu ra phân loại, báo thêm chúng với giới hạn rõ ràng.
Mapping ký tự sang ID 0..61 theo alphabet ở mục 2; flatten N×10 cặp vị trí thành M phần tử:

```text
MAE  = mean(abs(y - y_hat))
RMSE = sqrt(mean((y - y_hat)²))
SSE  = sum((y - y_hat)²)
SST  = sum((y - mean(y))²)
R² = NSE = 1 - SSE/SST
```

Với cùng vector và cách tổng hợp, R² và NSE trùng nhau. R² có thể âm, không dùng Pearson r bình
phương thay thế. Nếu SST=0, báo undefined (`null` kèm lý do). Khoảng cách ID không có ý nghĩa
thứ bậc; các điểm này phụ thuộc mapping nên chỉ bổ sung theo đề, không thay OCR metrics hoặc
validation loss. Nếu báo theo vị trí, phân biệt với pooled metrics. Cần xác nhận cách diễn giải
này với giảng viên. Tham khảo [định nghĩa R²](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html).

## 6. Tái lập, checkpoint và kiểm tra tối thiểu

Mỗi run có thư mục riêng chứa config, seed, token mapping/preprocessing, history, `best.pt`,
metrics và prediction CSV (ID, true label, predicted label). Ghi split dùng, phiên bản
Python/PyTorch, device và commit nếu có; lưu phiên bản dependencies đủ để cài lại môi trường.
Không cần hash mọi artifact, snapshot toàn hệ thống hoặc dịch vụ tracking.

Đặt seed Python, NumPy nếu dùng, PyTorch và DataLoader. Một seed đủ; chạy thêm khi cần và có
ngân sách. Seed không bảo đảm giống từng bit trên mọi phần cứng/phiên bản. Deterministic mode
là công cụ debug tùy chọn, không yêu cầu deterministic resume.

Checkpoint lưu `state_dict` và thông tin đủ để tái dựng model, preprocessing, vocabulary.
Hiện chưa hỗ trợ resume/`last.pt`; nếu thêm sau này, lưu epoch, optimizer và scheduler đang dùng.
Không ghi đè run khác hoặc phụ thuộc biến notebook để load model. Xem [hướng dẫn checkpoint PyTorch](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html).

Kiểm tra tập trung vào lỗi có ý nghĩa: token round-trip và dịch target; shape/thứ tự không gian;
attention đúng trục; loss/gradient finite; greedy không dùng target; metrics với ví dụ biết đáp án;
smoke train một bước và save/load ở eval. Không cần framework test phức tạp hoặc test mô phỏng
lại toàn bộ implementation. Notebook chỉ khám phá/vẽ qua package; triển khai vẫn nằm trong `.py`.

Còn mở: nguồn/license dữ liệu, kiểm chứng nhãn và log gốc của mức 12%, cách giảng viên chấp nhận
metrics hồi quy, cùng ngân sách/phần cứng thực chạy. Các lựa chọn kiến trúc và hyperparameter sẽ
chỉ được điều chỉnh ở thí nghiệm sau dựa trên train/validation. Full training đầu tiên dừng ở
epoch 65, chọn epoch 50 theo validation loss; kết quả trong README và `runs/full-attention-v1`.
Test set chưa được sử dụng.

## 7. Ablation study: thiết kế đối chứng

Bốn run mới được train từ đầu bằng seed 42 trên cùng 7.000 train / 1.500 validation, cùng
preprocessing và toàn bộ protocol `attention.json`; không dùng test, không fine-tune từ best.pt.
Model gốc và artifact gốc giữ nguyên. Factory mặc định vẫn tạo đúng `CaptchaModel` ban đầu;
phần thay thế nằm trong `ablations.py`. Các trọng số chung được khởi tạo giống baseline và
không làm dịch RNG stream bởi việc khởi tạo lớp thay thế.

| Biến thể | Thành phần thay thế | Còn dùng ký tự trước? |
|---|---|---|
| No Attention | Context = mean memory ở mọi bước; không learned attention | Có |
| No Previous Token | Embedding token được thay bằng một vector SOS học được dùng ở mọi bước | Không |
| No LSTM | Query không recurrent = tanh(mean-image projection + step embedding + token projection) | Có, chỉ token trước, không hidden/cell tuần tự |
| CNN-only | Memory chia 10 vùng ngang bằng adaptive average pooling, dropout + linear 62 lớp mỗi vùng | Không |

No LSTM giữ attention, token embedding và output head; step embedding là phép thay thế cần thiết
để phân biệt 10 vị trí khi không còn recurrent state. CNN-only là baseline phân loại theo vị trí,
không phải một phép loại bỏ đơn lẻ. Số tham số lần lượt: full 746.622; No Attention 684.798;
No Previous Token 742.654; No LSTM 439.614; CNN-only 322.878. Không tuyên bố capacity-matched.

Mọi run chọn checkpoint theo validation CE thấp nhất, scheduler/early stopping giữ nguyên; số epoch
thực chạy có thể khác vì plateau khác nhau. Báo autoregressive exact-match, character accuracy,
CER và validation CE của best checkpoint. Với No Previous Token/CNN-only, target chỉ đi vào loss;
logits không phụ thuộc teacher forcing, nên loss train/eval vẫn cùng CE nhưng không có điều kiện ký tự trước.
Chênh lệch một seed chỉ là mô tả, không chứng minh statistical significance hay tác dụng độc lập tuyệt đối của mỗi thành phần. Các run chạy đồng thời
trên CPU nên không dùng wall time để so sánh tốc độ kiến trúc.

Trước full training: kiểm tra không rò target vào No Previous Token/CNN-only, không LSTM state
trong No LSTM, context uniform và không phụ thuộc query trong No Attention, gradient hữu hạn,
shared initialization, save/load và smoke trên dữ liệu thật. Baseline đạt 96,93% được tái sử dụng,
không train lại hoặc ghi đè checkpoint. Kết quả được kiểm tra/tổng hợp từ artifacts bằng
`python -m captcha_ocr.ablation_report`, lưu tại [ablation-study](results/ablation-study/comparison.csv).
Notebook chỉ đọc báo cáo để hiển thị; bảng số liệu và diễn giải trong README.
