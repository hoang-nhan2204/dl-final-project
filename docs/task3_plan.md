# Task 3 – Kế hoạch: CAPTCHA Image-to-Sequence (CNN Encoder – LSTM Decoder + Attention)

## 1. Đề bài và dữ liệu

- Đề (Task 3): từ một ảnh, dự đoán chuỗi ký tự đầu ra. Kiến trúc gợi ý: **CNN Encoder + RNN/LSTM
  Decoder**, có thể thêm **Attention**. Đánh giá bằng **R², NSE, MAE, RMSE**.
- Dữ liệu hiện có (`data/raw/images`, manifest do `scripts/build_manifest.py` tạo):
  - 10.000 ảnh JPG, cùng kích thước **282 × 90**, chia 7000 / 1500 / 1500 (train / val / test).
  - Label = tên file, **luôn dài 10 ký tự**, gồm **62 ký tự** (0-9, A-Z, a-z).
  - Ảnh nền nhiễu xám, mỗi ký tự một màu, lệch lên/xuống, có khoảng trống ngẫu nhiên.
    Màu không mang thông tin về nhãn nên có thể dùng ảnh xám.
  - Các cặp dễ nhầm: `0/O/o`, `1/l/I`, `5/S/s`, `C/c`, `V/v`, `W/w`, `X/x`, `Z/z`.

## 2. Vì sao notebook cũ đoán gần như sai hết

Kết quả cũ: accuracy validation khoảng 12% (teacher forcing), test dự đoán toàn `7777777770`
(model sụp về một chuỗi hằng). Các lỗi tìm được, xếp theo mức nghiêm trọng:

1. **Biến ảnh thành chuỗi sai cách (lỗi chính).** Sau CNN, feature map có shape
   `(H=15, W=40, C=128)`. `Reshape((40, -1))` chỉ cắt mảng theo thứ tự bộ nhớ (hàng trước), nên mỗi
   "time step" là một mẩu của một hàng ảnh chứ không phải một **cột** từ trái sang phải. Thứ tự
   trái → phải của ký tự bị phá vỡ, nên encoder LSTM không học được gì có nghĩa.
   Cách đúng: `Permute((2, 1, 3))` để đưa chiều rộng lên trước → `(40, 15, 128)`, rồi
   `Reshape((40, 15 * 128))`.
2. **Không có Attention → thắt cổ chai.** Decoder chỉ nhận `[h, c]` cuối của encoder, tức một
   vector 256 chiều phải nhớ cả 10 ký tự. Với chuỗi dài 10 và 62 lớp, model dễ rơi vào đoán ký tự
   phổ biến nhất (chữ số xuất hiện nhiều gấp khoảng 3 lần chữ cái). Đây là lý do có chuỗi `777…`.
3. **CNN quá yếu.** Chỉ có 3 lớp Conv, không có BatchNormalization; chiều cao chỉ giảm còn 15 nên
   mỗi bước mang 1920 số, phần lớn là nhiễu nền.
4. **Train quá ngắn.** Chỉ chạy khoảng 8 epoch rồi EarlyStopping dừng (patience 5 trên
   `val_loss`), không giảm learning rate.
5. **Cell inference bị hỏng định dạng.** Mã nguồn cell 10 chứa ký tự `\n` dạng chữ, nên khi chạy
   sẽ báo `SyntaxError`.
6. Phần metrics mới chỉ là ghi chú, chưa có code.

## 3. So sánh các hướng kiến trúc

| Hướng | Có phải Encoder–Decoder? | Độ khó code/giải thích | Nhận xét |
|---|---|---|---|
| **A. CNN → BiLSTM encoder → LSTM decoder + Attention (teacher forcing)** | Có, đúng đề | Trung bình | Chuẩn "Show, Attend and Read" / ASTER. Chọn hướng này. |
| B. CNN → LSTM decoder, không Attention | Có | Dễ | Giống bản cũ, bị thắt cổ chai, chỉ dùng làm baseline. |
| C. CRNN + CTC loss | Không hẳn (không có decoder sinh từng bước) | Trung bình | Rất mạnh cho OCR nhưng lệch yêu cầu "decoder". Chỉ nên nhắc trong báo cáo. |
| D. Transformer (ViT/TrOCR) | Có | Khó | Quá phức tạp, khó trả lời khi cô hỏi kỹ, cần nhiều dữ liệu. |

**Đề xuất: hướng A**, và giữ hướng B làm baseline để so sánh trong báo cáo (cho thấy Attention
giúp ích bao nhiêu).

## 4. Kiến trúc đề xuất (hướng A)

```
Ảnh xám 64×192×1
   │
   ▼  CNN Encoder (Sequential)
Conv(32)-BN-ReLU → MaxPool(2,2)     → 32×96×32
Conv(64)-BN-ReLU → MaxPool(2,2)     → 16×48×64
Conv(128)-BN-ReLU ×2 → MaxPool(2,1) →  8×48×128   (chỉ giảm chiều cao, giữ chiều rộng)
Conv(256)-BN-ReLU ×2 → MaxPool(2,1) →  4×48×256
   │
   ▼  Map-to-Sequence
Permute((2,1,3)) → 48×4×256 → Reshape((48, 1024)) → Dense(256)
   │                 (48 bước thời gian = 48 dải dọc từ trái sang phải)
   ▼  Sequence encoder
Bidirectional(LSTM(128, return_sequences=True)) → encoder_outputs: 48×256
   │
   ▼  Decoder (teacher forcing khi train)
token_input [<SOS>, c1..c10] → Embedding(VOCAB, 64) → LSTM(256, return_sequences=True)
   → decoder_outputs: 11×256
   │
   ▼  Attention (Bahdanau / additive)
context = AdditiveAttention()([decoder_outputs, encoder_outputs])   → 11×256
Concatenate([decoder_outputs, context]) → Dense(256, tanh) → Dropout → Dense(VOCAB, softmax)
   │
   ▼
Xác suất cho [c1..c10, <EOS>]
```

Các điểm cần giải thích được khi cô hỏi:

- **Pool (2,1) ở hai block cuối:** chỉ giảm chiều cao. Chiều rộng còn 48 bước, nhiều hơn 10 ký tự,
  nên mỗi ký tự rơi vào vài bước và Attention có đủ "ô" để chọn.
- **Permute trước Reshape:** để mỗi time step đúng là một cột ảnh từ trái sang phải (sửa lỗi số 1).
- **BiLSTM encoder:** mỗi cột biết thêm ngữ cảnh hai bên, giúp tách các ký tự dính nhau.
- **Attention:** ở mỗi bước, decoder hỏi "ký tự tiếp theo nằm ở cột nào?". Lớp `AdditiveAttention`
  tính điểm `score = vᵀ·tanh(W₁·h_dec + W₂·h_enc)`, đưa qua softmax trên 48 cột rồi lấy tổng có trọng
  số → `context`. Có thể vẽ heatmap trọng số (`return_attention_scores=True`) để minh họa trong báo
  cáo: đường chéo từ trái sang phải.
- **Teacher forcing:** khi train, đầu vào decoder là ký tự **thật** của bước trước
  (`<SOS> + label`), đích là `label + <EOS>`. Nhờ vậy cả model là một đồ thị Functional duy nhất,
  train bằng `model.fit`, **không cần class hay vòng lặp tùy biến**.
- **Không khởi tạo state decoder từ encoder:** Attention đã đưa thông tin ảnh vào mọi bước nên
  không cần. Nếu muốn, có thể khởi tạo bằng `GlobalAveragePooling1D(encoder_outputs) → Dense`,
  nhưng nên giữ đơn giản.
- **Vì sao vẫn cần `<EOS>`:** label luôn dài 10 nên về kỹ thuật có thể bỏ. Giữ `<EOS>` để đúng mô
  hình seq2seq tổng quát và dễ giải thích, khi giải mã chỉ cần dừng sau 10 bước hoặc khi gặp `<EOS>`.

Số tham số ước tính khoảng 2–3 triệu, train được trên Colab GPU trong khoảng 10–20 phút.

## 5. Cấu trúc notebook mới (`notebook/captcha_seq2seq_attention.ipynb`)

Mỗi mục là 1 ô markdown giải thích và 1–2 ô code ngắn, theo quy định code trong `AGENTS.md`.

1. **Cấu hình**: import, seed, hằng số (`IMG_H=64`, `IMG_W=192`, `BATCH=64`, `EPOCHS=60`,
   `LR=1e-3`), đường dẫn.
2. **Đọc manifest** `train/val/test.csv`: in số mẫu, độ dài label, tần suất ký tự (biểu đồ cột) và
   hiển thị 8 ảnh mẫu.
3. **Vocabulary**: `["<PAD>", "<SOS>", "<EOS>"] + sorted(chars)`, hàm `encode_label`
   (trả về `decoder_input`, `decoder_target`) và `decode_ids`.
4. **Tiền xử lý ảnh** (`load_image`): đọc → grayscale → resize 64×192 → chia 255. Vẽ ảnh trước và
   sau xử lý.
5. **Augmentation nhẹ (chỉ tập train)**: đổi độ sáng/độ tương phản ngẫu nhiên. Không lật ảnh, không
   xoay mạnh, vì lật sẽ làm sai thứ tự ký tự.
6. **`tf.data` pipeline**: `from_tensor_slices` → `map` → `shuffle` (train) → `batch` → `prefetch`.
   Kiểm tra shape một batch.
7. **CNN Encoder** (`Sequential`) → `summary()` và in shape đầu ra để chứng minh 48 bước.
8. **Model đầy đủ** (Functional API): encoder → BiLSTM → embedding + decoder LSTM →
   `AdditiveAttention` → Dense. Gọi `summary()` và `plot_model` để có hình cho báo cáo.
9. **Compile & train**: `Adam(1e-3)`, `SparseCategoricalCrossentropy`, metric accuracy.
   Callbacks: `ModelCheckpoint(val_loss)`, `ReduceLROnPlateau(factor=0.5, patience=3)`,
   `EarlyStopping(patience=10, restore_best_weights=True)`. Lưu history ra CSV.
10. **Biểu đồ** loss/accuracy train và val.
11. **Inference – greedy decoding theo batch**: bắt đầu bằng `tokens = [<SOS>, PAD…]`, lặp 10 lần,
    mỗi lần gọi `model.predict` cho cả batch test, lấy `argmax` tại bước `t` và ghi vào `tokens[t+1]`.
    Không cần model inference riêng, chỉ khoảng 10 dòng code (viết lại cho đúng cell bị hỏng).
12. **Đánh giá** (mục 6), lưu `outputs/seq2seq_test_predictions.csv`.
13. **Phân tích lỗi**: hiện các ảnh đoán sai, ma trận nhầm lẫn của các ký tự hay sai nhất, accuracy
    theo vị trí 1..10.
14. **Trực quan Attention**: chạy lại model với `return_attention_scores=True` cho 1 ảnh, vẽ
    heatmap 10 × 48 chồng lên ảnh.
15. *(Tùy chọn)* **Baseline không Attention** (hướng B, sửa lỗi Permute) để so sánh trong bảng kết quả.

## 6. Đánh giá: R², NSE, MAE, RMSE cho bài toán chuỗi ký tự

Đề bắt buộc dùng 4 chỉ số hồi quy, nhưng đầu ra ở đây là ký tự (dữ liệu phân loại). Đề xuất:

- **Cách tính:** đổi mỗi ký tự thành **chỉ số (ID) trong vocabulary**. Ghép tất cả vị trí của mọi
  mẫu test thành hai vector `y_true` và `y_pred` (1500 × 10 = 15.000 phần tử, nếu chuỗi dự đoán
  ngắn hơn thì đệm PAD), rồi tính:
  - `MAE = mean(|y - ŷ|)`, `RMSE = sqrt(mean((y - ŷ)²))`
  - `NSE = 1 - Σ(y - ŷ)² / Σ(y - ȳ)²`
  - `R²`: dùng `sklearn.metrics.r2_score`. Khi tính trên cùng `y_true`/`y_pred` thì công thức này
    trùng với NSE. Báo cáo cần ghi rõ điều đó (NSE xuất phát từ thủy văn, R² theo định nghĩa hệ số
    xác định). Có thể báo thêm R² dạng bình phương hệ số tương quan Pearson để thấy khác biệt.
  - Tính thêm **theo từng vị trí** (bước 1..10) rồi lấy trung bình. Đây là cách áp dụng cho
    seq2seq nhiều bước giống Task 2.
- **Hạn chế cần nêu trong báo cáo:** ID ký tự không có thứ tự ý nghĩa (đoán `a` thành `b` bị phạt
  nhẹ hơn đoán `a` thành `Z`), nên MAE và RMSE chỉ mang tính tham khảo. Nên sắp vocabulary theo
  thứ tự 0-9, A-Z, a-z để dễ đọc.
- **Chỉ số chính (nên báo kèm):** **Sequence accuracy** (đúng cả 10 ký tự), **Character accuracy**
  (theo vị trí), **CER** (khoảng cách chỉnh sửa / độ dài chuỗi).

## 7. Môi trường và dữ liệu

- `.venv` hiện chưa cài TensorFlow, Pillow hay pandas, và `pyproject.toml` chưa khai báo
  dependency. Cần thống nhất chạy trên Colab/Kaggle hay máy local, rồi thêm `tensorflow`, `pandas`,
  `matplotlib`, `scikit-learn` vào `pyproject.toml` và README trong cùng thay đổi.
- `data/`, `models/`, `outputs/` đang bị `.gitignore`, nên thành viên khác phải tự chép ảnh vào
  `data/raw/images` rồi chạy `python scripts/build_manifest.py`. Cần ghi điều này vào README.

## 8. Kỳ vọng và các bước nếu kết quả chưa tốt

- Với dữ liệu kiểu này, model hướng A thường đạt character accuracy trên 95% và sequence accuracy
  khoảng 70–90%. Lỗi còn lại chủ yếu là các cặp `0/O`, `1/l/I`. Đây là ước lượng, cần train thật
  để xác nhận.
- Nếu val accuracy vẫn thấp sau khoảng 10 epoch, kiểm tra theo thứ tự:
  1. In shape sau Permute/Reshape.
  2. Tự giải mã một batch target xem có khớp label không.
  3. Thử overfit 100 ảnh: phải đạt gần 100%, nếu không thì pipeline đang có lỗi.
  4. Giảm learning rate xuống `5e-4`.
- Nếu model overfit (train cao, val thấp): tăng Dropout và augmentation.
