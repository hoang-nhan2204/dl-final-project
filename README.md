# CAPTCHA image-to-sequence bằng PyTorch

Task 3: ảnh → CNN residual encoder → LSTM decoder + additive attention → chuỗi 10 ký tự.
Pipeline nằm trong các module `.py`, không cần notebook. Đã hoàn tất full training lần đầu;
**test set chưa được sử dụng**.
Xem [phương pháp](docs/methodology.md), [quy tắc dự án](AGENTS.md) và [dữ liệu](data/README.md).

## Cài đặt

Python >=3.11. Môi trường CPU đã kiểm chứng dùng Python 3.11, PyTorch 2.15.0+cpu.

```bash
uv venv .venv --python 3.11
uv pip sync --python .venv/bin/python requirements-cpu.lock
uv pip install --python .venv/bin/python --no-deps -e .
source .venv/bin/activate
```

PowerShell: thay dòng activate bằng `.\.venv\Scripts\Activate.ps1`.
Nếu dùng pip, tạo venv rồi `python -m pip install -r requirements-cpu.lock` và
`python -m pip install --no-deps -e .`. Lock gồm cả pytest và dependency gián tiếp của CPU.
Với CUDA, cài wheel PyTorch phù hợp driver trước rồi `python -m pip install -e ".[dev]"`;
không dùng CPU lock để thay môi trường CUDA. Không cần TensorFlow, torchvision hoặc pretrained weights.

## Dữ liệu và manifest

Đặt dataset local `archive.zip` ở root (chưa có nguồn tải/license được xác nhận), hoặc đổi
`data.source` trong config sang thư mục ảnh. Không giải nén bắt buộc, không sửa raw data.

```bash
captcha-prepare --source archive.zip --output data/manifests/captcha.csv --seed 42
```

Lệnh kiểm tra mọi ảnh/nhãn, từ chối ảnh trùng nội dung, tạo split cố định 7000/1500/1500 và
checksum mỗi ảnh. Manifest có sẵn sẽ không bị ghi đè; giữ nó cùng ZIP khi chia sẻ thí nghiệm.
Label là string từ tên file, giữ số 0 đầu và hoa/thường. ZIP/raw, manifest và run local không
được commit; source code, config và báo cáo nhỏ được version hóa.

## Chạy độc lập

Các đường dẫn trong config được resolve theo **thư mục chứa config**, không phụ thuộc cwd.
Các đường dẫn CLI như `--run-dir`, `--output` tính theo cwd. Có thể dùng
`python -m captcha_ocr.data`, `.train`, `.evaluate` thay console command tương ứng.

Smoke end-to-end trên 8 train + 8 validation, một epoch:

```bash
captcha-train --config configs/attention.json --epochs 1 \
  --train-limit 8 --val-limit 8 --device cpu --run-dir runs/my-smoke
```

Diagnostic trên đúng 32 ảnh **train**, không đọc ảnh validation/test:

```bash
captcha-train --config configs/attention.json --overfit 32 \
  --device cpu --run-dir runs/my-overfit32
captcha-evaluate --checkpoint runs/my-overfit32/best.pt --split train \
  --output runs/my-overfit32-recheck --device cpu
```

Diagnostic chọn theo reconstruction loss trên cùng 32 ảnh, được ghi `train_diagnostic`, không
phải validation độc lập. CLI chặn dùng checkpoint diagnostic để báo kết quả validation/test.
Đây là công cụ kiểm tra, không phải điều kiện cứng hay bằng chứng tổng quát hóa.

Full training với nguyên cấu hình đã chốt (không tuning):

```bash
captcha-train --config configs/attention.json --device auto
```

Nếu bỏ `--run-dir`, chương trình tự tạo tên riêng trong `run_root`. Khi chủ động đặt tên,
chọn thư mục chưa tồn tại; lệnh train/evaluate từ chối ghi đè artifact. `best.pt` trong chính
run đang chạy chỉ được cập nhật khi **validation teacher-forced loss giảm**. Exact-match là
metric đánh giá chính; train không tải ảnh test. Hiện chưa hỗ trợ resume/`last.pt`.

Đánh giá checkpoint thường sau khi chốt cấu hình và full training:

```bash
captcha-evaluate --checkpoint runs/<run-id>/best.pt --split test \
  --output runs/<run-id>-test --device auto
```

Inference độc lập không cần nhãn, tên file không cần chứa label:

```bash
captcha-evaluate --checkpoint runs/<run-id>/best.pt --images /path/to/image.jpg \
  --output runs/my-prediction --device cpu
```

Có thể dùng `--source` và `--manifest` khi chuyển dataset sang máy khác. Mỗi run lưu config,
selection sample IDs, environment, train.log, history.csv, best.pt, metrics.json và predictions.csv.
Metrics chi tiết từng epoch lưu trong `metrics_by_epoch.jsonl`; biểu đồ ở `loss_curves.png` và
`ocr_curves.png`, được sinh khi run kết thúc.
Evaluation lưu metrics/predictions trong thư mục mới. Không load checkpoint không rõ nguồn gốc.

## Kiến trúc và metrics

CNN ba residual blocks giữ 40 vị trí ngang với input RGB 48×160, lấy trung bình theo chiều cao,
ghép tọa độ ngang và projection thành memory. LSTM input-feeding dùng additive attention ở từng
bước. Config chính có khoảng 747 nghìn tham số; không BiLSTM, pretrained hay framework trainer.
Lựa chọn ưu tiên diagnostic CPU nhanh, giữ spatial features và dễ kiểm tra; không phải kiến trúc
TensorFlow cũ. Backbone/preprocessing/hyperparameter có thể đổi theo validation.

Output có 62 lớp; SOS chỉ ở input, không EOS/PAD. Train teacher forcing, đánh giá bằng greedy
10 bước không nhận target. Báo exact-match, positional character accuracy, corpus CER, accuracy
theo vị trí; teacher-forced accuracy chỉ chẩn đoán. R²/NSE/MAE/RMSE trên character ID là phụ
theo đề, không có khoảng cách ngữ nghĩa; R² và NSE cùng công thức, không dùng Pearson r².

## Kiểm tra và tổ chức

```bash
python -m pytest -q
```

Demo cho nhóm: [notebooks/demo.ipynb](notebooks/demo.ipynb), đã lưu output và plots.
Cài phần hỗ trợ notebook sau môi trường CPU ở trên:

```bash
uv pip install --python .venv/bin/python -e ".[notebook]"
```

Mở bằng Jupyter/VS Code, chọn kernel `.venv`, rồi **Restart Kernel & Run All**. Cần dataset,
manifest và `runs/full-attention-v1/best.pt` local; notebook dùng đường dẫn dữ liệu từ config
hiện tại. Notebook giới thiệu 6 phần từ bài toán đến kết quả, thêm Ablation Study đọc artifacts.
Code cell tối đa 10 dòng, import ngay tại lần dùng đầu. Các hàm vẽ/hook chỉ đọc nằm trong `captcha_ocr.presentation`; model/data/metrics
vẫn gọi package gốc. Phần Training chỉ giải thích teacher forcing và đọc curves đã lưu, không
chạy optimizer; Results tính lại trên validation, không dùng test hoặc ghi artifact cũ.
Confidence là token softmax chưa calibrated. Không dùng notebook làm entry point huấn luyện.

```text
src/captcha_ocr/    pipeline OCR, ablations và helpers trình bày/báo cáo
configs/           attention.json và 4 cấu hình ablation
notebooks/         demo trực quan gọi package
tests/             dữ liệu, causal decode, attention, metrics, checkpoint, CLI
data/              mô tả nguồn và manifest local
runs/              artifact local, không ghi đè run cũ
docs/              phương pháp và bộ kết quả nhỏ được version hóa
```

Legacy TensorFlow, script manifest cũ và placeholder đã được loại bỏ sau khi xác nhận nguyên
bản có trong Git commit `788cc2a32e0caa01f4fadd03b635ac186a291016`. Có thể đọc bằng
`git show <commit>:<path>`; không cần giữ compatibility với notebook. Chỉ commit mã/tài liệu;
dataset, checkpoint, run local và build outputs được ignore. Nguồn/license, kiểm chứng nhãn và
khả năng tổng quát vẫn là các hạn chế còn mở.

## Kiểm chứng ban đầu

Môi trường CPU: Python 3.11.15, PyTorch 2.15.0+cpu, NumPy 2.4.6, Pillow 12.3.0; dependency
cụ thể trong `requirements-cpu.lock`. Bộ tests ban đầu: 28 passed, kiểm tra dữ liệu/split,
causal decoding, attention/gradient, metrics, checkpoint và CLI không cần nhãn.

- Smoke `runs/smoke-pytorch-v1`: cấu hình chính 746.622 tham số, một epoch trên 8 train + 8 val;
  validation CE 4,125444, exact-match 0%, CER 1. Chỉ kiểm tra pipeline, không đánh giá chất lượng.
- Overfit `runs/overfit32-pytorch-v1`: 32 mẫu đầu trong train manifest, seed 42, config diagnostic
  334.462 tham số; checkpoint epoch 61, CE 0,190583, exact-match 32/32, char accuracy 100%, CER 0.
  CLI load lại tại `runs/overfit32-pytorch-v1-recheck` cho cùng kết quả.
- Dịch vòng ảnh giữa 32 mẫu nhưng giữ nhãn: exact-match 0%, char accuracy 3,125%, CER 0,965625;
  lưu tại `runs/overfit32-pytorch-v1-recheck/shuffled-image-control.json`. Mô hình có phụ thuộc ảnh,
  nhưng kết quả overfit không chứng minh OCR tổng quát.

Config, history, checkpoint và predictions của các diagnostic vẫn giữ trong run artifacts local;
không ghi đè khi chạy lại. Nguồn/license dữ liệu, độ đúng của nhãn và cách giảng viên diễn giải
metrics hồi quy trên character ID vẫn chưa được xác nhận.

## Full training lần đầu: attention.json

Run local `runs/full-attention-v1`, CPU 2 threads, đủ **7.000 train / 1.500 validation**.
GPU không khả dụng (driver NVIDIA lỗi, PyTorch bản CPU). Benchmark trước run ước tính tối đa
69 phút; thực tế vòng training/evaluation khoảng **38,6 phút**. Giữ nguyên model, preprocessing,
seed và hyperparameter của `configs/attention.json`, không tuning. Scheduler giảm LR tự động
đúng protocol; early stopping ở **epoch 65**, chọn **epoch 50** theo validation CE thấp nhất.

```bash
captcha-train --config configs/attention.json --run-dir runs/full-attention-v1 --device cpu
```

Tên run này đã tồn tại; để tái chạy hãy chọn tên mới. Test set không được đánh giá.
Sau load lại best.pt, kết quả autoregressive trên validation:

| Metric | Validation (1.500 ảnh) |
|---|---:|
| Teacher-forced cross entropy | **0,012493685** |
| Exact sequence accuracy | **96,9333% (1.454/1.500)** |
| Character accuracy | **99,6867% (14.953/15.000)** |
| Corpus CER | **0,00313333** |
| MAE / RMSE trên character ID | 0,0446667 / 1,0115335 |
| R² / NSE trên character ID | 0,997222 / 0,997222 |

Metrics hồi quy chỉ bổ sung theo đề, không có ngữ nghĩa khoảng cách ký tự. Epoch 26 có exact-match
cao nhất 97,0667% nhưng không được chọn vì CE cao hơn; không đổi tiêu chí sau khi xem kết quả.

Đánh giá lại checkpoint epoch 50 trên toàn train ở eval mode: loss **0,000246307**, exact-match
**100%**, character accuracy **100%**, CER **0**; lưu tại `runs/full-attention-v1-train-eval`.
Train loss tiếp tục giảm trong khi validation CE gần như plateau từ khoảng epoch 25; cuối run
validation CE 0,0133117 và exact-match 96,6%. Có **overfitting nhẹ/khoảng cách tổng quát hóa**,
không thấy underfitting rõ. Dao động sớm tăng cả train và validation loss chưa đủ xác định nguyên
nhân; không quy mọi dao động cho overfitting. Chưa thể suy rộng kết quả này sang test hoặc CAPTCHA
khác generator; nguồn/license và nhãn vẫn cần xác nhận.

Artifact trong `runs/full-attention-v1/`:

- `best.pt`, `config.json`, `environment.json`, `train.log`.
- `history.csv`: đủ 65 epoch, train/validation loss, autoregressive OCR metrics và LR.
- `metrics_by_epoch.jsonl`: metrics chi tiết từng epoch trên toàn validation.
- `metrics.json`, `predictions.csv`: kết quả checkpoint được chọn, không phải epoch cuối.
- `loss_curves.png`, `loss_curves_log.png`, `ocr_curves.png`: biểu đồ toàn bộ run.
- `analysis.json`: so sánh train/validation, điểm dừng và diễn giải kết quả.

Đã kiểm tra cấu hình và checksum ZIP giữ nguyên, đủ 65 bản ghi epoch, best checkpoint đúng
minimum validation loss, links tài liệu hợp lệ; **28 tests passed** sau bổ sung logging/plotting.

Bộ kết quả gọn được lưu trong [docs/results/full-attention-v1](docs/results/full-attention-v1):
metrics train/validation, history, loss/OCR curves và run summary (cấu hình, checksum, môi trường).
Bộ này không chứa checkpoint, đường dẫn cá nhân hoặc dữ liệu ảnh. Toàn bộ run và weights vẫn
ở local dưới `runs/`, được ignore; người clone repo cần dataset riêng để chạy lại.

## Ablation study

Notebook thực hành train/eval: [notebooks/ablation_training.ipynb](notebooks/ablation_training.ipynb).
Mặc định `MODE = "smoke"` chạy 1 epoch trên 64 train / 64 validation mỗi biến thể; đổi thành
`"full"` để dùng nguyên config và toàn bộ train/validation. Mỗi lần Run All tạo run-dir mới,
load lại best checkpoint, re-evaluate và lưu metrics/predictions riêng; không dùng test set.

Bốn biến thể nằm trong [`ablations.py`](src/captcha_ocr/ablations.py); model gốc trong
`model.py` được giữ nguyên. Xem định nghĩa và giới hạn phép so sánh ở
[methodology, mục 7](docs/methodology.md#7-ablation-study-thiết-kế-đối-chứng).
Cùng seed 42, split 7.000/1.500, preprocessing, optimizer, scheduler và early stopping;
chỉ thay `model.variant` trong config. Không dùng test, không khởi tạo từ checkpoint đã train.

Chạy từng experiment từ root (chọn run-dir mới khi reproduce):

```bash
python -m captcha_ocr.train --config configs/ablation_no_attention.json --run-dir runs/ablation-no_attention-v1 --device cpu
python -m captcha_ocr.train --config configs/ablation_no_previous_token.json --run-dir runs/ablation-no_previous_token-v1 --device cpu
python -m captcha_ocr.train --config configs/ablation_no_lstm.json --run-dir runs/ablation-no_lstm-v1 --device cpu
python -m captcha_ocr.train --config configs/ablation_cnn_only.json --run-dir runs/ablation-cnn_only-v1 --device cpu
```

Mỗi run lưu `best.pt`, config, history/loss curves, OCR metrics từng epoch và predictions trên
validation sau khi load lại best. Có thể dùng CLI evaluate/inference ở trên với checkpoint
của từng biến thể; để kiểm tra lại validation, dùng `--split val` và output-dir mới.
Weights nằm local dưới `runs/`, không được đưa vào Git.

Tổng hợp artifacts đã hoàn tất (output-dir mới):

```bash
python -m captcha_ocr.ablation_report --baseline runs/full-attention-v1 \
  --experiments runs/ablation-no_attention-v1 runs/ablation-no_previous_token-v1 \
    runs/ablation-no_lstm-v1 runs/ablation-cnn_only-v1 \
  --output docs/results/ablation-study
```

Kết quả **validation 1.500 ảnh**, sau load lại checkpoint min CE:

| Model | Params | Best / stopped epoch | Val CE | Exact-match | Char acc | CER |
|---|---:|---:|---:|---:|---:|---:|
| Full model | 746,622 | 50 / 65 | 0.012494 | 96.93% | 99.69% | 0.003133 |
| No Attention | 684,798 | 72 / 87 | 0.982076 | 2.20% | 44.33% | 0.496533 |
| No Previous Token | 742,654 | 40 / 55 | 0.012624 | 96.47% | 99.64% | 0.003600 |
| No LSTM | 439,614 | 46 / 61 | 0.007177 | 97.73% | 99.77% | 0.002267 |
| CNN-only | 322,878 | 55 / 70 | 0.017982 | 95.53% | 99.53% | 0.004667 |

Báo cáo có thể xem ngay tại [comparison.csv](docs/results/ablation-study/comparison.csv),
[biểu đồ](docs/results/ablation-study/comparison.png) và section **Ablation Study** trong notebook.
[Thư mục báo cáo](docs/results/ablation-study) lưu comparison JSON/CSV cùng metrics/history của
bốn run; loss/OCR curves, metrics từng epoch, predictions và weights đầy đủ vẫn ở run local.

No Attention (global mean context) giảm mạnh chất lượng; CNN-only vẫn mạnh nhờ giữ căn chỉnh
ngang cố định. No Previous Token gần baseline; No LSTM có query theo vị trí đạt cao hơn ở seed này.
Đây là các phép thay thế khác capacity và chỉ một seed: không chứng minh ý nghĩa thống kê hay
LSTM/attention luôn cần hoặc không cần. Không dùng wall time để so sánh vì các run chạy đồng thời CPU.
**42 tests passed** và cả bốn real-data smoke đã hoàn tất trước full training; baseline/raw data giữ nguyên.

## Build package

```bash
uv build --out-dir dist
```

Lệnh tạo wheel và source distribution; `dist/`, `build/`, cache, raw data và model weights không
đưa vào Git. Package chỉ chứa `captcha_ocr`; không đóng gói dataset hoặc run artifacts.
