# Deep Learning Final Project

Khung dự án ban đầu cho bài tập cuối kỳ Deep Learning.

## Cấu trúc thư mục

```text
.
├── configs/          # Cấu hình thí nghiệm và siêu tham số
├── data/             # Dữ liệu, không commit dữ liệu lớn hoặc dữ liệu bí mật
│   ├── external/     # Dữ liệu từ nguồn bên ngoài
│   ├── interim/      # Dữ liệu trung gian
│   ├── processed/    # Dữ liệu đã tiền xử lý
│   └── raw/          # Dữ liệu gốc
├── docs/             # Tài liệu dự án
├── logs/             # Log chạy cục bộ
├── models/           # Model/artifact được lưu cục bộ
├── notebook/         # Jupyter notebooks
├── outputs/          # Kết quả chạy, biểu đồ và báo cáo sinh ra
├── scripts/          # Các script chạy từ dòng lệnh
├── src/              # Mã nguồn chính
└── tests/            # Kiểm thử
```

## Môi trường Python

Yêu cầu Python 3.11 trở lên. Tạo virtual environment tại thư mục `.venv`:

```powershell
uv venv .venv --python 3.12
.\.venv\Scripts\Activate.ps1
```

Nếu không dùng `uv`, có thể dùng Python tích hợp sẵn:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Sau khi nhóm chốt framework và dependency, cập nhật `pyproject.toml` rồi cài bằng:

```powershell
python -m pip install -e ".[dev]"
```

## Kiểm tra nhanh

```powershell
python -m compileall src tests
python -m pytest
```

Không commit `.venv`, dữ liệu cục bộ, model checkpoint hoặc output sinh ra. Xem
`.gitignore` để biết các quy tắc hiện tại.
