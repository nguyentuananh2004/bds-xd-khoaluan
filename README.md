# BDS-XD Forecast — Hệ thống Dự báo Xu hướng Cổ phiếu Bất động sản & Xây dựng (5 Phiên)

Sản phẩm khóa luận tốt nghiệp tích hợp mô hình học máy **`RandomForestClassifier (D4 – Rolling 7, 25 đặc trưng)`** và bộ phân loại tin tức **`Supervised NLP (PyVi Word+Char TF-IDF & Đặc trưng tài chính)`** trên nền **FastAPI + SQLite + TradingView Lightweight Charts**.

---

## 1. Cấu trúc thư mục
```text
San_pham/
├── app/
│   ├── main.py                  # Entry point FastAPI + phục vụ giao diện SPA
│   ├── config.py                # Cấu hình đường dẫn, 15 mã BĐS-XD, cờ AUTO_SYNC_ENABLED
│   ├── database.py              # Kết nối SQLite & schema 8 bảng
│   ├── schemas.py               # Pydantic schemas
│   ├── routers/                 # dashboard, stocks, news, backtest, sync
│   └── services/                # feature_pipeline, ml_service, nlp_service, dnse_sync_service, scheduler
├── frontend/                    # Giao diện Web 4 tab (HTML/CSS/JS + Lightweight Charts + Chart.js)
├── models/                      # rf_d4_full.joblib, rf_d4_metadata.json, nlp_whatif_bundle.joblib
├── data/                        # bds_forecast.db (SQLite)
├── scripts/
│   ├── init_db.py               # Khởi tạo & nạp dữ liệu sạch vào SQLite
│   ├── train_and_integrate_models.py  # Huấn luyện & xuất toàn bộ model artifacts
│   └── verify_web_vs_python.py  # Kiểm thử đối chiếu Web API vs Python gốc (Bước 4)
├── start_app.bat                # Khởi chạy 1 chạm (tự bật AUTO_SYNC_ENABLED=true)
└── requirements.txt
```

---

## 2. Hướng dẫn chạy sản phẩm

### Cách 1: Chạy 1 chạm (Khuyên dùng)
Nhấn đúp tệp **`start_app.bat`** trong `D:\Khoá luận tốt nghiệp\San_pham\`. Script sẽ tự động bật chế độ tự đồng bộ giá DNSE (`AUTO_SYNC_ENABLED=true`), mở trình duyệt tới **`http://127.0.0.1:8000`** và khởi chạy máy chủ FastAPI.

### Cách 2: Chạy qua dòng lệnh PowerShell
```powershell
cd "D:\Khoá luận tốt nghiệp\San_pham"
$env:AUTO_SYNC_ENABLED = "true"
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
- Giao diện Web: http://127.0.0.1:8000
- Tài liệu API Swagger: http://127.0.0.1:8000/docs

### Cấu hình đồng bộ tự động DNSE (`AUTO_SYNC_ENABLED`)
- Mặc định trong `config.py` là `false` nếu chạy trực tiếp không qua `start_app.bat`.
- Khi đặt `AUTO_SYNC_ENABLED=true`, hệ thống sẽ tự kiểm tra kéo dữ liệu OHLCV 15 mã + VNINDEX từ DNSE Chart API ngay khi khởi động (nếu phiên mới nhất cũ hơn ngày hiện tại) và tự đồng bộ định kỳ sau giờ đóng cửa (`15:35` các ngày Thứ 2–Thứ 6). Nếu chạy offline, hệ thống tự giữ nguyên dữ liệu SQLite hiện có mà không gây lỗi.

---

## 3. Kết quả Kiểm thử Đối chiếu Web vs Python (`scripts/verify_web_vs_python.py`)

Chạy kiểm thử độc lập toàn bộ 5 nhóm:
```powershell
python "D:\Khoá luận tốt nghiệp\San_pham\scripts\verify_web_vs_python.py"
```

| Nhóm kiểm tra | Phạm vi đối chiếu | Kết quả thực tế |
|---|---|---|
| 1. Toàn vẹn 25 đặc trưng `D4` | 6.615 dòng SQLite vs CSV gốc | `PASS` · `max_abs_diff = 5.33e-15` |
| 2. Dự báo trực tiếp (`POST /api/predict/direct`) | 150 mẫu (10/mã × 15 mã) Web vs Python | `PASS` · `max_prob_diff = 5.00e-07`, khớp nhãn **100%** |
| 3. Dự báo OOS 3-Fold Walk-Forward | 3.090 dòng DB & 150 dòng API vs Python | `PASS` · `Acc 61,07% / AUC 0,6367 / F1 0,5497 / Log-Loss 0,6736` |
| 4. Mô phỏng đầu tư 43 chu kỳ (phí 0,45%) | Web `/api/backtest/simulation` vs Phần 6 CSV | `PASS` · Sai số **`0,00%`** (`+15,58%`, `+12,45%`, `-4,54%`, `-25,70%`) |
| 5. Biên API, lỗi 404/422 & What-if NLP | Tĩnh 200, mã lỗi 404, rỗng 422, PyVi TF-IDF | `PASS` · Toàn bộ ổn định |

---

## 4. Đưa lên mạng Miễn phí 24/7 qua Render.com (Không cần thẻ tín dụng)

Sản phẩm đã được tối ưu siêu nhẹ (loại bỏ `PyTorch`, sử dụng `PyVi + scikit-learn`) và đóng gói sẵn **`render.yaml`** + **`requirements.txt`**:
1. Đẩy thư mục `San_pham\` lên một kho lưu trữ **GitHub** (Public hoặc Private đều được).
2. Đăng nhập **https://render.com** bằng tài khoản GitHub → bấm **New +** → chọn **Blueprint** (hoặc **Web Service**) → chọn repo GitHub vừa tạo (Render tự nhận cấu hình từ `render.yaml`, Plan **Free**).
3. Bấm **Deploy** và chờ ~2 phút: hệ thống tự chạy tại link công khai **`https://bds-xd-forecast.onrender.com`**!
