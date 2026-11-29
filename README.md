# Knowledge Tracing trên ASSISTments

## Tổng quan bài toán

Từ lịch sử làm bài, nhóm dự đoán xác suất học sinh trả lời đúng ở lượt tiếp theo và theo dõi sự thay đổi trạng thái kiến thức theo từng khái niệm.

- **Cấp độ 1 — ASSIST2017:** so sánh GKT với mô hình đối chứng DKT; thay đổi cấu trúc đồ thị để đo ảnh hưởng đến kết quả dự đoán.
- **Cấp độ 2 — ASSIST2009 và ASSIST2017:** dùng DKT và GRKT để phân tích quỹ đạo kiến thức của từng học sinh theo thời gian.

## Cách chạy

| Bạn muốn làm gì? | Mở ở đâu? | Cần chuẩn bị |
|---|---|---|
| **Xem demo: 5 ca dự đoán tốt và 5 ca dự đoán xấu** | [Dashboard ASSIST2017](src/dashboard/) | Dùng dữ liệu và checkpoint đi kèm. Không cần GPU hay tài khoản W&B. |
| Tái tạo bảng so sánh GKT, DKT và ablation đồ thị | [Molab](notebook/level1/GKT_grid_analysis.py) · [Colab/Jupyter](notebook/level1/GKT_grid_analysis.ipynb) | Không cần GPU. Dùng dữ liệu dự đoán đã lưu trên máy hoặc tài khoản có quyền đọc `23c11046-hcmus/gkt-ablation` trên W&B. |
| Xem quỹ đạo kiến thức bằng DKT hoặc GRKT | Molab: [DKT](notebook/level2/DKT.py) · [GRKT](notebook/level2/GRKT.py). Colab/Jupyter: [DKT](notebook/level2/DKT.ipynb) · [GRKT](notebook/level2/GRKT.ipynb) | Chọn bộ dữ liệu và GPU. Để dùng kết quả đã huấn luyện, chọn `Load` trong project W&B `kt-level2`: DKT `v0`, GRKT `v2`. |
| Huấn luyện lại lưới thực nghiệm trên ASSIST2017 | [Molab](notebook/level1/run_grid_molab.py) · [Colab](notebook/level1/run_grid_colab.ipynb) | GPU, `GH_TOKEN` để đọc repo riêng và `WANDB_API_KEY` có quyền ghi vào project đích. Xem [cấu hình seed](src/configs/) và [hướng dẫn chạy lưới](src/README.md). |

### Chạy dashboard trên máy

Nếu chưa có mã nguồn, clone nhánh `main` bằng tài khoản có quyền đọc repo. Các lệnh bên dưới dành cho macOS/Linux, dùng Python 3.12:

```bash
git clone --branch main https://github.com/paries243/graph-final.git
cd graph-final
python3.12 -m venv .venv
source .venv/bin/activate
```

Nếu đã clone, mở terminal ở **thư mục gốc** (nơi chứa `notebook/` và `src/`) và kích hoạt môi trường Python. Từ đây, chạy:

```bash
python -m pip install -r src/dashboard/requirements.txt
python -m streamlit run src/dashboard/app.py
```

Mở địa chỉ Streamlit in ra. Trong **Ca trong báo cáo**, chọn **T1–T5** hoặc **X1–X5** để đối chiếu dự đoán của GKT và DKT với câu trả lời thực tế. “Tốt” và “xấu” nói về dự đoán, không phải về học sinh.

### Chạy notebook

- **Molab:** tại [Molab](https://molab.marimo.io/notebooks), chọn **Import notebook → Upload File**, tải file `.py` tương ứng trong bảng trên rồi chạy các cell. Với notebook phân tích, nếu chưa có cache, đặt `WANDB_API_KEY` trong Secrets, bật **Cho phép tải artifacts từ W&B** và nhấn **Chạy phân tích**.
- **Colab:** chọn **File → Upload notebook** và mở file `.ipynb`. Với DKT/GRKT, tải thêm [requirements-level2.txt](src/requirements-level2.txt) vào `/content` bằng bảng **Files**, rồi chạy `%pip install -r /content/requirements-level2.txt` trong một cell. Việc mở `.ipynb` không tự chép repo vào `/content`.
- **Jupyter tại máy:** chọn **một** trong hai cách dưới đây, chạy từ thư mục gốc. Trên máy không có CUDA, chọn phân tích GKT để xem kết quả đã lưu mà không cần huấn luyện.

```bash
# Phân tích trên CPU từ các dự đoán đã lưu
python -m pip install jupyterlab numpy pandas matplotlib scikit-learn pyarrow wandb
python -m jupyterlab notebook/level1/GKT_grid_analysis.ipynb
```

```bash
# Hoặc mở DKT.ipynb / GRKT.ipynb trong thư mục level2
python -m pip install jupyterlab -r src/requirements-level2.txt
python -m jupyterlab notebook/level2/
```

Với notebook DKT/GRKT, dữ liệu và kết quả nằm trong thư mục làm việc (`~/kt-workspace` khi chạy tại máy). Muốn dùng ổ đĩa khác, đặt `KT_WORKSPACE` thành đường dẫn tuyệt đối trước khi mở notebook. Notebook phân tích GKT ghi bảng vào `outputs/level1_grid/` bên dưới thư mục làm việc của kernel.

**Dùng checkpoint hay huấn luyện mới?** Với DKT/GRKT, chọn `assist2009` hoặc `assist2017` trước. Để dùng checkpoint, giữ các cờ thực nghiệm tắt, chọn `Load`, đặt `kt_wandb_submit = True` để tải một lần rồi tắt lại. Sau đó bật các cờ `run_data_pipeline`, `run_evaluation`, `run_analysis` của mô hình; giữ `run_training` tắt. Nếu muốn huấn luyện mới, bật `run_data_pipeline` và `run_training` trên máy có GPU CUDA.

**Chạy lưới GKT/DKT:** đặt Secrets như trong bảng, chọn W&B entity/project đích và file seed. Trên Molab bấm **GPU check** → **Clone/update repo + install** → **Run my shard of the grid**. Trên Colab bật `ENABLE_SETUP` trước, sau đó `ENABLE_RUN` khi sẵn sàng huấn luyện. Trong hai notebook, đường dẫn cấu hình là `configs/grid.yaml` vì runner chạy từ `src/`; nếu gọi CLI từ gốc repo, dùng `--grid src/configs/grid.yaml`.
