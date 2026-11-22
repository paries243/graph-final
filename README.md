# Knowledge Tracing trên ASSISTments

## Tổng quan bài toán

Từ chuỗi bài tập một học sinh đã làm và các câu trả lời đúng/sai, nhóm dự đoán **xác suất học sinh trả lời đúng ở lượt tiếp theo**. Trên ASSIST2017, nhóm so sánh GKT với DKT và thay đổi cấu trúc đồ thị để kiểm tra vai trò của quan hệ giữa các khái niệm. Trên ASSIST2009 và ASSIST2017, nhóm dùng GRKT và DKT để theo dõi mức độ nắm vững từng khái niệm theo thời gian.

## Cách chạy các file

Lấy mã nguồn và tạo môi trường Python (macOS/Linux). Các khối lệnh bên dưới bắt đầu từ thư mục `graph-final/` sau khi kích hoạt môi trường này.

```bash
git clone https://github.com/paries243/graph-final.git
cd graph-final
python -m venv .venv
. .venv/bin/activate
```

### 1. Mở dashboard demo

```bash
python -m pip install -r gkt-ablation/dashboard/requirements.txt
python -m streamlit run gkt-ablation/dashboard/app.py
```

Mở địa chỉ Streamlit in ra và chọn **Ca trong báo cáo** → **T1–T5** hoặc **X1–X5**. Dashboard dùng checkpoint và dữ liệu có sẵn, không cần GPU hay tài khoản W&B. Nhấn `Ctrl+C` để dừng.

### 2. Chạy lưới GKT/DKT trên ASSIST2017

Để **huấn luyện**, mở [run_grid_colab.ipynb](gkt-ablation/notebooks/run_grid_colab.ipynb) trong Colab hoặc [run_grid_molab.py](gkt-ablation/notebooks/run_grid_molab.py) trong Molab. Chọn GPU, thêm `WANDB_API_KEY` và `GH_TOKEN` (quyền đọc repo) vào Secrets, chọn raw artifact và chạy các cell. Xem [lệnh chạy lưới theo fold và seed](gkt-ablation/README.md#chạy) nếu dùng CLI. Cấu hình seed 42 nằm ở [grid.yaml](gkt-ablation/configs/grid.yaml); với [seed 123](notebooks/level1/grid-seed123.yaml) và [seed 2026](notebooks/level1/grid-seed2026.yaml), dùng `--variants trans,dkt,zero`.

Để **tính lại chỉ số từ dự đoán đã lưu**, không cần huấn luyện. Dùng tài khoản có quyền đọc W&B `23c11046-hcmus/gkt-ablation`:

```bash
python -m pip install -e ./gkt-ablation jupyterlab
wandb login
jupyter lab notebooks/level1/GKT_grid_analysis.ipynb
```

Chọn kernel của môi trường vừa cài và **Run All**. Notebook ghi các bảng CSV và biểu đồ hiệu chỉnh vào `outputs/level1_grid/`.

### 3. Chạy DKT và GRKT trên ASSIST2009 hoặc ASSIST2017

Dùng [DKT.ipynb](notebooks/level2/DKT.ipynb) và [GRKT.ipynb](notebooks/level2/GRKT.ipynb). Có thể mở bản sao trực tiếp trên Molab: [DKT](https://molab.marimo.io/notebooks/nb_R3Nw9UQyiZg7sKDb5cdK9z), [GRKT](https://molab.marimo.io/notebooks/nb_3Mgfm6FTzGBHc5PKLpPRiz), [phân tích quỹ đạo GRKT](https://molab.marimo.io/notebooks/nb_iuNoF3eEg7U4hWkM14Awz4). Các thư viện cần dùng nằm trong [notebooks/requirements.txt](notebooks/requirements.txt).

- **Huấn luyện mới:** chọn GPU; đặt `dkt_dataset` hoặc `grkt_dataset` thành `assist2009` hay `assist2017`. Bật các cờ `run_data_pipeline`, `run_training`, `run_evaluation`, `run_analysis` với tiền tố `dkt_` hoặc `grkt_`. Chạy DKT trước, rồi GRKT. Giữ `kt_wandb_submit=False` và `grkt_wandb_run_backup=False` nếu không muốn ghi lên W&B.
- **Chỉ đánh giá từ checkpoint:** thêm `WANDB_API_KEY` có quyền đọc project `kt-level2` vào Secrets. Tắt các cờ chạy, chọn `kt_wandb_action="Load"`, đặt `kt_wandb_dataset` trùng bộ dữ liệu đang chọn và `kt_wandb_version` là `v0` cho DKT hoặc `v2` cho GRKT. Bật `kt_wandb_submit` một lần để tải, rồi tắt lại. Bật data pipeline, evaluation và analysis; giữ training tắt.
