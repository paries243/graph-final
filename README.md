# Knowledge Tracing trên ASSISTments

## Tổng quan bài toán

Từ lịch sử làm bài, mô hình dự đoán xác suất học sinh trả lời đúng ở lượt tiếp theo. Trên ASSIST2017, nhóm so sánh GKT với DKT và kiểm tra tác động của các thay đổi trên đồ thị. Trên ASSIST2009 và ASSIST2017, nhóm dùng GRKT và DKT để theo dõi trạng thái tri thức theo từng khái niệm.

## Cách chạy các file

Trên [Molab](https://molab.marimo.io/notebooks), chọn **Import notebook → Upload File** và tải file **`.py`** từ [`notebook/`](notebook/). Trên **Colab/Jupyter**, mở bản **`.ipynb`** tương ứng. [`src/`](src/) chứa mã Python, cấu hình, dashboard, checkpoint và kiểm thử. Các lệnh bên dưới chạy từ thư mục gốc của repo.

### Lưới GKT/DKT trên ASSIST2017

- **Colab:** mở [run_grid_colab.ipynb](notebook/level1/run_grid_colab.ipynb) từ nhánh `main`, chọn GPU. Điền `WANDB_ENTITY` và `WANDB_PROJECT` mà bạn có quyền ghi. Bật `ENABLE_SETUP` để cài, `ENABLE_CHECKS` để kiểm tra GPU, rồi `ENABLE_RUN` để huấn luyện; `ENABLE_REPORT` để xuất kết quả. Mặc định các cờ đều tắt: **Run all** không tự chạy grid.
- **Molab:** nhập [run_grid_molab.py](notebook/level1/run_grid_molab.py), chọn GPU rồi nhấn **GPU check (nvidia-smi)**. Bước này không cần Secrets. Chỉ bấm **Clone/update repo + install** khi đã cấp quyền đọc repo; nút chạy grid sẽ bắt đầu huấn luyện.
- Cấp `GH_TOKEN` quyền **Contents: read** trên repo riêng và đặt `WANDB_API_KEY` trong Secrets của nền tảng. Dữ liệu gốc là `23c11046-hcmus/gkt-ablation/assist2017-raw:v0`. Hai notebook phải chọn cùng W&B entity, project đích và cấu hình seed nếu chia grid chạy song song. Chạy lần lượt `grid.yaml`, `grid-seed123.yaml`, `grid-seed2026.yaml` trong [`src/configs/`](src/configs/) để tái lập ba seed. Xem [hướng dẫn CLI](src/README.md) nếu không dùng notebook.

**Chỉ phân tích các lượt chạy đã lưu:** không cần GPU. Molab: nhập [GKT_grid_analysis.py](notebook/level1/GKT_grid_analysis.py); nếu chưa có cache, thêm `WANDB_API_KEY` có quyền đọc `23c11046-hcmus/gkt-ablation`, bật **Cho phép tải artifacts từ W&B** rồi nhấn **Chạy phân tích**. Colab/Jupyter: mở [GKT_grid_analysis.ipynb](notebook/level1/GKT_grid_analysis.ipynb). Để chạy tại máy:

```bash
python -m pip install -e ./src jupyterlab
wandb login
jupyter lab notebook/level1/GKT_grid_analysis.ipynb
```

### DKT và GRKT trên ASSIST2009 hoặc ASSIST2017

- **Molab:** nhập [DKT.py](notebook/level2/DKT.py) hoặc [GRKT.py](notebook/level2/GRKT.py). Giữ các cờ thực nghiệm tắt khi mở lần đầu; chọn GPU trước khi huấn luyện.
- **Colab:** mở [DKT.ipynb](notebook/level2/DKT.ipynb) hoặc [GRKT.ipynb](notebook/level2/GRKT.ipynb). Sau khi clone repo vào `/content/graph-final`, cài phụ thuộc bằng `%pip install -r /content/graph-final/src/requirements-level2.txt`. Nếu được yêu cầu, khởi động lại kernel trước khi chạy các cell.
- **Jupyter tại máy:**

```bash
python -m pip install -r src/requirements-level2.txt jupyterlab
jupyter lab notebook/level2/
```

- **Huấn luyện mới:** chọn `assist2009` hoặc `assist2017` tại `dkt_dataset` / `grkt_dataset`. Bật các cờ có tiền tố tương ứng: `run_data_pipeline`, `run_training`, `run_evaluation`, `run_analysis`. Chạy DKT trước GRKT nếu cần đối chiếu hai mô hình. Dùng cùng `KT_WORKSPACE` nếu hai notebook chạy trên cùng máy; giữa hai phiên cloud riêng, dùng bundle W&B để chuyển kết quả.
- **Đánh giá từ checkpoint:** đặt `WANDB_API_KEY` trong Secrets, chọn `Load` và bundle đúng bộ dữ liệu: DKT `v0`, GRKT `v2` trong project `kt-level2`. Khi các cờ thực nghiệm còn tắt, chạy `kt_wandb_submit = True` một lần để tải bundle rồi tắt lại. Sau đó bật data pipeline, evaluation và analysis; giữ training tắt. Phần đối chiếu của GRKT cũng cần quyền đọc bundle DKT `v0` cùng bộ dữ liệu. Không dùng `Save` vào project gốc.

### Dashboard demo — không cần GPU hoặc W&B

```bash
python -m pip install -r src/dashboard/requirements.txt
python -m streamlit run src/dashboard/app.py
```

Mở địa chỉ Streamlit in ra. Trong **Ca trong báo cáo**, chọn **T1–T5** hoặc **X1–X5** để xem đúng lượt làm bài, lịch sử và xác suất trước khi học sinh trả lời. Nhấn `Ctrl+C` để dừng.
