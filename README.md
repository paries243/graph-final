# Knowledge Tracing trên ASSISTments

## Tổng quan bài toán

Từ lịch sử làm bài, nhóm dự đoán xác suất học sinh trả lời đúng ở lượt tiếp theo và theo dõi sự thay đổi trạng thái kiến thức theo từng khái niệm.

- **Cấp độ 1 — ASSIST2017:** so sánh GKT với mô hình đối chứng DKT; thay đổi cấu trúc đồ thị để đo ảnh hưởng đến kết quả dự đoán.
- **Cấp độ 2 — ASSIST2009 và ASSIST2017:** dùng DKT và GRKT để phân tích quỹ đạo kiến thức của từng học sinh theo thời gian.

## Cách chạy

| Bạn muốn làm gì? | Mở ở đâu? | Cần chuẩn bị |
|---|---|---|
| **Xem demo: 5 ca dự đoán tốt và 5 ca dự đoán xấu** | [Dashboard ASSIST2017](src/dashboard/) | Chạy hai lệnh bên dưới. Không cần GPU hay tài khoản W&B. |
| Tái tạo bảng so sánh GKT, DKT và ablation đồ thị | [Molab](notebook/level1/GKT_grid_analysis.py) · [Colab/Jupyter](notebook/level1/GKT_grid_analysis.ipynb) | Không cần GPU. Dùng dữ liệu dự đoán đã lưu trên máy hoặc tài khoản có quyền đọc `23c11046-hcmus/gkt-ablation` trên W&B. |
| Xem quỹ đạo kiến thức bằng DKT hoặc GRKT | Molab: [DKT](notebook/level2/DKT.py) · [GRKT](notebook/level2/GRKT.py). Colab/Jupyter: [DKT](notebook/level2/DKT.ipynb) · [GRKT](notebook/level2/GRKT.ipynb) | Chọn bộ dữ liệu và GPU. Để dùng kết quả đã huấn luyện, chọn `Load` trong project W&B `kt-level2`: DKT `v0`, GRKT `v2`. |
| Huấn luyện lại lưới thực nghiệm trên ASSIST2017 | [Molab](notebook/level1/run_grid_molab.py) · [Colab](notebook/level1/run_grid_colab.ipynb) | GPU, `GH_TOKEN` để đọc repo riêng và `WANDB_API_KEY` có quyền ghi vào project đích. Xem [cấu hình seed](src/configs/) và [hướng dẫn chạy lưới](src/README.md). |

**Chạy demo** từ thư mục gốc của repo:

```bash
python -m pip install -r src/dashboard/requirements.txt
python -m streamlit run src/dashboard/app.py
```

Mở địa chỉ Streamlit in ra. Trong **Ca trong báo cáo**, chọn **T1–T5** hoặc **X1–X5** để đối chiếu dự đoán của GKT và DKT với câu trả lời thực tế. “Tốt” và “xấu” nói về dự đoán, không phải về học sinh.

**Chạy notebook:** trên [Molab](https://molab.marimo.io/notebooks), chọn **Import notebook → Upload File** và tải bản `.py`. Trên Colab/Jupyter, mở bản `.ipynb`; với DKT/GRKT, cài các gói trong [requirements-level2.txt](src/requirements-level2.txt) trước khi chạy.
