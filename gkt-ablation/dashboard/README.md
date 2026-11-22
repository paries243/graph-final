# Dashboard theo dõi tri thức

Chọn một học sinh trong tập test ASSISTments 2017 để xem lịch sử làm bài, xác suất dự đoán và trạng thái
tri thức ước lượng tại từng bước. Chạy offline, không cần tài khoản WandB.

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

Nếu `dashboard/bundle/models/` còn trống, người có quyền truy cập project WandB chạy một lần:

```bash
export WANDB_API_KEY=...
python dashboard/export_bundle.py models
```

Lệnh này chỉ đọc từ WandB, kiểm tra dữ liệu test của bundle có khớp artifact không, rồi lưu weight fold 0
của 7 biến thể: `trans`, `dkt`, `dense`, `perm`, `zero`, `dropstrong25`, `no_gru` (khoảng 4,3 MB).

## Cách đọc

- **P** là xác suất mô hình dự đoán học sinh làm đúng một câu của concept đó ở lượt kế tiếp, không phải mức thành thạo.
- **Mức chung** là tỉ lệ đúng của concept trên các fold train của model.
- **Đoạn:** lịch sử dài được cắt thành các đoạn tối đa 200 lượt. Mô hình reset trạng thái ở đầu mỗi đoạn, đúng như lúc đánh giá.
- **Trạng thái ô:** đã làm trong đoạn này, đã làm ở đoạn trước (mô hình không còn thấy), chưa làm tính đến bước đang xem (suy luận), hoặc không có dữ liệu train.
- Bước đầu của mỗi đoạn chưa có dự đoán được chấm, nên không tính vào AUC.
