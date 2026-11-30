# Dashboard theo dõi tri thức

Chọn một học sinh trong tập test ASSISTments 2017 để xem lịch sử làm bài, xác suất dự đoán và trạng thái
tri thức ước lượng tại từng bước. Chạy offline, không cần tài khoản WandB.

Chạy từ thư mục gốc `graph-final/`, trong môi trường Python đã kích hoạt:

```bash
python -m pip install -r src/dashboard/requirements.txt
python -m streamlit run src/dashboard/app.py
```

Nếu `src/dashboard/bundle/models/` trống, đặt `WANDB_API_KEY` trong môi trường của tài khoản có quyền đọc project W&B rồi chạy từ cùng thư mục:

```bash
python src/dashboard/export_bundle.py models
```

Lệnh này chỉ đọc từ WandB, kiểm tra dữ liệu test của bundle có khớp artifact không, rồi lưu weight fold 0
của 7 biến thể: `trans`, `dkt`, `dense`, `perm`, `zero`, `dropstrong25`, `no_gru` (khoảng 4,3 MB).

Nếu đã đặt `GKT_BUNDLE` để dashboard đọc dữ liệu ở nơi khác, thêm `--out "$GKT_BUNDLE"` vào lệnh xuất dữ liệu hoặc checkpoint. Nên đặt biến này thành đường dẫn tuyệt đối để có thể khởi chạy từ thư mục khác.

## Demo Bảng III: 5 ca tốt và 5 ca xấu

Trong thanh bên, chọn một mã **T1–T5** hoặc **X1–X5**. Dashboard mở đúng học sinh, đoạn và lượt làm bài của Bảng III (ASSIST2017, `trans`, fold 0). Hai xác suất GKT và DKT đều là xác suất **trước khi biết câu trả lời**; lịch sử khái niệm không tính lượt đang xem.

Ví dụ: ở **T1**, GKT dự báo xác suất đúng 0,008 và học sinh thực sự trả lời sai: **mô hình đoán đúng**. Ở **X1**, xác suất cũng thấp (0,014) nhưng học sinh trả lời đúng: **mô hình đoán sai**. Đây là các ca minh họa được chọn theo sai số của `trans`, không phải bảng xếp hạng học sinh.

## Cách đọc

- **P** là xác suất mô hình dự đoán học sinh làm đúng một câu của concept đó ở lượt kế tiếp, không phải mức thành thạo.
- **Mức chung** là tỉ lệ đúng của concept trên các fold train của model.
- **Đoạn:** lịch sử dài được cắt thành các đoạn tối đa 200 lượt. Mô hình reset trạng thái ở đầu mỗi đoạn, đúng như lúc đánh giá.
- **Trạng thái ô:** đã làm trong đoạn này, đã làm ở đoạn trước (mô hình không còn thấy), chưa làm tính đến bước đang xem (suy luận), hoặc không có dữ liệu train.
- Bước đầu của mỗi đoạn chưa có dự đoán được chấm, nên không tính vào AUC.
