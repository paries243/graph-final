# gkt-ablation

Ablation study cho **Graph-based Knowledge Tracing (GKT)** trên **ASSISTments 2017**, theo đúng
giao thức đánh giá của [pykt](https://github.com/pykt-team/pykt-toolkit) (đóng băng ở commit
`ccbaf37`). Lưới thí nghiệm chạy song song trên Colab (T4) và molab, điều phối qua W&B project
`gkt-ablation`. Weight tốt nhất, dự đoán trên tập test và dữ liệu đều lưu trên W&B.

## Khác gì so với chạy pykt trực tiếp

| | pykt gốc | repo này |
|---|---|---|
| Tiền xử lý, chia fold, DKT | pykt | **gọi thẳng pykt** (không đổi một dòng) |
| GKT | lọc mask ở mỗi bước → đồng bộ GPU↔CPU 200 lần/batch | kích thước cố định, không đồng bộ; **khớp pykt tới 1e-6** (`tests/test_parity.py`) |
| Batch GKT | ép 16 | mặc định 128 (tier 0 kiểm tra 16/64/128), tự bật activation checkpointing khi không đủ VRAM |
| Đồ thị transition | dựng từ train+valid+**test** (rò rỉ) | chỉ từ các fold train; bản rò rỉ giữ lại thành biến thể `trans_leaky` |
| Ablation | không có | cờ `use_eag`, `use_gru`, `strict_update`, `direction`, đồ thị tuỳ biến |
| PAM / MHA / VAE | không có | port từ jhljx/GKT, vector hoá dạng dense |
| Dữ liệu | DataLoader CPU | toàn bộ tensor nằm trên GPU |

Giao thức giữ nguyên: Adam lr cố định, BCE trên vị trí `smasks`, AUC trên **toàn bộ** dự đoán,
cải thiện khi `auc > best + 1e-3`, dừng sau 10 epoch không cải thiện (tối đa 200), không shuffle
tập train (pykt cũng không), đánh giá model tốt nhất trên `test_sequences`.

Siêu tham số GKT lấy theo mặc định của `examples/wandb_gkt_train.py`: hidden = emb = 64,
dropout 0.5, lr 0.01. DKT theo `kt_config.json`: emb 200, dropout 0.1, lr 1e-3, batch 256.

## Lưới thí nghiệm (`configs/grid.yaml`)

| Tier | Biến thể | Ghi chú |
|---|---|---|
| 0 | `calib_b16`, `calib_b64`, `calib_b128` (fold 0) | xem batch lớn có làm lệch AUC không |
| 1 | `trans`, `dkt`, `zero` (A0 ≡ I), `perm` (A3), `dense` (A6), `strict` (C1), `strict_zero` (C1+A0) | câu hỏi cốt lõi |
| 2 | `droprand{25,50,75}[_rn]` (A1), `dropstrong25`/`dropweak25` (A2), `sym`, `dir_out`, `dir_in` (A4), `bin` (A5), `dkt_graph` (A8), `no_eag` (B1), `no_gru` (B2), `dkt_small` (B3), `trans_leaky` | |
| 3 | `pam`, `mha`, `vae`, `vae_prior` | học đồ thị (jhljx) |

Mỗi biến thể chạy 5 fold, đánh giá trên cùng một tập test. Tổng cộng 143 job (140 + 3 hiệu chỉnh). Theo chi phí ước tính, molab nhận khoảng 60%, Colab khoảng 40%.

Ghi chú:
* **B3 đảo chiều so với ghi chú ban đầu**: GKT (hidden 64) chỉ có 107k tham số, còn DKT-200 có
  khoảng 383k. Vì vậy B3 thu nhỏ DKT về cỡ GKT (`emb_size=98`, 107.7k tham số).
* `A = 0` và `A = I` là cùng một mô hình: đường chéo không bao giờ được đọc
  (`tests/test_parity.py::test_zero_graph_equals_identity_graph`).
* `dkt_graph` dùng DKT của cùng fold, lấy từ artifact `model-v1-dkt-f{k}`, theo phương trình (4) của Piech.
* `vae_prior`: jhljx hard-code prior `[0.91, 0.03, 0.03, 0.03]` cho 4 loại cạnh. Ở đây prior
  được tổng quát thành `[p0, (1-p0)/(K-1), ...]`.
* `eval_window` mặc định tắt. `test_window_sequences` có 115k cửa sổ × 200 bước, tức khoảng 30 epoch
  forward cho mỗi job. Weight tốt nhất đã có trên W&B nên có thể đánh giá window sau cho các biến thể cần.

## Chạy

Mở notebook [Colab](../notebook/level1/run_grid_colab.ipynb) hoặc [Molab](../notebook/level1/run_grid_molab.py):
1. Đặt secret `WANDB_API_KEY` và `GH_TOKEN` (fine-grained, quyền *Contents: read-only* trên repo này).
2. Chọn cùng W&B entity và **project có quyền ghi** trên hai nền tảng. Giữ `RAW_ARTIFACT=23c11046-hcmus/gkt-ablation/assist2017-raw:v0` để đọc dữ liệu nguồn.
3. Chạy `TIERS = 0` trước, xem `report`, rồi chạy `1,2,3`.

Chạy lại cell bất kỳ lúc nào cũng được: job đã xong sẽ bị bỏ qua. Job bị ngắt giữa chừng sẽ chạy lại
từ đầu sau khi W&B đánh dấu run là *crashed* (vài phút). Với `--steal`, nền tảng nào xong phần của
mình trước sẽ nhận phần còn lại của bên kia.

CLI: từ thư mục gốc `graph-final/`, kích hoạt môi trường Python trên máy có GPU rồi đặt `WANDB_ENTITY` và `WANDB_PROJECT` của bạn. Ví dụ dưới đây dùng cấu hình seed mặc định; thay `src/configs/grid.yaml` bằng file seed khác nếu cần.

```bash
python -m pip install -e "./src[test]"
export GKTAB_RAW_ARTIFACT=23c11046-hcmus/gkt-ablation/assist2017-raw:v0
python -m gktab prepare --grid src/configs/grid.yaml --project "${WANDB_PROJECT:?chưa đặt project đích}"
python -m gktab bench --batch-sizes 16,64,128 --ckpt off,on
python -m gktab run --grid src/configs/grid.yaml --project "$WANDB_PROJECT" --shard molab --tiers 1,2,3 --workers 3 --steal
python -m gktab status --grid src/configs/grid.yaml --project "$WANDB_PROJECT"
python -m gktab report --grid src/configs/grid.yaml --project "$WANDB_PROJECT" --bootstrap 1000 --out report.csv
python -m pytest -q src/tests
```

## Cấu trúc W&B

* Artifact `assist2017-pykt` (dataset): dữ liệu đã qua tiền xử lý và chia fold của pykt, lưu `.npz` (khoảng 1.4 MB).
  Lineage: dữ liệu thô → `prepare-data`.
* Artifact `assist2017-graphs` (graph): `f{fold}/{tên}.npz` cho mọi đồ thị tĩnh.
* Mỗi job là một run: `name = job_id` (ví dụ `v1-perm-f3`), `group = variant`, config đầy đủ.
  Đường học được log theo epoch.
* Artifact `model-{job_id}` (model): `model.pt` (weight tốt nhất), `config.json`, `summary.json`,
  `preds_test.parquet` (`y`, `t`, `seq`), `graph.npz` (đồ thị đã dùng hoặc đã học).

Đổi giao thức (siêu tham số, batch, …) thì tăng `prefix` trong `grid.yaml` (`v1` → `v2`). Nhờ vậy
run cũ không bị nhầm là đã xong.

## Thêm biến thể

Thêm một dòng vào `variants:` trong `grid.yaml`. Đồ thị tĩnh mới thì thêm vào `graphs.make_graph`.
Lần `prepare` hoặc `run` kế tiếp sẽ tự dựng lại artifact đồ thị.
