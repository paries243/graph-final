# Knowledge Tracing trên ASSISTments

Repo chứa mã tái lập báo cáo Cấp độ 1–2. Toàn bộ mã chạy từ **nhánh `main`**; không cần đổi nhánh để mở dashboard.

**Đóng góp của Vikko ([@vikikesho](https://github.com/vikikesho)):** xây dựng lưới ablation GKT trên ASSIST2017, cấu hình huấn luyện trên Molab/Colab, sửa lỗi `torch.compile` khi chạy DKT và triển khai dashboard Streamlit offline. [Xem 4 commit gốc của Vikko trên `main`](https://github.com/paries243/graph-final/commits/main/?author=vikikesho).

| Phần trong báo cáo | Dữ liệu và giao thức | Mã và minh chứng |
|---|---|---|
| Dự đoán, ablation GKT và đối chứng DKT | ASSIST2017 đầy đủ; pyKT, 5 fold dùng chung tập test. 28 biến thể ở seed 42; riêng `trans`, `dkt`, `zero` chạy 3 seed | [Lưới GKT](gkt-ablation/), [notebook tính chỉ số](notebooks/level1/GKT_grid_analysis.ipynb), [10 ca Bảng III](gkt-ablation/dashboard/bundle/report_cases.csv) |
| Dự đoán và mô tả trạng thái tri thức | ASSIST2009 và ASSIST2017 đầy đủ; chia theo người học 70/15/15, seed chia 42; DKT và GRKT dùng chung split | [DKT](notebooks/level2/DKT.ipynb), [GRKT](notebooks/level2/GRKT.ipynb), [môi trường notebook](notebooks/requirements.txt) |

## Tái lập kết quả trong báo cáo

### 1. Demo Bảng III — không cần W&B hoặc GPU

```bash
git clone https://github.com/paries243/graph-final.git
cd graph-final/gkt-ablation
python -m venv .venv
. .venv/bin/activate
python -m pip install -r dashboard/requirements.txt
python -m streamlit run dashboard/app.py
```

Trong **Ca trong báo cáo**, chọn **T1–T5** (GKT đoán đúng) hoặc **X1–X5** (GKT đoán sai). Dashboard mở đúng người học, đoạn và bước; hiển thị đáp án thật, lịch sử của khái niệm và xác suất GKT/DKT **trước khi biết đáp án**. Ví dụ T1: GKT dự báo 0,008 và học sinh trả lời sai, nên mô hình đoán đúng. Dữ liệu test và checkpoint fold 0 đã có trong [bundle](gkt-ablation/dashboard/bundle/). Dùng `Ctrl+C` để dừng demo.

### 2. ASSIST2017 — lưới GKT/DKT

**Đọc lại kết quả, không huấn luyện.** Cần quyền đọc [W&B `23c11046-hcmus/gkt-ablation`](https://wandb.ai/23c11046-hcmus/gkt-ablation). Từ `gkt-ablation/`, dùng môi trường ảo đã tạo ở trên:

```bash
python -m pip install -e . jupyterlab
wandb login
python -m gktab report --entity 23c11046-hcmus --grid configs/grid.yaml --out ablation_seed42.csv
cd ..
jupyter lab notebooks/level1/GKT_grid_analysis.ipynb
```

- **Bảng II:** notebook đọc dự đoán test của **45 run** (`trans`, `dkt`, `zero` × 3 seed × 5 fold). Kiểm tra không thiếu run và `auc_count=3` cho mỗi mô hình trong `outputs/level1_grid/table_seeds.csv`. Lấy trung bình 5 fold trong từng seed rồi tính trung bình ± độ lệch chuẩn giữa 3 seed. AUC: `trans` **0.73537 ± 0.00033**, `dkt` **0.71530 ± 0.00045**, `zero` **0.69621 ± 0.00086**.
- **Bảng IV:** `ablation_seed42.csv` tổng hợp 28 biến thể ở **một seed**; độ lệch chuẩn ở đây tính theo fold. Năm fold không phải năm seed. Đồ thị chuẩn chỉ dùng dữ liệu train của fold; `trans_leaky` là đối chứng cố ý dùng thêm dữ liệu, không phải cấu hình chuẩn.

**Huấn luyện mới.** Từ `gkt-ablation/`, trên GPU Molab hoặc Colab, đặt `WANDB_ENTITY` và `WANDB_PROJECT` thành **project riêng có quyền ghi**. Tài khoản cần quyền đọc raw artifact bên dưới. Không ghi API key vào notebook hoặc repo.

```bash
export GKTAB_RAW_ARTIFACT=23c11046-hcmus/gkt-ablation/assist2017-raw:v0
python -m gktab run --entity "${WANDB_ENTITY:?}" --project "${WANDB_PROJECT:?}" --grid configs/grid.yaml --tiers 1,2,3 --steal
for seed in 123 2026; do
  python -m gktab run --entity "$WANDB_ENTITY" --project "$WANDB_PROJECT" --grid "../notebooks/level1/grid-seed${seed}.yaml" --variants trans,dkt,zero --steal
done
```

Xem [hướng dẫn lưới](gkt-ablation/README.md) để chạy song song trên Molab và Colab.

### 3. ASSIST2009 và ASSIST2017 — DKT/GRKT

Chạy trên Molab GPU. Hai notebook dùng toàn bộ người học hợp lệ, ba seed huấn luyện **42, 123, 2026**, batch 128, tối đa 25 epoch. Đồ thị quan hệ và tiên quyết của GRKT dựng **chỉ từ train**. Dùng `student_split.json` và khóa `(user_id, event_pos, skill_idx, correct)` để đối chiếu cùng tập mục tiêu test giữa hai mô hình. Không so trực tiếp với số ASSIST2017 ở Bảng II vì cách chia khác nhau.

| AUC test (trung bình ± độ lệch chuẩn theo seed) | DKT | GRKT |
|---|---:|---:|
| ASSIST2009 | 0.73791 ± 0.00095 | 0.75562 ± 0.00082 |
| ASSIST2017 | 0.70040 ± 0.00030 | 0.72780 ± 0.00112 |

**Xem số đã báo cáo:** trong [W&B `kt-level2`](https://wandb.ai/25c1101716-i-h-c-qu-c-gia-tp-hcm/kt-level2), thay `<dataset>` bằng `assist2009` hoặc `assist2017`. Dùng `kt-pykt-dkt-<dataset>-level2:v0` cho DKT và `kt-grkt-<dataset>-level2:v2` cho GRKT. Mỗi bundle có `results/config.json`, checkpoint, CSV kết quả và `source/notebook.py` của lần chạy.

**Đánh giá lại từ checkpoint:** mở bản sao [notebook DKT](https://molab.marimo.io/notebooks/nb_R3Nw9UQyiZg7sKDb5cdK9z) hoặc [notebook GRKT](https://molab.marimo.io/notebooks/nb_3Mgfm6FTzGBHc5PKLpPRiz). Trước khi thực thi, tắt `*_run_*`, `kt_wandb_submit` và `grkt_wandb_run_backup` nếu có. Đặt `WANDB_API_KEY` trong Secrets, chọn `kt_wandb_action="Load"`, đúng dataset và version. Bật `kt_wandb_submit` một lần rồi tắt lại. Sau đó bật data pipeline, evaluation và analysis; giữ training tắt. Muốn huấn luyện từ đầu thì bật cả training, chạy DKT trước GRKT để có baseline. Không `Save` vào project gốc.

**Phân tích năng lực:** [notebook phân tích GRKT](https://molab.marimo.io/notebooks/nb_iuNoF3eEg7U4hWkM14Awz4) cho chọn người học để xem quỹ đạo theo khái niệm. Trong bundle GRKT `v2`, `grkt_trajectory_criteria.csv` chứa hai tiêu chí **nhất quán về hướng** và **tính cục bộ**; `grkt_calibration.csv` chứa kết quả hiệu chỉnh; `grkt_case_studies.csv` chứa **5 dự đoán đúng và 5 dự đoán sai trên từng bộ**. Đây là các ca của GRKT, khác với 10 ca của GKT ở Bảng III. Trạng thái ước lượng không phải nhãn năng lực thật. DKT trên ASSIST2017 chạm giới hạn 25 epoch; chênh lệch AUC với GRKT cần được đọc trong giới hạn đó.

**Nguồn phương pháp:** [pyKT, revision `ccbaf37`](https://github.com/pykt-team/pykt-toolkit/tree/ccbaf37b07e3e7ff7b2415475b2faacb967d54ea) và [GRKT, KDD 2024, revision `a46c79a`](https://github.com/JJCui96/GRKT/tree/a46c79a87a7c3338b9d76f226202b514924efef3). Nhóm thực hiện pipeline dữ liệu, đồ thị train-only, thí nghiệm và phân tích; không nhận kiến trúc mô hình là đóng góp mới.

Lịch sử đóng góp của nhóm cho [lưới GKT và dashboard trước khi gộp vào `main`](https://github.com/paries243/graph-final/commits/1235027680ff7220763944a0ac8a55993459c15b/gkt-ablation).
