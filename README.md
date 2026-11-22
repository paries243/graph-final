# Graph Final — Knowledge Tracing trên ASSISTments

## Tái lập kết quả trong báo cáo

| Thực nghiệm | Dữ liệu | Cách đối chiếu |
|---|---|---|
| GKT, DKT và ablation (Cấp độ 1) | ASSIST2017, giao thức pyKT | 28 biến thể ở seed 42; riêng `trans`, `dkt`, `zero` chạy 3 seed × 5 fold |
| GRKT và DKT (Cấp độ 2) | ASSIST2009 và ASSIST2017, toàn bộ người học hợp lệ | Split cố định theo người học 70/15/15; ba seed huấn luyện 42, 123, 2026 |

**1. Chạy demo offline.** Clone repo và lấy đúng phiên bản chứa dashboard, dữ liệu test và checkpoint. Các lệnh dưới đây dành cho macOS/Linux. Chỉ cần mạng khi tải mã và cài phụ thuộc; demo chạy bằng CPU, không cần W&B.

```bash
git clone https://github.com/paries243/graph-final.git
cd graph-final
git worktree add --detach ../kt-grid 1235027680ff7220763944a0ac8a55993459c15b
cd ../kt-grid/gkt-ablation
python -m venv .venv
. .venv/bin/activate
python -m pip install -r dashboard/requirements.txt
python -m streamlit run dashboard/app.py
```

Để trình bày **Bảng III**, chọn một trong 10 mã **T1–T5** (GKT dự đoán đúng) hoặc **X1–X5** (GKT dự đoán sai) ở thanh bên. Dashboard mở đúng lượt làm bài, cho xem kết quả thật, lịch sử của khái niệm và xác suất GKT/DKT trước câu trả lời. Muốn khám phá ngoài bảng, chọn thủ công học sinh, bước hoặc mô hình. Dừng dashboard bằng `Ctrl+C` trước khi chạy mục 2.

**2. ASSIST2017 — tính lại kết quả GKT/DKT.** Để đọc artifact cần tài khoản có quyền với [W&B `23c11046-hcmus/gkt-ablation`](https://wandb.ai/23c11046-hcmus/gkt-ablation). Từ thư mục `kt-grid/gkt-ablation` và môi trường ảo ở trên:

```bash
python -m pip install -e . jupyterlab
wandb login
python -m gktab report --entity 23c11046-hcmus --grid configs/grid.yaml --out ablation_seed42.csv
cd ../../graph-final
jupyter lab notebooks/level1/GKT_grid_analysis.ipynb
```

Trong notebook, chọn kernel của môi trường vừa cài và chạy các cell đến hết mục **Metrics**. Kết quả hợp lệ khi có **45 run, 0 thiếu**. Trong `outputs/level1_grid/table_seeds.csv`, `auc_count` phải bằng 3 cho từng mô hình; AUC kỳ vọng: `trans` **0.73537**, `dkt` **0.71530**, `zero` **0.69621**. Bảng này lấy trung bình 5 fold trong từng seed, rồi tính trung bình và độ lệch chuẩn giữa 3 seed. `ablation_seed42.csv` là bảng khác: 28 biến thể ở **một seed**, độ lệch chuẩn theo fold. Không coi fold là seed.

Để **huấn luyện mới** thay vì chỉ đọc kết quả, cần GPU (Molab/Colab), quyền đọc raw artifact và một project W&B riêng có quyền ghi. Từ `kt-grid/gkt-ablation`, chạy lệnh dưới sau khi đặt `WANDB_ENTITY` và `WANDB_PROJECT` thành entity và **project đích của bạn**. Dùng `configs/grid.yaml` cho seed 42; dùng hai cấu hình trong `notebooks/level1/` của checkout `main` cho seed 123 và 2026.

```bash
export GKTAB_RAW_ARTIFACT=23c11046-hcmus/gkt-ablation/assist2017-raw:v0
python -m gktab run --entity "${WANDB_ENTITY:?}" --project "${WANDB_PROJECT:?}" --grid configs/grid.yaml --tiers 1,2,3 --steal
for seed in 123 2026; do
  python -m gktab run --entity "$WANDB_ENTITY" --project "$WANDB_PROJECT" --grid "../../graph-final/notebooks/level1/grid-seed${seed}.yaml" --variants trans,dkt,zero --steal
done
```

**3. ASSIST2009 và ASSIST2017 — đánh giá lại GRKT/DKT.** Dùng [project W&B `kt-level2`](https://wandb.ai/25c1101716-i-h-c-qu-c-gia-tp-hcm/kt-level2) với quyền đọc. Với từng dataset `assist2009` hoặc `assist2017`:

1. Chọn bundle `kt-pykt-dkt-<dataset>-level2:v0` cho DKT và `kt-grkt-<dataset>-level2:v2` cho GRKT. `results/config.json` là cấu hình của lần chạy báo cáo; `source/notebook.py` là notebook Molab đúng phiên bản. Có thể xem CSV trong bundle mà không cần GPU.
2. Muốn đánh giá từ checkpoint, mở **bản sao** notebook trong Molab. Trước khi chạy cell, tắt các cờ `*_run_*`, `kt_wandb_submit` và `grkt_wandb_run_backup` (nếu có). Đặt secret `WANDB_API_KEY` trong Molab, chọn `kt_wandb_action="Load"`, dataset và version tương ứng. Bật `kt_wandb_submit` để nạp một lần rồi tắt lại. Không dùng `Save` vào project của nhóm.
3. Bật `*_run_data_pipeline`, `*_run_evaluation`, `*_run_analysis`, giữ `*_run_training=False`. Đối chiếu AUC với bảng Cấp độ 2 bên dưới: GRKT **0.75562 / 0.72780**, DKT **0.73791 / 0.70040** (theo thứ tự ASSIST2009 / ASSIST2017). Muốn huấn luyện từ đầu, dùng đúng cấu hình đã lưu (batch 128, tối đa 25 epoch), chạy DKT trước rồi GRKT.
4. Đối chiếu `student_split.json`: một người học chỉ thuộc một tập. Đồ thị GRKT chỉ dựng từ train. Xem `grkt_trajectory_criteria.csv`, `grkt_calibration.csv` và `grkt_case_studies.csv` để kiểm tra hai tiêu chí quỹ đạo, calibration, 5 ca dự đoán đúng và 5 ca dự đoán sai trên từng bộ.

### Thực nghiệm cũ — không dùng để tái lập kết quả nộp

Các mục từ đây đến hết phần “Lưu và tải kết quả từ W&B” mô tả giao thức cũ. Chúng không phải Cấp độ 1 trong báo cáo.

Hai notebook dùng trực tiếp **DKT (LSTM)** và **GKT** từ **pyKT** trên **ASSISTments 2009** và **Junyi Academy 2015**. Không định nghĩa lại kiến trúc model trong notebook. GKT so sánh đồ thị chuyển tiếp chỉ tính từ train với đồ thị đơn vị.

## Nguồn mã và phạm vi điều chỉnh

- Thư viện: [pykt-team/pykt-toolkit](https://github.com/pykt-team/pykt-toolkit), giấy phép [MIT](https://github.com/pykt-team/pykt-toolkit/blob/ccbaf37b07e3e7ff7b2415475b2faacb967d54ea/LICENSE), ghim commit **`ccbaf37b07e3e7ff7b2415475b2faacb967d54ea`**. Không dùng nhánh `main` trôi nổi.
- DKT: dùng [`pykt.models.dkt.DKT`](https://github.com/pykt-team/pykt-toolkit/blob/ccbaf37b07e3e7ff7b2415475b2faacb967d54ea/pykt/models/dkt.py), dựa trên [Piech et al., 2015](https://arxiv.org/abs/1506.05908).
- GKT: dùng [`pykt.models.gkt.GKT`](https://github.com/pykt-team/pykt-toolkit/blob/ccbaf37b07e3e7ff7b2415475b2faacb967d54ea/pykt/models/gkt.py), dựa trên [Nakagawa et al., 2019](https://doi.org/10.1145/3350546.3352513). File upstream ghi tham chiếu [jhljx/GKT](https://github.com/jhljx/GKT); không khẳng định đây là code chính thức của tác giả paper.
- Tái sử dụng `KTDataset`, `train_model` và `evaluate` của pyKT. Phần riêng của bài là nối dữ liệu/split với định dạng pyKT, đồ thị train-only, cấu hình thí nghiệm, các chỉ số bổ sung, phân tích bằng chứng và lưu/tải W&B.
- Trích dẫn thư viện: [Liu et al., pyKT, NeurIPS 2022 Datasets and Benchmarks](https://arxiv.org/abs/2206.11460). Báo cáo cần ghi rõ nguồn mã và hỗ trợ AI; đây không phải kiến trúc mới do nhóm đề xuất.

**Kết quả cũ bên dưới không phải kết quả pyKT.** Model DKT đã đổi từ implementation GRU riêng sang LSTM upstream; GKT cũng đổi implementation. Không nạp checkpoint cũ hoặc dùng lại metrics cũ làm kết quả của hai notebook mới.

## Notebook và môi trường

| Notebook | Nội dung |
|---|---|
| [DKT.ipynb](notebooks/DKT.ipynb) | Baseline, ba seed, đánh giá và phân tích dự đoán |
| [GKT.ipynb](notebooks/GKT.ipynb) | GKT transition/identity, ba seed mỗi cấu hình, kiểm tra rò rỉ và giải thích |

Notebook dùng các cell Python và Markdown thông thường; không cần chạy file `.py` hay CLI cũ ở thư mục gốc. Các file trên GitHub không chứa output thực thi, dataset, checkpoint hoặc API key.
Trước các lần commit sau, dùng **Clear All Outputs** để không đưa log, dữ liệu hay thông tin phiên chạy vào Git.

**Môi trường mục tiêu: Molab, Python ≥3.12 và GPU CUDA.** Đường dẫn lưu dữ liệu vẫn là `/marimo`; đây chưa phải bản chạy được ở mọi máy Jupyter mà không chỉnh đường dẫn.

1. Tải notebook `.ipynb` và import vào Molab.
2. Bật GPU cho session. Không dùng CPU/MPS để huấn luyện hai notebook này.
3. Nếu môi trường thiếu thư viện, cài từ [notebooks/requirements.txt](notebooks/requirements.txt):
   ```bash
   pip install -r notebooks/requirements.txt
   ```
4. Trong cell điều khiển, đặt `dkt_dataset` hoặc `gkt_dataset` thành `assist2009` hoặc `junyi2015`.
5. Các cờ thực thi mặc định đều là `False`. Với một thực nghiệm đầy đủ, bật các cờ cùng tiền tố model: `_run_data_pipeline`, `_run_training`, `_run_evaluation`, `_run_analysis`, `_run_report`; `_run_smoke_test` là kiểm tra một batch GPU tùy chọn. Sau đó chạy các cell theo thứ tự.
6. Khi chỉ tải/xem kết quả đã lưu, giữ các cờ trên ở `False` và chạy riêng section W&B. Không bật huấn luyện chỉ để đọc lại metrics.

Các session đã dùng để chạy thực nghiệm:
- [DKT trên Molab](https://molab.marimo.io/notebooks/nb_R3Nw9UQyiZg7sKDb5cdK9z)
- [GKT trên Molab](https://molab.marimo.io/notebooks/nb_JAkRKcNKei4stmNp3ugYkq)

## Thiết lập thực nghiệm

- Lọc người học có ít nhất 3 tương tác; lấy mẫu 30% người học hợp lệ.
- Chia **theo người học** với tỷ lệ train/validation/test **70/15/15**, seed chia dữ liệu **42**.
- Hai mô hình dùng cùng split, ánh xạ khái niệm và thứ tự tương tác; không dùng nhãn hiện tại/tương lai làm đầu vào.
- Đồ thị chuyển tiếp chỉ được tạo từ tập train.
- Seed huấn luyện: **42, 123, 2026**; độ dài chuỗi **100**; tối đa **25 epoch**.
- Dùng lựa chọn checkpoint theo validation AUC và early stopping của `pyKT.train_model`: cải thiện AUC lớn hơn `0.001`, patience **10**. Không sửa vòng lặp upstream để giữ patience 4 của bản cũ. Báo cáo AUC, accuracy, BCE và Brier trên test.
- GKT dùng cấu hình chạy chính thức của pyKT (`examples/wandb_gkt_train.py`, `examples/wandb_train.py`): learning rate **0.01**, dropout **0.5**, hidden = emb = **64**, batch **16**. Riêng Junyi dùng batch **128** thay cho 16 vì giới hạn thời gian GPU (batch 16 ước tính ~45–50 giờ cho 6 lượt).
- Đồ thị chuyển tiếp dựng như `build_transition_graph` của pyKT (đếm mọi cặp chuyển tiếp liên tiếp, xóa đường chéo, chuẩn hóa theo hàng), nhưng **chỉ từ tập train**; pyKT gốc ghép cả tập test khi dựng đồ thị.
- Ablation GKT: **transition** so với **identity**, cùng ba seed. Trong GKT của pyKT, identity nghĩa là không lan truyền thông điệp tới khái niệm lân cận (nút đang trả lời luôn cập nhật bằng `f_self`).
- Phân tích 5 dự đoán đúng và 5 dự đoán sai cho mỗi dataset, kèm lịch sử và khái niệm liên quan.

Các phân tích trạng thái tri thức là mô tả từ mô hình, không phải ground truth hay bằng chứng nhân quả.

## Kết quả pyKT (test, trung bình ± độ lệch chuẩn trên 3 seed)

| Dataset | DKT | GKT transition | GKT identity |
|---|---:|---:|---:|
| ASSISTments 2009 | 0.75793 ± 0.00084 | **0.76808 ± 0.00094** | 0.74604 ± 0.00522 |
| Junyi Academy 2015 | 0.74751 ± 0.00042 | **0.74929 ± 0.00090** | 0.74610 ± 0.00047 |

Đồ thị chuyển tiếp hơn identity trên cả hai dataset: ASSIST2009 **+0.0220 ± 0.0049 AUC**, Junyi **+0.0032 ± 0.0012 AUC**. GKT transition vượt DKT trên cả hai dataset. Kiểm tra Level 1 của notebook GKT: **29/29 PASS** cho từng dataset. Với cấu hình GKT cũ (lr 0.001, batch 64, đồ thị lọc top-k), GKT trên ASSIST2009 chỉ đạt 0.724 và ablation không cho thấy khác biệt.

## Kết quả implementation cũ — chỉ để tham khảo lịch sử

Các số sau thuộc DKT-GRU/GKT tự định nghĩa trước khi chuyển sang pyKT, không so sánh trực tiếp với bảng pyKT ở trên. AUC test cũ, trung bình ± độ lệch chuẩn mẫu trên ba seed:

| Dataset | DKT | GKT transition | GKT identity |
|---|---:|---:|---:|
| ASSISTments 2009 | 0.76217 ± 0.00153 | 0.76011 ± 0.00313 | 0.74168 ± 0.00126 |
| Junyi Academy 2015 | 0.74790 ± 0.00026 | 0.75290 ± 0.00014 | 0.74544 ± 0.00012 |

GKT transition tốt hơn identity trên cả hai dataset; GKT tốt hơn DKT trên Junyi nhưng **không vượt DKT trên ASSIST2009**. Không so sánh trực tiếp các số này với kết quả ASSIST2017 ở phần lịch sử bên dưới.

## Lưu và tải kết quả từ W&B

Project: [kt-level1](https://forge.coreweave.com/wandb/25c1101716-i-h-c-qu-c-gia-tp-hcm/kt-level1).

- Entity: `25c1101716-i-h-c-qu-c-gia-tp-hcm`.
- Thêm `WANDB_API_KEY` vào **Secrets** của session; không chèn key vào cell, commit, output hay báo cáo.
- Đặt `kt_wandb_dataset`, `kt_wandb_action` (`"Save"` hoặc `"Load"`), `kt_wandb_version`, rồi đặt `kt_wandb_submit = True` và chạy cell thao tác. Nếu môi trường chưa có key, cell chỉ hỏi bằng `getpass` khi thực thi. Đặt lại `kt_wandb_submit = False` sau khi xong để tránh lặp thao tác khi chạy lại notebook.
- Các artifact đã upload trước lần chuyển đổi dưới đây là **legacy v0**, alias **latest**, loại artifact **kt-model-bundle**; không tương thích với model pyKT mới.

| Model | ASSIST2009 | Junyi2015 |
|---|---|---|
| DKT | `kt-dkt-assist2009-level1:v0` | `kt-dkt-junyi2015-level1:v0` |
| GKT | `kt-gkt-assist2009-level1:v0` | `kt-gkt-junyi2015-level1:v0` |

Thực nghiệm pyKT dùng tên mới `kt-pykt-dkt-<dataset>-level1` và `kt-pykt-gkt-<dataset>-level1`, có metadata `implementation=pykt` và `upstream_revision`. Không ghi đè hoặc đổi nhãn các artifact legacy.

| Model (pyKT) | ASSIST2009 | Junyi2015 |
|---|---|---|
| DKT | `kt-pykt-dkt-assist2009-level1:v0` | `kt-pykt-dkt-junyi2015-level1:v0` |
| GKT | `kt-pykt-gkt-assist2009-level1:v2` (v0 là cấu hình cũ; v1 còn file giải thích cũ) | `kt-pykt-gkt-junyi2015-level1:v0` |

Trong lúc huấn luyện, notebook GKT sao lưu từng lượt đã xong thành artifact `kt-pykt-gkt-<dataset>-gkt_<mode>_seed_<seed>-run` (loại `gkt-run-checkpoint`). Khi chạy lại, notebook khôi phục các lượt này và chỉ dùng lại lượt nào khớp cấu hình. Lý do: khi Molab thu hồi sandbox, dữ liệu dưới `/marimo` bị xóa.

Artifact chứa checkpoint tốt nhất, cấu hình, CSV metrics/lịch sử/dự đoán, biểu đồ, giải thích, metadata nhỏ và source/environment. Không chứa dữ liệu thô, `events_with_split.csv`, `junyi_stream`, secret hoặc checkpoint resume `_last.pt`.

Load kiểm tra model/dataset, manifest và checksum. File đã tồn tại nhưng khác nội dung sẽ làm thao tác dừng, không bị ghi đè. Source tải về nằm riêng dưới `/marimo/kt_wandb_restore/`, không thay notebook đang chạy. Load không tự train hoặc tự đánh giá lại; muốn đánh giá từ đầu vẫn cần chạy tiền xử lý.

Vị trí kết quả **legacy** trong session (không dùng để khôi phục model pyKT):

```text
/marimo/kt_dkt/<dataset>/outputs/dkt_test_scores.csv
/marimo/kt_gkt/<dataset>/outputs/metrics/gkt_test_scores.csv
```

Đã xác minh upload bốn artifact **legacy** và tải lại/checksum hai artifact ASSIST2009 legacy từ các session Molab. Việc này không xác nhận quy trình Save/Load mới của pyKT. Chưa xác minh tải lại Junyi hoặc khởi chạy toàn bộ quy trình trong một session mới. Session Molab có thể bị thu hồi; W&B là bản lưu ngoài session.

Hai session Molab có filesystem riêng. Thực nghiệm mới lưu dưới `/marimo/kt_pykt_dkt/<dataset>/` và `/marimo/kt_pykt_gkt/<dataset>/`; so sánh hai model chỉ được dùng kết quả pyKT có cùng dataset, split và phiên bản upstream. Load artifact GKT không tự khôi phục kết quả DKT.

## Cấp độ 2 — GRKT (KDD 2024) trên toàn bộ dữ liệu

Notebook: [`notebooks/level2/DKT.ipynb`](notebooks/level2/DKT.ipynb) và [`notebooks/level2/GRKT.ipynb`](notebooks/level2/GRKT.ipynb). Chạy trên Molab GPU (RTX PRO 6000 Blackwell): [DKT](https://molab.marimo.io/notebooks/nb_R3Nw9UQyiZg7sKDb5cdK9z), [GRKT huấn luyện](https://molab.marimo.io/notebooks/nb_3Mgfm6FTzGBHc5PKLpPRiz), [GRKT phân tích (mục 9)](https://molab.marimo.io/notebooks/nb_iuNoF3eEg7U4hWkM14Awz4).

- **Phương pháp mới:** GRKT (Cui et al., KDD 2024), mã upstream [JJCui96/GRKT](https://github.com/JJCui96/GRKT) ghim tại `a46c79a87a7c3338b9d76f226202b514924efef3`, dùng nguyên lớp mô hình. Repo upstream không có file LICENSE. Phần tự viết trong notebook:
  - adapter từ batch pyKT sang GRKT;
  - đồ thị tương tự/tiên quyết, dùng công thức upstream nhưng **chỉ tính trên tập train** (script upstream tính trên toàn bộ dữ liệu);
  - vòng huấn luyện theo cùng giao thức với DKT;
  - ánh xạ câu hỏi chỉ từ train, câu hỏi không có trong train dùng UNK.
- **Dữ liệu:** ASSISTments 2009 và ASSISTments 2017, **không lấy mẫu** (`sample_fraction = 1.0`). Chia theo học viên 70/15/15 với seed 42. Ba seed huấn luyện 42/123/2026, tối đa 25 epoch, chọn checkpoint theo AUC validation, patience 10. ASSIST2017 lấy từ ASSISTments 2017 Data Mining Competition; artifact W&B `kt-level2/assist2017-raw:v0` là bản gzip của file gốc, notebook kiểm tra SHA256 khi tải.
- **Thời gian:** GRKT dùng chỉ số bước làm thời gian cho cả hai bộ, vì dữ liệu ASSIST2009 trong pipeline này không có timestamp. Upstream GRKT dùng Gumbel-softmax cả khi suy luận nên lúc đánh giá cố định nhiễu bằng seed 0.
- **Kiểm toán GRKT:** 23/23 PASS cho mỗi bộ dữ liệu. Các mục kiểm tra:
  - split và events hash trùng DKT;
  - đồ thị dựng lại từ train khớp với đồ thị đã lưu, thêm dữ liệu valid/test không làm đồ thị thay đổi;
  - target test trùng DKT theo từng dòng `[user_id, event_pos, skill_idx, correct]` ở mọi seed.

| Dataset | Học viên | Tương tác | Target test | Model | AUC | ACC | BCE | Brier |
|---|---|---|---|---|---|---|---|---|
| ASSIST2009 | 3.852 | 282.619 | 38.601 | DKT | 0.73791 ± 0.00095 | 0.72584 ± 0.00148 | 0.55423 ± 0.00087 | 0.18613 ± 0.00037 |
| | | | | GRKT | **0.75562 ± 0.00082** | 0.72926 ± 0.00184 | 0.55198 ± 0.00553 | 0.18406 ± 0.00137 |
| ASSIST2017 | 1.708 | 936.572 | 137.096 | DKT | 0.70040 ± 0.00030 | 0.67723 ± 0.00033 | 0.59911 ± 0.00027 | 0.20633 ± 0.00011 |
| | | | | GRKT | **0.72780 ± 0.00112** | 0.69909 ± 0.00229 | 0.57861 ± 0.00093 | 0.19726 ± 0.00046 |

Lưu ý: DKT trên ASSIST2017 dừng ở giới hạn 25 epoch khi AUC validation vẫn còn tăng (best epoch = 25 ở cả ba seed), nên khoảng cách với GRKT trên bộ này có thể bị phóng đại.

W&B project [`kt-level2`](https://wandb.ai/25c1101716-i-h-c-qu-c-gia-tp-hcm/kt-level2):

| Model | ASSIST2009 | ASSIST2017 |
|---|---|---|
| DKT | `kt-pykt-dkt-assist2009-level2:v0` | `kt-pykt-dkt-assist2017-level2:v0` |
| GRKT | `kt-grkt-assist2009-level2:v2` | `kt-grkt-assist2017-level2:v2` |

GRKT sao lưu từng seed đã xong thành artifact `kt-grkt-<dataset>-grkt_seed_<seed>-run`. Checkpoint chỉ được dùng lại khi khớp cấu hình, revision, đồ thị, events hash và số target từng split. Ba yêu cầu môi trường trên Molab:

- Molab ghi Secret vào `/marimo/.env` nhưng không nạp vào kernel, nên cell import tự đọc file này.
- Cần `pandas<3`, vì bước làm sạch ASSIST lỗi trên pandas 3.
- Phải cài pyKT kèm metadata `direct_url.json` để qua bước kiểm tra revision.

### Phân tích quỹ đạo tri thức, hiệu chỉnh và ca điển hình

Mục 9 của notebook GRKT, bật bằng cờ `grkt_run_analysis`. Notebook nạp lại checkpoint GRKT và DKT của cả 3 seed rồi chạy trên đúng loader test. Trước khi tính chỉ số, notebook assert rằng xác suất tính lại khớp file dự đoán test: GRKT sai lệch < 1e-5, DKT < 1e-4.

- **Trạng thái nắm vững $m_t$:**
  - GRKT: $m_t=\sigma(\text{master}_t)$, vì `know_master_proj` trả về logit và $p=\sigma(\text{master}-\text{độ khó})$.
  - DKT: $m_t$ là xác suất dự đoán đúng của từng concept sau bước $t$.
- **Ký hiệu:**
  - $\Delta_t=m_{t+1}-m_t$ là thay đổi do câu trả lời ở bước $t$.
  - $R(c)$ là các concept kề với concept $c$ trong đồ thị rel/pre dựng **chỉ từ train**, bỏ chính $c$; $U(c)$ là các concept còn lại.
  - Dùng $\epsilon=0.01$.
- **Tiêu chí 1 — nhất quán hướng:**
  - Sau câu trả lời đúng: tỉ lệ bước có $\Delta_t[c]\ge-\epsilon$ (target), và tỉ lệ bước có trung bình $\Delta_t$ trên $R(c)$ $\ge-\epsilon$ (liên quan).
  - Sau câu trả lời sai: tỉ lệ bước có $\Delta_t[c]\le\epsilon$.
- **Tiêu chí 2 — tính cục bộ:**
  - Tỉ lệ $\overline{|\Delta_t[c]|}\,/\,\overline{|\Delta_t[U(c)]|}$, càng cao càng cục bộ.
  - Tỉ lệ concept không liên quan có $|\Delta_t|>0.05$, càng thấp càng tốt.
- **Phân tích nâng cao — calibration:** ECE/MCE với 15 bin đều nhau, kèm reliability diagram.

Số liệu là trung bình ± độ lệch chuẩn trên 3 seed, tính trên mọi bước test có cả bước kế tiếp: 37.791 bước (ASSIST2009) và 135.591 bước (ASSIST2017).

| Dataset | Model | Hướng, đúng (target) | Hướng, đúng (liên quan) | Hướng, sai (target) | Tỉ lệ cục bộ | Không liên quan, \|Δ\|>0.05 | ECE | MCE |
|---|---|---|---|---|---|---|---|---|
| ASSIST2009 | DKT | 0.919 ± 0.019 | 0.922 ± 0.007 | 0.877 ± 0.024 | 4.69 ± 0.24 | 0.060 ± 0.006 | 0.011 ± 0.002 | 0.030 ± 0.004 |
| | GRKT | 0.874 ± 0.019 | 0.798 ± 0.034 | 0.862 ± 0.023 | 4.38 ± 0.72 | 0.106 ± 0.016 | 0.043 ± 0.011 | 0.098 ± 0.014 |
| ASSIST2017 | DKT | 0.714 ± 0.010 | 0.659 ± 0.012 | 0.576 ± 0.015 | 9.40 ± 0.82 | 0.019 ± 0.005 | 0.007 ± 0.002 | 0.030 ± 0.011 |
| | GRKT | 0.851 ± 0.034 | 0.787 ± 0.026 | 0.836 ± 0.093 | 6.13 ± 1.64 | 0.047 ± 0.008 | 0.010 ± 0.003 | 0.024 ± 0.005 |

Nhận xét:

- **ASSIST2009:** GRKT có AUC cao hơn nhưng quỹ đạo kém nhất quán hơn DKT, nhất là với concept liên quan (0.798 so với 0.922). GRKT làm thay đổi mạnh nhiều concept không liên quan hơn (10.6% so với 6.0%). ECE của GRKT gấp khoảng 4 lần DKT (0.043 so với 0.011).
- **ASSIST2017:** kết quả đảo chiều về hướng.
  - GRKT nhất quán hơn rõ rệt, nhất là sau câu trả lời sai (0.836 so với 0.576).
  - DKT cục bộ hơn (9.4 so với 6.1): nó thay đổi ít, nhưng thường thay đổi sai hướng.
  - Calibration của hai model tương đương (ECE khoảng 0.01).
  - DKT trên bộ này dừng ở giới hạn 25 epoch (xem lưu ý ở trên).
- **Có đồ thị nhưng GRKT không cục bộ hơn DKT:** trên cả hai bộ, GRKT làm thay đổi mạnh nhiều concept ngoài lân cận đồ thị hơn DKT. Chưa có ablation đồ thị của GRKT nên chưa tách được phần do đồ thị. Trạng thái nắm vững là proxy do model tạo ra, không phải ground truth.

Ca điển hình và dashboard. Figure và ca phân tích dùng seed GRKT có AUC validation cao nhất: 2026 cho ASSIST2009, 123 cho ASSIST2017.

- **Quỹ đạo học viên điển hình:** `grkt_typical_{thấp,trung vị,cao}.png` gồm 3 học viên test có ≥ 50 target, xếp theo tỉ lệ trả lời đúng. Mỗi hình có heatmap GRKT và DKT trên các concept đã luyện, cùng đường $m_t$ của 4 concept luyện nhiều nhất.
- **Nhiệm vụ 3:** `grkt_case_studies.csv` có 5 ca đoán đúng và 5 ca đoán sai cho mỗi bộ, mỗi ca là một học viên và một concept khác nhau. Mỗi ca ghi:
  - p của GRKT và của DKT, $m_t$ trước khi trả lời;
  - 10 tương tác gần nhất;
  - top-3 concept liên quan cùng số lần học viên đã trả lời đúng chúng.
- **Kiểu lỗi tự tin của GRKT:** ca sai thường là $p\approx0.95$–$0.99$ sau một chuỗi trả lời đúng (học viên trượt), hoặc $p<0.08$ sau chuỗi trả lời sai (học viên đoán đúng).
- **Dashboard:** chọn một học viên test trong dropdown để xem lịch sử, $p$ GRKT/DKT từng bước, heatmap trạng thái và bằng chứng của dự đoán cuối.
- **File kết quả:** `grkt_trajectory_criteria.csv`, `grkt_calibration.csv` và `grkt_reliability_diagram.png` nằm trong bundle GRKT `:v2`.

## Phạm vi nộp bài

Repo cung cấp notebook và kết quả thực nghiệm cấp độ 1–2. Báo cáo 12–18 trang, slide, bảng đóng góp và video dự phòng vẫn là sản phẩm riêng; cần khai báo phần mã nguồn mở/AI đã sử dụng. Mục 9 của notebook GRKT có dashboard chọn học viên test để demo vấn đáp.

## Tham khảo: pipeline ASSISTments 2017 cũ

Các script CLI, mô hình SimpleKT và tài liệu dưới đây được giữ lại để tham khảo lịch sử; **không phải hướng dẫn chạy hai notebook hiện tại**.

<details>
<summary>Mở tài liệu và kết quả ASSISTments 2017</summary>

Dự án ban đầu nghiên cứu Knowledge Tracing trên ASSISTments 2017 bằng pipeline pyKT.

---

## 1. Tổng quan (Overview)

* **Bài toán:** Knowledge Tracing (KT) ước lượng trạng thái tri thức của người học dựa trên chuỗi tương tác trong quá khứ để dự đoán xác suất trả lời đúng/sai ở bước tiếp theo:
  $$\{(q_1, c_1, r_1), (q_2, c_2, r_2), \dots, (q_t, c_t, r_t)\} \to \hat{r}_{t+1}$$
* **Nhánh bài toán:** **Nhánh A (Dự đoán Đúng/Sai)** — Dự đoán xác suất trả lời đúng ($r \in \{0, 1\}$) cho tương tác tiếp theo.
* **Tập dữ liệu trọng tâm:** **ASSISTments 2017**
  * Số lượt tương tác: 942,816.
  * Số học sinh: 1,709.
  * Số câu hỏi (problems): 3,162.
  * Số khái niệm kiến thức (skills/concepts): 102.
* **Mô hình hóa đồ thị (Graph Modeling):**
  * **Đỉnh (Nodes):** Các khái niệm kiến thức ($c \in \mathcal{C}$) và câu hỏi ($q \in \mathcal{Q}$).
  * **Cạnh (Edges):** Quan hệ chuyển tiếp giữa các concept được trích xuất từ dữ liệu huấn luyện; quan hệ câu hỏi – khái niệm biểu diễn qua **Q-Matrix** ($3162 \times 102$).
  * **Cơ chế lan truyền:** Mạng nơ-ron đồ thị (GNN) lan truyền thông tin giữa các khái niệm liên quan để cập nhật trạng thái tri thức của người học qua từng tương tác.
* **Bộ công cụ nền tảng:** PyTorch, **pyKT (pykt-toolkit)** chuẩn hóa quy trình tiền xử lý và nạp dữ liệu.
* **Nguyên tắc chống rò rỉ dữ liệu (Anti-Data Leakage):**
  * Mask nhân quả (Causal temporal masking) tại bước $t$: mô hình chỉ được tổng hợp thông tin quá khứ $j < t$.
  * Ma trận kề đồ thị chuyển tiếp khái niệm được xây dựng **chỉ từ các fold huấn luyện**, không dùng validation fold hay test fold.
  * Phân chia tập Train/Valid/Test theo danh sách người học (Student-Level Split).

---

## 2. Cấu trúc thư mục (Repository Structure)

```
graph-final/
├── README.md                      # Tài liệu tổng quan, cấu trúc & hướng dẫn setup
├── requirements.txt               # Danh sách thư viện Python cần thiết
├── preprocess.py                  # CLI tiền xử lý sinh danh sách file theo chuẩn pyKT
│
├── data/                          # Thư mục dữ liệu (được .gitignore bảo vệ, không đẩy lên Git)
│   └── assist2017/
│       ├── assistment2017.csv     # File CSV tổng gốc
│       ├── train_valid_sequences.csv # Chuỗi huấn luyện / validation (5-fold)
│       ├── test_sequences.csv    # Chuỗi kiểm thử độc lập (fold -1)
│       ├── keyid2idx.json        # Ánh xạ index học sinh, câu hỏi, kỹ năng chuẩn pyKT
│       ├── data_config.json      # Metadata cấu hình tập dữ liệu chuẩn pyKT
│       ├── assist2017_q_matrix.csv # Q-Matrix dạng crosstab
│       ├── q_matrix.npy          # Q-Matrix tensor [3162, 102]
│       └── concept_adj_folds_*.npy # Đồ thị khái niệm sinh riêng theo fold train
│
├── datasets/
│   ├── __init__.py
│   ├── dataset.py                # Wrapper pykt.datasets.KTDataset & tiền xử lý pyKT
│   └── datamodule.py             # KTDataModule nạp DataLoader qua pyKT init_dataset4train
│
├── models/
│   ├── __init__.py
│   ├── simplekt.py               # Kiến trúc SimpleKT (ICLR 2023)
│   └── dkt.py                    # Kiến trúc Deep Knowledge Tracing - DKT (NeurIPS 2015)
│
├── train.py                      # Script CLI huấn luyện mô hình (SimpleKT / DKT)
└── evaluate.py                   # Script CLI đánh giá mô hình trên tập Test
```

---

## 3. Hướng dẫn cài đặt & Tiền xử lý dữ liệu (Setup & Preprocessing)

### 3.1. Cài đặt môi trường
Khuyến nghị sử dụng môi trường Conda với Python 3.10:
```bash
# 1. Tạo và kích hoạt conda environment
conda create -y -n graph-final python=3.10 pip
conda activate graph-final

# 2. Cài đặt các thư viện phụ thuộc
pip install -r requirements.txt
```

### 3.2. Chạy lệnh tiền xử lý dữ liệu (chuẩn pyKT)
Lệnh đọc file CSV tổng gốc (vd: `data/assist2017/assistment2017.csv`) và tự động sinh toàn bộ danh sách file CSV/metadata theo chuẩn cấu trúc của **pyKT**:
```bash
python preprocess.py --dataset_name assist2017 --seq_len 500 --kfold 5
```

### 3.3. Nạp dữ liệu trong code với `KTDataModule`
```python
from datasets.datamodule import KTDataModule

# Khởi tạo DataModule cho ASSISTments 2017 (Fold 0)
dm = KTDataModule(dataset_name="assist2017", fold=0, batch_size=64)

# Lấy PyTorch DataLoaders (chuẩn hóa qua pyKT)
train_loader = dm.train_dataloader()
val_loader   = dm.val_dataloader()
test_loader  = dm.test_dataloader()

# Lấy ma trận Q-Matrix và Đồ thị quan hệ khái niệm (chống rò rỉ dữ liệu)
q_matrix      = dm.get_q_matrix()       # numpy array [3162, 102]
concept_graph = dm.get_concept_graph()  # numpy array [102, 102]
```

---

## 4. Huấn luyện & Đánh giá Baseline (SimpleKT & DKT)

Hệ thống hỗ trợ lựa chọn mô hình qua tham số `--model_name` (`simplekt` hoặc `dkt`), tự động phát hiện GPU/MPS hoặc CPU.

### 4.1. Huấn luyện mô hình
* **Mô hình SimpleKT:**
```bash
python train.py --model_name simplekt --dataset_name assist2017 --fold 0 --batch_size 64 --learning_rate 1e-4 --num_epochs 10 --d_model 256 --seq_len 500
```

* **Mô hình DKT:**
```bash
python train.py --model_name dkt --dataset_name assist2017 --fold 0 --batch_size 64 --learning_rate 1e-3 --num_epochs 10 --d_model 64
```

### 4.2. Đánh giá trên tập Test
Đánh giá checkpoint mô hình trên tập Test độc lập:
```bash
python evaluate.py --checkpoint checkpoints/simplekt_assist2017_fold_0_best.pt
# hoặc với DKT:
python evaluate.py --checkpoint checkpoints/dkt_assist2017_fold_0_best.pt
```
Các chỉ số in ra gồm: **Test Loss (BCE)**, **Test AUC**, **Test Accuracy**.

---

## 5. Kết quả Baseline trên ASSISTments 2017

### 5.1. Kết quả thực nghiệm (Fold 0)

| Mô hình | Params | Best Val AUC | Test Loss | **Test AUC** | **Test ACC** |
|---------|--------|--------------|-----------|-------------|-------------|
| DKT (NeurIPS 2015) | ~336K | 0.6936 | 0.6060 | **0.6911** | **0.6757** |
| SimpleKT (ICLR 2023) | ~4.3M | 0.6469 | 0.6276 | 0.6441 | 0.6628 |

* **Device:** Apple Silicon MPS (Apple M-series)
* **Cấu hình chung:** `batch_size=64`, `seq_len=500`, `num_epochs=10`, `fold=0`
* **SimpleKT:** `d_model=256`, `lr=1e-4`, 2 blocks, 4 attention heads
* **DKT:** `d_model=64`, `lr=1e-3`, LSTM 1 layer
* **Đo lường:** AUC (Area Under ROC Curve) & Accuracy trên tương tác bước tiếp theo (question-level prediction).

### 5.2. So sánh với Benchmark từ các Paper

Bảng so sánh AUC trên ASSISTments 2017 từ các nghiên cứu trước:

| Nguồn | DKT | SimpleKT | Ghi chú |
|-------|-----|----------|---------|
| **Ours (Fold 0)** | **0.6911** | 0.6441 | d_model=64/256, 10 epochs, MPS |
| qDKT (EDM 2020) | 0.72 | — | DKT skill-level, 1183 questions |
| Benchmarking (2024) | 0.677 | — | 934K interactions, 411 skills |
| DKT2 (2025) | 0.662 | — | Input-Output setting |
| pyKT (NeurIPS 2022) | ~0.72* | — | *AS2015 (AS2017 chưa có trong pyKT benchmark chính) |
| Gervet et al. | ~0.68 | — | Standardized preprocessing |

> **Lưu ý:** Kết quả benchmark giữa các paper dao động lớn (0.66–0.72) do khác biệt preprocessing (seq_len, min_seq_len, split strategy), số lượng interactions sau filter, và cách mã hóa question-level vs KC-level.

### 5.3. Phân tích: Vì sao DKT tốt hơn SimpleKT?

**1. Đặc thù tập dữ liệu ASSISTments 2017:**
* Chỉ **102 skills** nhưng **3,162 câu hỏi** — không gian skill rất nhỏ, LSTM mã hóa bằng `interaction_emb(num_concepts * 2 = 204)` đã đủ biểu diễn.
* Trung bình **~145 observations/question** — denser data, ít sparse so với AS2009 (~19 obs/question). LSTM ít bị overfitting trên dữ liệu dày đặc này.
* Sequence length trung bình **~441** — rất dài, nhưng LSTM vẫn tracking tốt với hidden_size=64.

**2. SimpleKT chưa được tune tối ưu trên AS2017:**
* Paper gốc SimpleKT benchmark trên **7 dataset** nhưng **không bao gồm AS2017** (chỉ có AS2009, AS2015, AL2005, BD2006, NIPS34, Statics2011, POJ).
* SimpleKT thiết kế cho `d_model=256` với `lr=1e-4`, nhưng trên AS2017 dataset nhỏ (1,709 học sinh), mô hình quá lớn (~4.3M params) dễ overfitting.
* Cần thêm epoch (>10) hoặc regularization (higher dropout, weight decay) để Transformer encoder hội tụ đầy đủ.

**3. DKT phù hợp với đặc trưng bài toán:**
* LSTM **thứ tự hóa** (sequential inductive bias) phù hợp với bài toán KT — trạng thái tri thức tích lũy dần qua từng tương tác.
* DKT chỉ cần **~336K params** (8x nhỏ hơn SimpleKT) — đủ dung lượng biểu diễn trên dataset 1,709 học sinh.
* `interaction_emb` mã hóa đồng thời concept + kết quả (c + r × num_concepts) — đơn giản nhưng hiệu quả khi số skill nhỏ.

**4. Kết luận:** DKT vượt trội hơn trên AS2017 vì (a) dataset có không gian skill nhỏ, phù hợp LSTM compact; (b) SimpleKT cần tune hyperparameter thêm cho dataset này; (c) hiệu quả của DKT trên AS2017 đã được xác nhận bởi nhiều nghiên cứu độc lập (qDKT, DKT2, Benchmarking). Mô hình graph-aware cần vượt qua benchmark **AUC ≈ 0.69** của DKT để chứng minh giá trị.

</details>
