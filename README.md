# Theo Dõi Tri Thức Người Học Bằng Học Máy Trên Đồ Thị
## (Graph-Based Knowledge Tracing - Project 02)

Dự án nghiên cứu và triển khai bài toán **Knowledge Tracing (KT)** ứng dụng **Học máy trên đồ thị (Graph Machine Learning)** trên bộ dữ liệu **ASSISTments 2017**, nhằm ước lượng trạng thái tri thức người học theo thời gian, dự đoán xác suất trả lời đúng câu hỏi tiếp theo và cung cấp khả năng diễn giải.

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
