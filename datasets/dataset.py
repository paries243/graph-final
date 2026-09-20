import os
import json
import numpy as np
import pandas as pd
from typing import Set, Optional
from pykt.datasets.data_loader import KTDataset
from pykt.preprocess.data_proprocess import process_raw_data
import pykt.preprocess.split_datasets as sd

DATASET_SCHEMAS = {
    "assist2017": {
        "item_col": "problemId",
        "skill_col": "skill",
        "user_col": "studentId",
        "default_seq_len": 500,
    }
}

def build_q_matrix(raw_csv_path: str, dataset_name: str, output_dir: str) -> np.ndarray:
    schema = DATASET_SCHEMAS.get(dataset_name, {"item_col": "problemId", "skill_col": "skill"})
    item_col, skill_col = schema["item_col"], schema["skill_col"]

    df = pd.read_csv(raw_csv_path, usecols=[item_col, skill_col], low_memory=False).dropna()
    qc = df[[item_col, skill_col]].drop_duplicates()
    q_crosstab = (pd.crosstab(qc[item_col], qc[skill_col]) > 0).astype(int)
    q_crosstab.to_csv(os.path.join(output_dir, f"{dataset_name}_q_matrix.csv"))

    keyid_path = os.path.join(output_dir, "keyid2idx.json")
    if os.path.exists(keyid_path):
        with open(keyid_path, "r", encoding="utf-8") as f:
            mappings = json.load(f)
        q2idx = mappings.get("questions", mappings.get("qid2idx", {}))
        c2idx = mappings.get("concepts", mappings.get("cid2idx", {}))
        q_mat = np.zeros((len(q2idx), len(c2idx)), dtype=np.float32)
        for _, row in qc.iterrows():
            q_str, c_str = str(row[item_col]), str(row[skill_col])
            if q_str in q2idx and c_str in c2idx:
                q_mat[q2idx[q_str], c2idx[c_str]] = 1.0
    else:
        q_mat = q_crosstab.values.astype(np.float32)

    np.save(os.path.join(output_dir, "q_matrix.npy"), q_mat)
    return q_mat

def build_concept_graph(
    train_valid_path: str,
    num_c: int,
    output_dir: str,
    train_folds: Optional[Set[int]] = None
) -> np.ndarray:
    adj = np.zeros((num_c, num_c), dtype=np.float32)
    if os.path.exists(train_valid_path):
        df = pd.read_csv(train_valid_path)
        if train_folds is not None:
            df = df[df["fold"].isin(train_folds)]

        for _, row in df.iterrows():
            c_list = [int(x) for x in str(row["concepts"]).split(",") if int(x) != -1]
            for i in range(len(c_list) - 1):
                c1, c2 = c_list[i], c_list[i + 1]
                if 0 <= c1 < num_c and 0 <= c2 < num_c:
                    adj[c1, c2] += 1.0

        row_sum = adj.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        adj = adj / row_sum

    save_name = f"concept_adj_folds_{'_'.join(map(str, sorted(list(train_folds))))}.npy" if train_folds else "concept_adj.npy"
    save_path = os.path.join(output_dir, save_name)
    np.save(save_path, adj)
    return adj

__all__ = [
    "KTDataset",
    "DATASET_SCHEMAS",
    "build_q_matrix",
    "build_concept_graph",
]
