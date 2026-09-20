import os
import glob
import json
import argparse
import pandas as pd
import pykt.preprocess.split_datasets as sd
from datasets.dataset import DATASET_SCHEMAS, build_q_matrix, build_concept_graph

def run_preprocess(args):
    dataset_name = args.dataset_name
    data_dir = args.data_dir or os.path.join("data", dataset_name)
    os.makedirs(data_dir, exist_ok=True)

    raw_csv = args.raw_csv
    if raw_csv is None:
        candidates = [
            c for c in glob.glob(os.path.join(data_dir, "*.csv"))
            if not os.path.basename(c).startswith("train")
            and not os.path.basename(c).startswith("test")
            and not os.path.basename(c).endswith("_q_matrix.csv")
        ]
        if not candidates:
            raise FileNotFoundError(f"Không tìm thấy file CSV thô trong: {data_dir}")
        candidates.sort(key=os.path.getsize, reverse=True)
        raw_csv = candidates[0]

    schema = DATASET_SCHEMAS.get(dataset_name, {
        "user_col": "studentId",
        "item_col": "problemId",
        "skill_col": "skill",
        "response_col": "correct",
        "time_col": "startTime",
        "order_cols": ["startTime", "action_num"],
    })
    user_col, item_col = schema["user_col"], schema["item_col"]
    skill_col, response_col = schema["skill_col"], schema["response_col"]
    time_col = schema.get("time_col", "startTime")
    order_cols = schema.get("order_cols", [time_col])

    cols_to_load = [user_col, item_col, skill_col, response_col]
    preview = pd.read_csv(raw_csv, nrows=5)
    for c in order_cols:
        if c in preview.columns and c not in cols_to_load:
            cols_to_load.append(c)

    df = pd.read_csv(raw_csv, usecols=cols_to_load, low_memory=False)
    df = df.dropna(subset=[user_col, item_col, skill_col, response_col])
    df[response_col] = df[response_col].astype(int)
    df = df[df[response_col].isin([0, 1])]

    sort_cols = [user_col] + [c for c in order_cols if c in df.columns]
    df = df.sort_values(by=sort_cols).reset_index(drop=True)

    data_txt_path = os.path.join(data_dir, "data.txt")
    lines = []
    has_time = time_col in df.columns

    for uid, g in df.groupby(user_col):
        uid_val = uid[0] if isinstance(uid, tuple) else uid
        seq_len = len(g)
        if seq_len < args.min_seq_len:
            continue
        lines.append(f"{uid_val},{seq_len}")
        lines.append(",".join(g[item_col].astype(str)))
        lines.append(",".join(g[skill_col].astype(str)))
        lines.append(",".join(g[response_col].astype(str)))
        lines.append(",".join(g[time_col].astype(str)) if has_time else "NA")
        lines.append(",".join(["0"] * seq_len))

    with open(data_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    config_file = os.path.join(data_dir, "data_config.json")
    with open(config_file, "w", encoding="utf-8") as f:
        json.dump({dataset_name: {}}, f, indent=4)

    sd.main(
        dname=data_dir,
        fname=data_txt_path,
        dataset_name=dataset_name,
        configf=config_file,
        min_seq_len=args.min_seq_len,
        maxlen=args.seq_len,
        kfold=args.kfold
    )

    build_q_matrix(raw_csv, dataset_name, data_dir)

    with open(os.path.join(data_dir, "keyid2idx.json"), "r", encoding="utf-8") as f:
        mappings = json.load(f)
    num_c = len(mappings.get("concepts", mappings.get("cid2idx", {})))

    train_val_path = os.path.join(data_dir, "train_valid_sequences.csv")
    for f_idx in range(args.kfold):
        train_folds = set(range(args.kfold)) - {f_idx}
        build_concept_graph(train_val_path, num_c, data_dir, train_folds=train_folds)

    for pkl_file in glob.glob(os.path.join(data_dir, "*.pkl")):
        try:
            os.remove(pkl_file)
        except OSError:
            pass

    print(f"Tiền xử lý hoàn tất cho '{dataset_name}' tại {data_dir}")

def parse_args():
    parser = argparse.ArgumentParser(description="Tiền xử lý dữ liệu chuẩn pyKT")
    parser.add_argument("--dataset_name", type=str, default="assist2017")
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--raw_csv", type=str, default=None)
    parser.add_argument("--seq_len", type=int, default=500)
    parser.add_argument("--min_seq_len", type=int, default=3)
    parser.add_argument("--kfold", type=int, default=5)
    return parser.parse_args()

if __name__ == "__main__":
    run_preprocess(parse_args())
