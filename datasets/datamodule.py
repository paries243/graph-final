import os
import glob
import json
import numpy as np
from torch.utils.data import DataLoader
from typing import Optional, Dict
from pykt.datasets import init_dataset4train
from .dataset import DATASET_SCHEMAS, build_q_matrix, build_concept_graph

class KTDataModule:
    def __init__(
        self,
        dataset_name: str = "assist2017",
        data_dir: Optional[str] = None,
        model_name: str = "simplekt",
        batch_size: int = 64,
        fold: int = 0,
        num_folds: int = 5,
        seq_len: Optional[int] = None,
        num_workers: int = 0,
        pin_memory: bool = False
    ):
        self.dataset_name = dataset_name
        self.data_dir = data_dir if data_dir is not None else os.path.join("data", dataset_name)
        self.model_name = model_name
        self.batch_size = batch_size
        self.fold = fold
        self.num_folds = num_folds
        self.num_workers = num_workers
        self.pin_memory = pin_memory

        schema = DATASET_SCHEMAS.get(dataset_name, {})
        self.seq_len = seq_len or schema.get("default_seq_len", 200)

        self.train_file = os.path.join(self.data_dir, "train_valid_sequences.csv")
        self.test_file = os.path.join(self.data_dir, "test_sequences.csv")
        self.keyid_file = os.path.join(self.data_dir, "keyid2idx.json")
        self.config_file = os.path.join(self.data_dir, "data_config.json")

        self.data_config: Dict[str, any] = {}
        self.num_questions = 0
        self.num_concepts = 0
        self.num_users = 0

        self.train_loader: Optional[DataLoader] = None
        self.val_loader: Optional[DataLoader] = None
        self.test_loader: Optional[DataLoader] = None

        self.setup()

    def setup(self) -> None:
        if not (os.path.exists(self.train_file) and os.path.exists(self.test_file) and os.path.exists(self.keyid_file)):
            raise FileNotFoundError(
                f"Chưa tìm thấy file dữ liệu đã tiền xử lý tại '{self.data_dir}'. Chạy 'python preprocess.py' trước."
            )

        with open(self.keyid_file, "r", encoding="utf-8") as f:
            mappings = json.load(f)
            self.num_concepts = len(mappings.get("concepts", mappings.get("cid2idx", {})))
            self.num_users = len(mappings.get("uid", mappings.get("uid2idx", {})))
            self.num_questions = len(mappings.get("questions", mappings.get("qid2idx", {}))) or self.num_concepts

        if os.path.exists(self.config_file):
            with open(self.config_file, "r", encoding="utf-8") as f:
                cfg = json.load(f)
                if self.dataset_name in cfg:
                    self.data_config = cfg
                    self.data_config[self.dataset_name]["dpath"] = self.data_dir

        if not self.data_config:
            self.data_config = {
                self.dataset_name: {
                    "dpath": self.data_dir,
                    "num_c": self.num_concepts,
                    "num_q": self.num_questions,
                    "input_type": ["questions", "concepts"],
                    "folds": list(range(self.num_folds)),
                    "train_valid_file": "train_valid_sequences.csv",
                    "test_file": "test_sequences.csv",
                    "seq_len": self.seq_len,
                }
            }

        train_l, val_l, test_l, _ = init_dataset4train(
            dataset_name=self.dataset_name,
            model_name=self.model_name,
            data_config=self.data_config,
            i=self.fold,
            batch_size=self.batch_size
        )
        self.train_loader = train_l
        self.val_loader = val_l
        self.test_loader = test_l

    def train_dataloader(self) -> DataLoader:
        return self.train_loader

    def val_dataloader(self) -> DataLoader:
        return self.val_loader

    def test_dataloader(self) -> DataLoader:
        return self.test_loader

    def get_q_matrix(self) -> np.ndarray:
        q_path = os.path.join(self.data_dir, "q_matrix.npy")
        if not os.path.exists(q_path):
            candidates = [
                c for c in glob.glob(os.path.join(self.data_dir, "*.csv"))
                if not os.path.basename(c).startswith("train") 
                and not os.path.basename(c).startswith("test") 
                and not os.path.basename(c).endswith("_q_matrix.csv")
            ]
            if candidates:
                candidates.sort(key=os.path.getsize, reverse=True)
                return build_q_matrix(candidates[0], self.dataset_name, self.data_dir)
            raise FileNotFoundError(f"Không tìm thấy {q_path}")
        return np.load(q_path)

    def get_concept_graph(self, fold: Optional[int] = None) -> np.ndarray:
        cur_fold = self.fold if fold is None else fold
        train_folds = set(range(self.num_folds)) - {cur_fold}
        folds_str = "_".join(map(str, sorted(list(train_folds))))
        adj_path = os.path.join(self.data_dir, f"concept_adj_folds_{folds_str}.npy")
        if os.path.exists(adj_path):
            return np.load(adj_path)
        return build_concept_graph(self.train_file, self.num_concepts, self.data_dir, train_folds=train_folds)

    def get_statistics(self) -> Dict[str, any]:
        return {
            "dataset_name": self.dataset_name,
            "num_questions": self.num_questions,
            "num_concepts": self.num_concepts,
            "num_users": self.num_users,
            "seq_len": self.seq_len,
            "fold": self.fold,
        }
