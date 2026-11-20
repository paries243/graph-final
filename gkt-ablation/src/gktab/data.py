"""Dataset preparation (through the frozen pykt commit) and GPU-resident sequence tensors.

Preprocessing and the train/test + 5-fold split are delegated to pykt unchanged, so the
splits are identical to the ones behind pykt's published numbers (pykt shuffles with a fixed
``random_state=1024``).

Sequences are kept with pykt's exact ``KTDataset`` semantics: ``c[:-1] * mask`` etc., which
means padded positions become concept 0 / response 0 rather than -1.  GKT in pykt therefore
never sees a ``-1`` and its ``qt_mask`` is always all-True; the fast GKT relies on that.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

PYKT_COMMIT = "ccbaf37b07e3e7ff7b2415475b2faacb967d54ea"
RAW_NAME = "anonymized_full_release_competition_dataset.csv"
DATASET = "assist2017"
# files kept in the processed-data artifact (concept-level protocol only).  pykt's CSVs are
# converted to compact .npz (test_window_sequences.csv alone is ~1 GB as text).
SEQ_FILES = {"train_valid_file": "train_valid_sequences", "test_file": "test_sequences",
             "test_window_file": "test_window_sequences"}
KEEP_FILES = ["data_config.json", "keyid2idx.json"] + [f"{v}.npz" for v in SEQ_FILES.values()]


def preprocess_assist2017(raw_csv: str, out_dir: str, min_seq_len: int = 3, maxlen: int = 200,
                          kfold: int = 5) -> dict:
    """Run pykt's assist2017 preprocessing + concept-level split into ``out_dir``."""
    from pykt.preprocess.assist2017_preprocess import read_data_from_csv
    from pykt.preprocess.split_datasets import main as split_concept

    os.makedirs(out_dir, exist_ok=True)
    data_txt = os.path.join(out_dir, "data.txt")
    read_data_from_csv(raw_csv, data_txt)
    configf = os.path.join(out_dir, "pykt_data_config.json")
    open(configf, "w").close()  # pykt's write_config expects an existing (possibly empty) file
    split_concept(out_dir, data_txt, DATASET, configf, min_seq_len, maxlen, kfold)
    with open(configf) as f:
        cfg = json.load(f)[DATASET]
    cfg.update(dpath=".", pykt_commit=PYKT_COMMIT, dataset=DATASET)
    for key, stem in SEQ_FILES.items():
        csv_to_npz(os.path.join(out_dir, cfg[key]), os.path.join(out_dir, f"{stem}.npz"))
        cfg[key] = f"{stem}.npz"
    with open(os.path.join(out_dir, "data_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    # drop everything the concept-level protocol does not need
    for name in os.listdir(out_dir):
        if name not in KEEP_FILES:
            os.remove(os.path.join(out_dir, name))
    return cfg


def read_data_config(data_dir: str) -> dict:
    with open(os.path.join(data_dir, "data_config.json")) as f:
        return json.load(f)


def _parse(col: pd.Series, dtype) -> np.ndarray:
    return np.array([s.split(",") for s in col], dtype=dtype)


def csv_to_npz(csv_path: str, npz_path: str) -> None:
    """pykt sequence CSV -> npz with fold, concepts (int16), responses / selectmasks (int8)."""
    df = pd.read_csv(csv_path, usecols=["fold", "concepts", "responses", "selectmasks"])
    np.savez_compressed(npz_path, fold=df["fold"].to_numpy(np.int16), concepts=_parse(df["concepts"], np.int16),
                        responses=_parse(df["responses"], np.int8), selectmasks=_parse(df["selectmasks"], np.int8))


def read_arrays(path: str, folds=None) -> dict:
    """Load a sequences file (.npz or pykt .csv) as int arrays, optionally filtered by fold."""
    if path.endswith(".npz"):
        z = np.load(path)
        d = {k: z[k] for k in ("fold", "concepts", "responses", "selectmasks")}
    else:
        df = pd.read_csv(path)
        d = {"fold": df["fold"].to_numpy(), "concepts": _parse(df["concepts"], np.int16),
             "responses": _parse(df["responses"], np.int8), "selectmasks": _parse(df["selectmasks"], np.int8)}
    if folds is not None:
        keep = np.isin(d["fold"], list(folds))
        d = {k: v[keep] for k, v in d.items()}
    return d


@dataclass
class Sequences:
    """Raw sequences (``-1`` padded) plus pykt's masks.

    cseq, rseq: [N, L]   concept / response ids, -1 = padding (stored as int16 / int8)
    m:          [N, L-1] pykt ``masks``  (both t and t+1 are real)
    sm:         [N, L-1] pykt ``smasks`` (position t+1 is scored)
    """

    cseq: torch.Tensor
    rseq: torch.Tensor
    m: torch.Tensor
    sm: torch.Tensor

    def __len__(self) -> int:
        return self.cseq.shape[0]

    def to(self, device) -> "Sequences":
        return Sequences(*(t.to(device) for t in (self.cseq, self.rseq, self.m, self.sm)))

    def batch(self, idx) -> "Batch":
        c, r, m = self.cseq[idx].long(), self.rseq[idx].long(), self.m[idx]
        mi = m.long()
        # pykt KTDataset.__getitem__: seqs = x[:-1] * mask, shft = x[1:] * mask
        q, qshft = c[:, :-1] * mi, c[:, 1:] * mi
        rr, rshft = r[:, :-1] * mi, r[:, 1:] * mi
        return Batch(q=q, r=rr, qshft=qshft, rshft=rshft, sm=self.sm[idx])

    def batches(self, batch_size: int, order: torch.Tensor | None = None):
        n = len(self)
        idx_all = torch.arange(n, device=self.cseq.device) if order is None else order
        for s in range(0, n, batch_size):
            yield idx_all[s:s + batch_size], self.batch(idx_all[s:s + batch_size])


@dataclass
class Batch:
    q: torch.Tensor
    r: torch.Tensor
    qshft: torch.Tensor
    rshft: torch.Tensor
    sm: torch.Tensor

    @property
    def cc(self) -> torch.Tensor:  # pykt model_forward: cat(c[:, 0:1], cshft)
        return torch.cat([self.q[:, :1], self.qshft], dim=1)

    @property
    def cr(self) -> torch.Tensor:
        return torch.cat([self.r[:, :1], self.rshft], dim=1)


def load_sequences(path: str, folds) -> Sequences:
    d = read_arrays(path, folds)
    c, r, s = d["concepts"], d["responses"], d["selectmasks"]
    m = (c[:, :-1] != -1) & (c[:, 1:] != -1)
    sm = s[:, 1:] != -1
    return Sequences(torch.from_numpy(c), torch.from_numpy(r), torch.from_numpy(m), torch.from_numpy(sm))


def load_splits(data_dir: str, fold: int, window: bool = False) -> dict[str, Sequences]:
    cfg = read_data_config(data_dir)
    tv = os.path.join(data_dir, cfg["train_valid_file"])
    folds = set(cfg["folds"])
    out = {
        "train": load_sequences(tv, folds - {fold}),
        "valid": load_sequences(tv, {fold}),
        "test": load_sequences(os.path.join(data_dir, cfg["test_file"]), {-1}),
    }
    if window:
        out["test_window"] = load_sequences(os.path.join(data_dir, cfg["test_window_file"]), {-1})
    return out
