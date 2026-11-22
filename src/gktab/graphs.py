"""Static concept graphs for the ablation grid.

Every graph is built per fold from the *training folds only* (the validation fold and the
test set are never seen), except ``trans_leaky`` which reproduces pykt's original builder
(``get_gkt_graph``: all train/valid folds + test) to measure the effect of that leak.

Graph names understood by :func:`make_graph`::

    trans                 row-normalised transition counts (train folds)
    trans_leaky           pykt original (train+valid+test)
    zero                  no edges (== identity, the diagonal is never read by GKT)
    dense                 1/(C-1) everywhere off-diagonal (pykt build_dense_graph)
    perm                  trans with concepts relabelled by a random permutation
    sym                   (T + T^T) / 2
    bin                   row-normalised 0/1 support of T
    droprand{p}[_rn]      drop p% of non-zero edges uniformly at random
    dropstrong{p}[_rn]    drop the p% strongest non-zero edges
    dropweak{p}[_rn]      drop the p% weakest non-zero edges
                          (_rn = re-normalise rows afterwards; default keeps the raw weights)

The ``dkt`` graph (Piech et al. eq. 4) depends on a trained DKT and is built in
:func:`dkt_influence_graph` at run time.
"""
from __future__ import annotations

import os
import re
import zlib

import numpy as np

STATIC_GRAPHS = {"trans", "trans_leaky", "zero", "dense", "perm", "sym", "bin"}
_DROP = re.compile(r"^drop(rand|strong|weak)(\d+)(_rn)?$")


def is_static_graph(name: str) -> bool:
    return name in STATIC_GRAPHS or bool(_DROP.match(name))


def transition_counts(concepts: np.ndarray, num_c: int) -> np.ndarray:
    """Same counting as pykt ``build_transition_graph``: consecutive pairs within each sequence
    row (padding -1 only occurs at the end of a row)."""
    a, b = concepts[:, :-1].astype(np.int64), concepts[:, 1:].astype(np.int64)
    ok = (a != -1) & (b != -1)
    A = np.zeros((num_c, num_c))
    np.add.at(A, (a[ok], b[ok]), 1)
    np.fill_diagonal(A, 0)
    return A


def rownorm(A: np.ndarray) -> np.ndarray:
    r = A.sum(1, keepdims=True)
    return np.divide(A, r, out=np.zeros_like(A, dtype=np.float64), where=r > 0)


def _seed(name: str, fold: int) -> int:
    return zlib.crc32(f"{name}|{fold}".encode()) & 0x7FFFFFFF


def make_graph(name: str, T: np.ndarray, fold: int, leaky_T: np.ndarray | None = None) -> np.ndarray:
    """Return a float32 [C, C] graph. ``T`` is the row-normalised train-fold transition graph."""
    C = T.shape[0]
    rng = np.random.default_rng(_seed(name, fold))
    if name == "trans":
        G = T
    elif name == "trans_leaky":
        assert leaky_T is not None
        G = leaky_T
    elif name == "zero":
        G = np.zeros_like(T)
    elif name == "dense":
        G = np.full((C, C), 1.0 / (C - 1))
        np.fill_diagonal(G, 0)
    elif name == "perm":
        P = rng.permutation(C)
        G = T[P][:, P]
    elif name == "sym":
        G = (T + T.T) / 2
    elif name == "bin":
        G = rownorm((T > 0).astype(np.float64))
    elif m := _DROP.match(name):
        kind, p, rn = m.group(1), int(m.group(2)), bool(m.group(3))
        G = T.copy()
        nz = np.flatnonzero(G)
        k = int(round(len(nz) * p / 100))
        if kind == "rand":
            drop = rng.choice(nz, size=k, replace=False)
        else:
            order = nz[np.argsort(G.flat[nz], kind="stable")]  # ascending weight
            drop = order[-k:] if kind == "strong" else order[:k]
            if k == 0:
                drop = order[:0]
        G.flat[drop] = 0
        if rn:
            G = rownorm(G)
    else:
        raise ValueError(f"unknown graph {name!r}")
    G = np.asarray(G, dtype=np.float32)
    np.fill_diagonal(G, 0)
    return G


def build_fold_graphs(data_dir: str, names, out_dir: str) -> list[str]:
    """Write ``out_dir/f{fold}/{name}.npz`` (key ``matrix``) for every fold and graph name."""
    from .data import read_arrays, read_data_config

    cfg = read_data_config(data_dir)
    num_c = cfg["num_c"]
    tv = read_arrays(os.path.join(data_dir, cfg["train_valid_file"]))
    test = read_arrays(os.path.join(data_dir, cfg["test_file"]))
    leaky = rownorm(transition_counts(np.concatenate([tv["concepts"], test["concepts"]]), num_c))
    written = []
    for fold in cfg["folds"]:
        T = rownorm(transition_counts(tv["concepts"][tv["fold"] != fold], num_c))
        os.makedirs(os.path.join(out_dir, f"f{fold}"), exist_ok=True)
        for name in sorted(set(names)):
            path = os.path.join(out_dir, f"f{fold}", f"{name}.npz")
            np.savez_compressed(path, matrix=make_graph(name, T, fold, leaky_T=leaky))
            written.append(path)
    return written


def load_graph(graphs_dir: str, name: str, fold: int) -> np.ndarray:
    return np.load(os.path.join(graphs_dir, f"f{fold}", f"{name}.npz"))["matrix"]


def dkt_influence_graph(dkt, num_c: int, device) -> np.ndarray:
    """Piech et al. (2015) eq. 4: J_ij = y(j | i answered correctly) / sum_k y(j | k)."""
    import torch

    dkt.eval()
    with torch.no_grad():
        q = torch.arange(num_c, device=device).unsqueeze(1)
        Y = dkt(q, torch.ones_like(q))[:, 0, :]  # [C, C]: row i = prediction after answering i correctly
    J = (Y / Y.sum(0, keepdim=True)).cpu().numpy().astype(np.float32)
    np.fill_diagonal(J, 0)
    return J
