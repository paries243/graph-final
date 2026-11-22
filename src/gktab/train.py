"""Training / evaluation loop reproducing pykt's protocol (train_model.py + evaluate_model.py):

* Adam, no weight decay, fixed lr;
* loss = BCE (double precision) on positions selected by ``smasks``;
* after every epoch: AUC over *all* validation predictions; a new best needs
  ``auc > best + 1e-3``; stop when ``epoch - best_epoch >= 10`` (max 200 epochs);
* the training set is iterated in file order (pykt's DataLoader does not shuffle);
* the best model is evaluated on ``test_sequences`` (and on ``test_window_sequences`` when
  ``eval_window`` is set: 115k windows of 200 steps, i.e. ~30 epochs of forward passes, so it
  is off by default and can be run later from the uploaded best weights).

What differs is speed: all tensors live on the GPU, there is no DataLoader / host round-trip,
and the GKT is the fixed-shape implementation.
"""
from __future__ import annotations

import copy
import random
import time

import numpy as np
import torch
import torch._dynamo
import torch.nn.functional as F
from sklearn import metrics as skm

from .data import Sequences, load_splits, read_data_config
from .models import build_model, count_params


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True  # as pykt.utils.set_seed
        torch.backends.cudnn.benchmark = False


def pick_device(pref: str | None = None) -> torch.device:
    if pref:
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def bce(y, t):
    """pykt computes the loss in float64; MPS has no float64, so fall back to float32 there."""
    dt = torch.float32 if y.device.type == "mps" else torch.float64
    return F.binary_cross_entropy(y.to(dt), t.to(dt))


def forward(model, b, num_c: int):
    if model.model_name == "gkt":
        return model(b.cc, b.cr)  # [B, L-1]
    y = model(b.q, b.r)  # dkt: [B, L-1, C]
    return (y * F.one_hot(b.qshft, num_c)).sum(-1)


@torch.no_grad()
def predict(model, seqs: Sequences, num_c: int, batch_size: int):
    model.eval()
    ys, ts, ss = [], [], []
    for idx, b in seqs.batches(batch_size):
        y = forward(model, b, num_c)
        sel = b.sm
        ys.append(y[sel].float())
        ts.append(b.rshft[sel])
        ss.append(idx.unsqueeze(1).expand_as(sel)[sel])
    y = torch.cat(ys).cpu().numpy()
    t = torch.cat(ts).cpu().numpy()
    s = torch.cat(ss).cpu().numpy()
    return y, t, s


def scores(y: np.ndarray, t: np.ndarray) -> dict:
    return {"auc": float(skm.roc_auc_score(t, y)), "acc": float(np.mean((y >= 0.5) == (t == 1)))}


def _mem_gb(device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 2**30
    return float("nan")


def train_job(cfg: dict, data_dir: str, graph=None, device=None, log=None, splits=None) -> dict:
    """Train one (variant, fold) job. ``log(dict)`` is called once per epoch."""
    device = pick_device(device) if not isinstance(device, torch.device) else device
    set_seed(int(cfg["seed"]))
    num_c = read_data_config(data_dir)["num_c"]
    splits = splits or load_splits(data_dir, int(cfg["fold"]), window=bool(cfg.get("eval_window")))
    splits = {k: v.to(device) for k, v in splits.items()}
    model = build_model(cfg, num_c, graph).to(device)
    if cfg.get("compile") and hasattr(model, "_step"):  # only GKT has a per-step function
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
        model._step = torch.compile(model._step, dynamic=False)  # one graph per batch size / mode
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))
    bs, ebs = int(cfg["batch_size"]), int(cfg.get("eval_batch_size") or cfg["batch_size"])
    max_epochs, patience = int(cfg.get("max_epochs", 200)), int(cfg.get("patience", 10))
    min_delta = float(cfg.get("min_delta", 1e-3))
    gen = torch.Generator(device="cpu").manual_seed(int(cfg["seed"]))

    best_auc, best_epoch, best_state, best_valid = 0.0, -1, None, {}
    t_start = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    n_train = len(splits["train"])
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        order = torch.randperm(n_train, generator=gen).to(device) if cfg.get("shuffle") else None
        loss_sum = torch.zeros((), device=device)
        n_batches = 0
        for _, b in splits["train"].batches(bs, order):
            y = forward(model, b, num_c)
            ys = torch.masked_select(y, b.sm)
            ts = torch.masked_select(b.rshft, b.sm)
            loss = bce(ys, ts)
            if getattr(model, "aux_loss", None) is not None:
                loss = loss + model.aux_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.detach()
            n_batches += 1
        train_loss = float(loss_sum) / max(n_batches, 1)
        t_train = time.time() - t0
        vy, vt, _ = predict(model, splits["valid"], num_c, ebs)
        v = scores(vy, vt)
        improved = v["auc"] > best_auc + min_delta
        if improved:
            best_auc, best_epoch, best_valid = v["auc"], epoch, v
            best_state = copy.deepcopy({k: t.detach().cpu() for k, t in model.state_dict().items()})
        rec = {
            "epoch": epoch, "train/loss": train_loss, "valid/auc": v["auc"], "valid/acc": v["acc"],
            "best/valid_auc": best_auc, "best/epoch": best_epoch, "time/train_epoch_s": t_train,
            "time/epoch_s": time.time() - t0, "gpu/peak_mem_gb": _mem_gb(device),
            "throughput/seq_per_s": n_train / max(t_train, 1e-9),
        }
        if log:
            log(rec)
        if epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)
    preds, summary = {}, {}
    for split in [s for s in ("test", "test_window") if s in splits]:
        y, t, s = predict(model, splits[split], num_c, ebs)
        preds[split] = {"y": y, "t": t, "seq": s}
        for k, val in scores(y, t).items():
            summary[f"{split}/{k}"] = val
    summary.update({
        "valid/best_auc": best_valid.get("auc"), "valid/best_acc": best_valid.get("acc"),
        "best_epoch": best_epoch, "epochs_run": epoch, "time/total_s": time.time() - t_start,
        "n_params": count_params(model), "gpu/peak_mem_gb": _mem_gb(device), "num_c": num_c,
    })
    learned_graph = model.export_graph() if model.model_name == "gkt" else None
    return {"summary": summary, "state_dict": best_state, "preds": preds, "graph": learned_graph, "model": model}
