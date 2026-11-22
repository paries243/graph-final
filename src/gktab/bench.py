"""Measure time and memory of one training step (forward + backward, L=200) per configuration."""
from __future__ import annotations

import time

import torch
import torch._dynamo
import torch.nn.functional as F

from .models import build_model
from .train import bce


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _alloc(device) -> float:
    if device.type == "cuda":
        return torch.cuda.memory_allocated(device)
    if device.type == "mps":
        return torch.mps.current_allocated_memory()
    return float("nan")


def bench_one(cfg: dict, batch_size: int, device, num_c: int = 102, L: int = 200, reps: int = 3) -> dict:
    """Returns seconds per training batch and memory in GiB.

    ``peak_gb`` is the CUDA peak (exact); on MPS ``act_gb`` (memory held after forward, i.e.
    parameters + saved activations) is reported instead, which is a close lower bound."""
    torch.manual_seed(0)
    g = torch.rand(num_c, num_c)
    g[g < 0.8] = 0
    model = build_model(cfg, num_c, g).to(device).train()
    if cfg.get("compile"):
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
        model._step = torch.compile(model._step, dynamic=False)  # one graph per batch size / mode
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    c = torch.randint(0, num_c, (batch_size, L), device=device)
    r = torch.randint(0, 2, (batch_size, L), device=device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    base = _alloc(device)
    times, act = [], float("nan")
    for i in range(reps + 1):
        _sync(device)
        t0 = time.time()
        if model.model_name == "gkt":
            y = model(c, r)
        else:
            y = (model(c[:, :-1], r[:, :-1]) * F.one_hot(c[:, 1:], num_c)).sum(-1)
        loss = bce(y, r[:, 1:])
        if getattr(model, "aux_loss", None) is not None:
            loss = loss + model.aux_loss
        if i == 0:
            _sync(device)
            act = (_alloc(device) - base) / 2**30
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        _sync(device)
        if i > 0:  # first iteration is warm-up (allocator, cuDNN, compile)
            times.append(time.time() - t0)
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else float("nan")
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"batch_size": batch_size, "s_per_batch": sum(times) / len(times), "act_gb": act, "peak_gb": peak,
            "seq_per_s": batch_size / (sum(times) / len(times))}
