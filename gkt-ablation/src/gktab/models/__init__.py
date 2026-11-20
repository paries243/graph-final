from __future__ import annotations

import torch

from .gkt import GKT

GKT_KEYS = ("hidden_dim", "emb_size", "graph_learner", "dropout", "use_eag", "use_gru", "strict_update",
            "direction", "edge_types", "attn_dim", "vae_hidden", "tau", "factor", "prior", "vae_var", "grad_ckpt")


def build_model(cfg: dict, num_c: int, graph=None) -> torch.nn.Module:
    if cfg["model"] == "gkt":
        kw = {k: cfg[k] for k in GKT_KEYS if k in cfg}
        return GKT(num_c, graph=graph, **kw)
    if cfg["model"] == "dkt":
        from pykt.models.dkt import DKT  # frozen pykt implementation, unchanged
        return DKT(num_c, cfg["emb_size"], dropout=cfg["dropout"])
    raise ValueError(cfg["model"])


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
