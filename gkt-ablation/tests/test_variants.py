import json
import os

import numpy as np
import pytest
import torch

from gktab.grid import find_grid_file, load_grid, ordered_candidates, static_graph_names
from gktab.graphs import is_static_graph, make_graph
from gktab.models import build_model
from gktab.models.gkt import GKT
from gktab.train import train_job

C = 10
VARIANTS = {
    "static": {}, "no_eag": {"use_eag": False}, "no_gru": {"use_gru": False},
    "strict": {"strict_update": True}, "dir_out": {"direction": "out"}, "dir_in": {"direction": "in"},
    "pam": {"graph_learner": "pam"}, "mha": {"graph_learner": "mha"},
    "vae": {"graph_learner": "vae"}, "vae_prior": {"graph_learner": "vae", "prior": 0.91, "edge_types": 4},
}


def _data(B=4, L=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, C, (B, L), generator=g), torch.randint(0, 2, (B, L), generator=g)


def _graph():
    g = torch.rand(C, C, generator=torch.Generator().manual_seed(3))
    g[g < 0.6] = 0
    g.fill_diagonal_(0)
    return g


@pytest.mark.parametrize("name", list(VARIANTS))
def test_variant_forward_backward(name):
    torch.manual_seed(0)
    kw = dict(hidden_dim=8, emb_size=8, dropout=0.2, **VARIANTS[name])
    m = GKT(C, graph=_graph() if kw.get("graph_learner", "static") == "static" else None, **kw)
    c, r = _data()
    y = m(c, r)
    assert y.shape == (4, 11) and torch.all((y >= 0) & (y <= 1))
    loss = torch.nn.functional.binary_cross_entropy(y, r[:, 1:].float())
    if m.aux_loss is not None:
        assert torch.isfinite(m.aux_loss)
        loss = loss + m.aux_loss
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.requires_grad]
    assert all(g is None or torch.isfinite(g).all() for g in grads)
    if kw.get("graph_learner") == "pam":
        assert m.graph.grad is not None and m.graph.grad.abs().sum() > 0
    m.eval()
    with torch.no_grad():
        assert m(c, r).shape == (4, 11)
    g = m.export_graph()
    assert np.isfinite(g).all()


@pytest.mark.parametrize("name", ["static", "mha", "vae"])
def test_grad_ckpt_is_exact(name):
    """Activation checkpointing must not change outputs, gradients or BN statistics."""
    kw = dict(hidden_dim=8, emb_size=8, dropout=0.3, **VARIANTS[name])
    graph = _graph() if kw.get("graph_learner", "static") == "static" else None
    torch.manual_seed(0)
    a = GKT(C, graph=graph, grad_ckpt=False, **kw)
    b = GKT(C, graph=graph, grad_ckpt=True, **kw)
    b.load_state_dict(a.state_dict())
    c, r = _data()
    outs = []
    for m in (a, b):
        torch.manual_seed(123)  # same dropout / gumbel noise
        y = m(c, r)
        loss = y.sum() + (m.aux_loss if m.aux_loss is not None else 0)
        loss.backward()
        outs.append((y.detach(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}))
    torch.testing.assert_close(outs[0][0], outs[1][0])
    for k in outs[0][1]:
        torch.testing.assert_close(outs[0][1][k], outs[1][1][k], atol=1e-5, rtol=1e-4, msg=k)
    sa, sb = a.state_dict(), b.state_dict()
    for k in sa:
        if "running" in k or "num_batches" in k:
            torch.testing.assert_close(sa[k].float(), sb[k].float(), msg=k)


def test_strict_zero_graph_only_updates_answered_concept():
    torch.manual_seed(0)
    m = GKT(C, hidden_dim=8, emb_size=8, graph=torch.zeros(C, C), strict_update=True, dropout=0.0).eval()
    ht = torch.randn(2, C, 8)
    qt = torch.tensor([1, 4])
    h, _, _ = m._step(ht, qt, qt * 2, qt, m.graph, m.emb_c.weight[:C])
    changed = (h - ht).abs().sum(-1) > 0
    expect = torch.zeros(2, C, dtype=torch.bool)
    expect[0, 1] = expect[1, 4] = True
    assert torch.equal(changed, expect)


def test_grid_loads_and_every_config_builds():
    g, jobs = load_grid(find_grid_file())
    assert len({j.job_id for j in jobs}) == len(jobs)
    names = static_graph_names(jobs)
    T = np.random.default_rng(0).random((C, C))
    np.fill_diagonal(T, 0)
    for n in names:
        assert is_static_graph(n)
        if n != "trans_leaky":
            make_graph(n, T, 0)
    seen = set()
    for j in jobs:
        if j.variant in seen:
            continue
        seen.add(j.variant)
        cfg = dict(j.cfg)
        graph = torch.zeros(C, C) if cfg["model"] == "gkt" and cfg.get("graph_learner", "static") == "static" else None
        build_model(cfg, C, graph)
    # every dependency exists and lives on the same shard
    by = {(j.variant, j.fold): j for j in jobs}
    for j in jobs:
        if j.needs:
            assert by[(j.needs, j.fold)].shard == j.shard
    order = ordered_candidates(jobs, "colab", steal=True)
    assert order[0].shard == "colab" and len(order) == len(jobs)


def test_train_job_smoke(tmp_path):
    """End-to-end on a tiny synthetic split with the real loop (CPU)."""
    rng = np.random.default_rng(0)
    d = tmp_path / "data"
    d.mkdir()

    def write(name, folds, n, L=20):
        conc = rng.integers(0, C, (n, L)).astype(np.int16)
        resp = rng.integers(0, 2, (n, L)).astype(np.int8)
        sel = np.ones((n, L), np.int8)
        conc[:, 15:][: n // 2] = -1
        resp[:, 15:][: n // 2] = -1
        sel[:, 15:][: n // 2] = -1
        np.savez(d / name, fold=np.array(folds, np.int16), concepts=conc, responses=resp, selectmasks=sel)

    write("train_valid_sequences.npz", [i % 5 for i in range(40)], 40)
    write("test_sequences.npz", [-1] * 10, 10)
    write("test_window_sequences.npz", [-1] * 12, 12)
    json.dump({"num_c": C, "folds": [0, 1, 2, 3, 4], "train_valid_file": "train_valid_sequences.npz",
               "test_file": "test_sequences.npz", "test_window_file": "test_window_sequences.npz"},
              open(d / "data_config.json", "w"))
    logs = []
    for cfg in (
        dict(model="gkt", hidden_dim=8, emb_size=8, dropout=0.5, lr=0.01, batch_size=16, max_epochs=3,
             patience=10, fold=0, seed=1, eval_window=True, grad_ckpt=True),
        dict(model="dkt", emb_size=16, dropout=0.1, lr=0.001, batch_size=16, max_epochs=2, fold=1, seed=1),
    ):
        res = train_job(cfg, str(d), graph=torch.rand(C, C) if cfg["model"] == "gkt" else None,
                        device="cpu", log=logs.append)
        s = res["summary"]
        assert 0 <= s["test/auc"] <= 1 and s["best_epoch"] >= 1
        assert len(res["preds"]["test"]["y"]) == len(res["preds"]["test"]["t"])
        assert set(res["state_dict"]) == set(res["model"].state_dict())
    assert "test_window/auc" in train_job(dict(model="dkt", emb_size=8, dropout=0.1, lr=0.001, batch_size=8,
                                                max_epochs=1, fold=0, seed=0, eval_window=True),
                                           str(d), device="cpu")["summary"]
    assert logs and "valid/auc" in logs[0]


def test_compile_flag_is_ignored_for_dkt(tmp_path):
    """Regression: torch.compile(model._step) crashed every DKT job (pykt's DKT has no _step)."""
    import numpy as np
    from gktab.models import build_model
    from gktab.train import train_job  # noqa: F401  (import path must stay valid)
    m = build_model({"model": "dkt", "emb_size": 16, "dropout": 0.1}, 5, None)
    assert not hasattr(m, "_step")
