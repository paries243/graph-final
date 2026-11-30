"""Worker scheduling with W&B mocked out."""
import argparse

import pytest

from gktab import grid, wandb_io


def _args(tmp_path, **kw):
    a = dict(grid=grid.find_grid_file(), entity="e", project="p", cache=str(tmp_path), shard="molab", steal=False,
             tiers=None, variants=None, folds=None, grad_ckpt="auto", mem_fraction=1.0, max_attempts=3,
             max_wait_min=0, platform="test", device="cpu", compile=False, worker_id=0)
    a.update(kw)
    return argparse.Namespace(**a)

def test_missing_explicit_grid_does_not_fall_back_to_default(tmp_path):
    missing = tmp_path / "missing-grid.yaml"

    with pytest.raises(FileNotFoundError) as exc_info:
        grid.find_grid_file(str(missing))
    assert exc_info.value.filename == str(missing)


def _mock(monkeypatch, state, fail=()):
    calls = []

    def runs_by_job(path, prefix):
        return {k: [dict(v)] for k, v in state.items()}

    def run_one(job, args, path, data_dir, graphs_dir):
        calls.append(job.job_id)
        if job.job_id in fail:
            state[job.job_id] = {"id": "x", "state": "failed", "created": "", "done": False}
            raise RuntimeError("boom")
        state[job.job_id] = {"id": "x", "state": "finished", "created": "", "done": True}
        return "done"

    monkeypatch.setattr(wandb_io, "runs_by_job", runs_by_job)
    monkeypatch.setattr(wandb_io, "project_path", lambda e, p: "e/p")
    monkeypatch.setattr(grid, "run_one", run_one)
    return calls


def test_dependencies_order_and_skip_states(tmp_path, monkeypatch):
    state = {"v1-dkt-f1": {"id": "a", "state": "running", "created": "", "done": False},   # taken elsewhere
             "v1-trans-f0": {"id": "b", "state": "finished", "created": "", "done": True}}  # already done
    calls = _mock(monkeypatch, state)
    grid.worker_main(_args(tmp_path, variants=["trans", "dkt", "dkt_graph"], folds=[0, 1]))
    assert "v1-trans-f0" not in calls and "v1-dkt-f1" not in calls
    assert calls.index("v1-dkt-f0") < calls.index("v1-dkt_graph-f0")
    assert "v1-dkt_graph-f1" not in calls  # its DKT is still running on another platform
    assert calls[0] == "v1-trans-f1"       # tier/order/fold ordering


def test_steal_takes_other_shard_from_the_end(tmp_path, monkeypatch):
    calls = _mock(monkeypatch, {})
    grid.worker_main(_args(tmp_path, shard="colab", steal=True, variants=["zero", "trans"], folds=[0, 1]))
    assert calls[:2] == ["v1-zero-f0", "v1-zero-f1"]
    assert calls[2:] == ["v1-trans-f1", "v1-trans-f0"]


def test_failed_job_is_not_retried_forever(tmp_path, monkeypatch):
    calls = _mock(monkeypatch, {}, fail={"v1-zero-f0"})
    grid.worker_main(_args(tmp_path, shard="colab", variants=["zero"], folds=[0, 1]))
    assert calls.count("v1-zero-f0") == 1 and "v1-zero-f1" in calls


def test_grad_ckpt_policy():
    cfg = {"model": "gkt", "batch_size": 64, "hidden_dim": 64, "emb_size": 64}
    assert grid.decide_grad_ckpt(cfg, "auto", budget_gb=15 * 0.9 / 2)          # Colab T4, 2 workers
    assert not grid.decide_grad_ckpt(cfg, "auto", budget_gb=40 * 0.9 / 3)      # 40 GB, 3 workers
    c128 = {**cfg, "batch_size": 128, "compile": True}
    assert not grid.decide_grad_ckpt(c128, "auto", budget_gb=15 * 0.9)         # T4, 1 worker, compiled
    assert grid.decide_grad_ckpt(c128, "auto", budget_gb=15 * 0.9 / 2)         # T4, 2 workers
    assert not grid.decide_grad_ckpt(c128, "auto", budget_gb=96 * 0.9 / 3)     # molab 96 GB, 3 workers
    assert grid.decide_grad_ckpt({**cfg, "graph_learner": "vae"}, "auto", budget_gb=12)
    assert not grid.decide_grad_ckpt({"model": "dkt", "batch_size": 256}, "auto", budget_gb=1)
    assert grid.decide_grad_ckpt(cfg, "on", 100) and not grid.decide_grad_ckpt(cfg, "off", 1)
