"""Dashboard inference must reproduce the models used in evaluation."""
import json
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "dashboard"))
import core  # noqa: E402
from gktab.models.gkt import GKT  # noqa: E402

C = 6


def _graph():
    A = np.random.default_rng(0).random((C, C))
    np.fill_diagonal(A, 0)
    return A / A.sum(1, keepdims=True)


def _bundle(tmp_path):
    concepts = -np.ones((3, 8), dtype=np.int16)
    responses = -np.ones((3, 8), dtype=np.int8)
    concepts[0], responses[0] = [0, 1, 2, 1, 3, 4, 5, 0], [1, 0, 1, 1, 0, 1, 0, 1]
    concepts[1, :3], responses[1, :3] = [5, 2, 5], [1, 1, 0]
    concepts[2, :4], responses[2, :4] = [3, 3, 1, 0], [0, 1, 1, 0]
    np.savez(tmp_path / "test.npz", student=np.array([0, 0, 1], dtype=np.int16),
             segment=np.array([0, 1, 0], dtype=np.int8), concepts=concepts, responses=responses)
    (tmp_path / "concepts.json").write_text(json.dumps(
        [{"id": i, "name": f"c{i}", "train_n": 10, "train_rate": 0.5} for i in range(C)]))
    (tmp_path / "manifest.json").write_text(json.dumps({"fold": 0, "demo": True}))
    torch.manual_seed(0)
    gkt = GKT(C, hidden_dim=8, emb_size=8, graph=_graph())
    os.makedirs(tmp_path / "models" / "trans")
    torch.save({"state_dict": gkt.state_dict(), "summary": {"test/auc": 0.7},
                "config": {"model": "gkt", "hidden_dim": 8, "emb_size": 8, "dropout": 0.5}},
               tmp_path / "models" / "trans" / "f0.pt")
    return core.Bundle(str(tmp_path))


def test_gkt_trace_matches_forward():
    torch.manual_seed(1)
    m = GKT(C, hidden_dim=8, emb_size=8, graph=_graph()).eval()
    c, r = torch.randint(0, C, (4, 12)), torch.randint(0, 2, (4, 12))
    with torch.no_grad():
        y = m(c, r)
    P = core.trace(m, c, r)
    assert torch.allclose(P[:, :-1].gather(2, c[:, 1:].unsqueeze(-1)).squeeze(-1), y, atol=1e-6)


def test_dkt_matches_pykt():
    from pykt.models.dkt import DKT
    torch.manual_seed(2)
    ref = DKT(C, 16, dropout=0.1).eval()
    m = core.DKT(C, 16, 0.1)
    m.load_state_dict(ref.state_dict())
    c, r = torch.randint(0, C, (3, 9)), torch.randint(0, 2, (3, 9))
    with torch.no_grad():
        assert torch.equal(core.trace(m, c, r), ref(c, r))


def test_padding_does_not_change_real_steps(tmp_path):
    b = _bundle(tmp_path)
    model, _ = core.load_model(b, "trans")
    together = core.trace_student(model, b, 0)
    for i, (ci, ri) in enumerate(b.segments(0)):
        alone = core.trace(model, torch.from_numpy(ci)[None], torch.from_numpy(ri)[None])[0].numpy()
        assert np.allclose(together[i], alone, atol=1e-6)


def test_prediction_does_not_use_current_answer(tmp_path):
    b = _bundle(tmp_path)
    model, _ = core.load_model(b, "trans")
    c, r = b.segments(0)[0]
    flipped = r.copy()
    flipped[5] = 1 - flipped[5]
    run = lambda a: core.trace(model, torch.from_numpy(c)[None], torch.from_numpy(a)[None])[0].numpy()
    p, q = run(r), run(flipped)
    init = core.initial_probability(model)
    assert core.predictions_before(p, c, init)[5] == pytest.approx(core.predictions_before(q, c, init)[5])
    assert core.predictions_before(p, c, init)[6] != pytest.approx(core.predictions_before(q, c, init)[6])


def test_status_and_attempts_follow_the_selected_step(tmp_path):
    b = _bundle(tmp_path)
    s = core.concept_status(b, 0, 1, 1)
    assert s[5] == core.SEEN and s[2] == core.SEEN        # both in the current segment
    assert s[0] == core.EARLIER_SEGMENT
    s0 = core.concept_status(b, 0, 0, 1)
    assert s0[2] == core.NOT_SEEN                         # answered later, not yet at this step
    assert core.attempts_until(b, 0, 1, 2, 5) == (3, 1)


def test_app_renders(tmp_path, monkeypatch):
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    _bundle(tmp_path)
    monkeypatch.setenv("GKT_BUNDLE", str(tmp_path))
    at = AppTest.from_file(os.path.join(os.path.dirname(__file__), "..", "dashboard", "app.py"), default_timeout=30).run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception and at.session_state["step"] == 6
