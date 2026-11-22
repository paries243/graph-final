import numpy as np
import pandas as pd
import pytest
import torch

from gktab.data import csv_to_npz, load_sequences
from gktab.graphs import make_graph, rownorm, transition_counts

C = 7


def _write_seq_csv(path, n=12, L=10, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        ln = int(rng.integers(3, L + 1))
        c = list(rng.integers(0, C, ln)) + [-1] * (L - ln)
        r = list(rng.integers(0, 2, ln)) + [-1] * (L - ln)
        s = [1] * ln + [-1] * (L - ln)
        rows.append({"fold": i % 3, "uid": i, "questions": ",".join(map(str, c)),
                     "concepts": ",".join(map(str, c)), "responses": ",".join(map(str, r)),
                     "selectmasks": ",".join(map(str, s)), "is_repeat": ",".join(["0"] * L)})
    pd.DataFrame(rows).to_csv(path, index=False)


@pytest.mark.parametrize("fmt", ["csv", "npz"])
def test_loader_matches_pykt_ktdataset(tmp_path, fmt):
    pykt_dl = pytest.importorskip("pykt.datasets.data_loader")
    csv = str(tmp_path / "seq.csv")
    _write_seq_csv(csv)
    path = csv
    if fmt == "npz":
        path = str(tmp_path / "seq.npz")
        csv_to_npz(csv, path)
    ref = pykt_dl.KTDataset(csv, ["concepts"], {0, 2})
    ours = load_sequences(path, {0, 2})
    assert len(ours) == len(ref)
    b = ours.batch(torch.arange(len(ours)))
    for i in range(len(ref)):
        d = ref[i]
        assert torch.equal(b.q[i], d["cseqs"].long())
        assert torch.equal(b.qshft[i], d["shft_cseqs"].long())
        assert torch.equal(b.r[i].float(), d["rseqs"].float())
        assert torch.equal(b.rshft[i].float(), d["shft_rseqs"].float())
        assert torch.equal(b.sm[i], d["smasks"])


def test_transition_matches_pykt(tmp_path):
    gu = pytest.importorskip("pykt.models.gkt_utils")
    csv = str(tmp_path / "seq.csv")
    _write_seq_csv(csv, n=30)
    df = pd.read_csv(csv)
    ref = gu.build_transition_graph(df, C).numpy()
    conc = np.array([s.split(",") for s in df["concepts"]], dtype=np.int16)
    ours = rownorm(transition_counts(conc, C))
    np.testing.assert_allclose(ours, ref, atol=1e-6)


def _T(seed=0):
    rng = np.random.default_rng(seed)
    A = rng.random((C, C)) * (rng.random((C, C)) < 0.6)
    np.fill_diagonal(A, 0)
    return rownorm(A)


def test_graph_transforms():
    T = _T()
    nz = np.count_nonzero(T)
    assert np.count_nonzero(make_graph("zero", T, 0)) == 0
    np.testing.assert_allclose(make_graph("trans", T, 0), T, atol=1e-7)
    S = make_graph("sym", T, 0)
    np.testing.assert_allclose(S, S.T)
    P = make_graph("perm", T, 0)
    assert sorted(np.round(P.ravel(), 6)) == sorted(np.round(T.astype(np.float32).ravel(), 6))
    assert not np.allclose(P, make_graph("perm", T, 1))  # different permutation per fold
    np.testing.assert_allclose(make_graph("perm", T, 3), make_graph("perm", T, 3))  # deterministic
    Bn = make_graph("bin", T, 0)
    assert set(np.unique((Bn > 0).sum(1))) <= set(np.unique((T > 0).sum(1)))
    for kind in ("rand", "strong", "weak"):
        G = make_graph(f"drop{kind}50", T, 0)
        assert np.count_nonzero(G) == nz - round(nz * 0.5)
        Grn = make_graph(f"drop{kind}50_rn", T, 0)
        rs = Grn.sum(1)
        assert np.allclose(rs[rs > 0], 1, atol=1e-5)
    kept_strong = make_graph("dropweak50", T, 0)
    kept_weak = make_graph("dropstrong50", T, 0)
    assert kept_strong[kept_strong > 0].min() >= kept_weak[kept_weak > 0].max()
    D = make_graph("dense", T, 0)
    assert np.allclose(D[~np.eye(C, dtype=bool)], 1 / (C - 1))
