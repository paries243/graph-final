"""The fast GKT must reproduce pykt's GKT exactly (same weights -> same outputs, gradients and
BatchNorm running statistics).  Dropout is set to 0 so both models are deterministic."""
import copy

import pytest
import torch

from gktab.models.gkt import GKT as FastGKT

pykt_gkt = pytest.importorskip("pykt.models.gkt")

C, H, E = 12, 16, 16
DEV = torch.device(pykt_gkt.device)  # pykt fixes its device globally (cuda when available)


def _inputs(B=5, L=9, seed=0):
    g = torch.Generator().manual_seed(seed)
    c = torch.randint(0, C, (B, L), generator=g)
    r = torch.randint(0, 2, (B, L), generator=g)
    c[-1, 6:] = 0  # pykt padding semantics: padded positions are concept 0 / response 0
    r[-1, 6:] = 0
    return c, r


def _graph(seed=1):
    g = torch.Generator().manual_seed(seed)
    A = torch.rand(C, C, generator=g)
    A[A < 0.5] = 0
    A.fill_diagonal_(0)
    return A


def _pair(B=5, grad_ckpt=False):
    torch.manual_seed(0)
    ref = pykt_gkt.GKT(C, H, E, graph_type="trans", graph=_graph(), dropout=0.0)
    fast = FastGKT(C, H, E, graph=_graph(), dropout=0.0, grad_ckpt=grad_ckpt)
    missing, unexpected = fast.load_state_dict(ref.state_dict(), strict=True)
    assert not missing and not unexpected
    return ref.to(DEV), fast.to(DEV)


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("grad_ckpt", [False, True])
@pytest.mark.parametrize("B", [5, 1])
def test_forward_backward_and_bn_stats_match(training, grad_ckpt, B):
    ref, fast = _pair(grad_ckpt=grad_ckpt)
    ref.train(training)
    fast.train(training)
    c, r = (t.to(DEV) for t in _inputs(B=B))
    y_ref = ref(c, r)
    y_fast = fast(c, r)
    assert y_fast.shape == y_ref.shape == (B, c.shape[1] - 1)
    torch.testing.assert_close(y_fast, y_ref, atol=1e-5, rtol=1e-4)
    if training:
        (y_ref.sum()).backward()
        (y_fast.sum()).backward()
        gref = dict(ref.named_parameters())
        for name, p in fast.named_parameters():
            if p.grad is None:
                assert gref[name].grad is None or gref[name].grad.abs().max() == 0, name
                continue
            torch.testing.assert_close(p.grad, gref[name].grad, atol=1e-5, rtol=1e-4, msg=name)
    sref = ref.state_dict()
    for k, v in fast.state_dict().items():
        if "running" in k or "num_batches" in k:
            torch.testing.assert_close(v.float(), sref[k].float(), atol=1e-5, rtol=1e-4, msg=k)


def test_zero_graph_equals_identity_graph():
    """Section 3.1 of ablation.md: the diagonal is never read, so A=0 and A=I are the same model."""
    torch.manual_seed(0)
    m0 = FastGKT(C, H, E, graph=torch.zeros(C, C), dropout=0.0).eval()
    mi = FastGKT(C, H, E, graph=torch.eye(C), dropout=0.0).eval()
    sd = copy.deepcopy(m0.state_dict())
    sd["graph"] = torch.eye(C)
    mi.load_state_dict(sd)
    c, r = _inputs()
    torch.testing.assert_close(m0(c, r), mi(c, r))
