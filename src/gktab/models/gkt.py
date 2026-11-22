"""Fixed-shape GKT with ablation switches and PAM / MHA / VAE graph learners.

Numerically equivalent to ``pykt.models.gkt.GKT`` (pykt commit ccbaf37) for static graphs:
parameter names are identical, so a pykt ``state_dict`` loads directly (see tests/test_parity.py).
Differences from pykt are purely about speed:

* no boolean-mask indexing per time step (pykt's mask is always all-True because KTDataset
  turns padding into concept 0), so every step has static shapes and no host sync;
* embeddings are looked up directly instead of ``one_hot @ weight``;
* the first linear layer of the neighbour MLPs is split into its "self" and "neighbour"
  halves, so the ``[B, C, 2(H+E)]`` concatenation is never materialised;
* only the logit of the next concept is computed;
* optional per-step activation checkpointing (``grad_ckpt``) trades ~30% compute for a
  ~10x smaller activation footprint, without changing results (BatchNorm running statistics
  are not double-counted during recomputation).

Ablation switches (all default to the pykt behaviour):

* ``use_eag``       erase-add gate on/off (B1)
* ``use_gru``       GRU update on/off; off means h_{t+1} = m_{t+1} (B2)
* ``strict_update`` only the answered concept and its graph neighbours change state (C1)
* ``direction``     "both" | "out" (A[i,k] with f_neighbor_list[0]) | "in" (A[k,i] with [1]) (A4)
* ``graph_learner`` "static" | "pam" | "mha" | "vae"

MHA and VAE are ports of jhljx/GKT (models.py, layers.py), vectorised to dense [C, C] form.
Faithfulness notes:
* MHA: as in jhljx, the softmax is taken over *heads* (dim=0) and only the outgoing row of
  the answered concept is used; messages are averaged over heads.  The attention matrix only
  depends on concept embeddings, so it is computed once per forward pass; dropout is applied
  per step to the gathered rows.
* VAE: at every step the edge set is {(i, j): i != j and (i or j) answered by someone in the
  batch}, exactly as jhljx's ``_get_edges``; BatchNorm statistics in the encoder are taken
  over that edge set only.  jhljx stores edge (send i -> rec j) at ``graphs[k][j, i]`` (its
  ``_get_graph`` receives sp_send/sp_rec swapped); this is reproduced.  The sparsity prior
  is generalised to K edge types as [p0, (1-p0)/(K-1), ...] (jhljx hard-codes K=4, p0=0.91).
"""
from __future__ import annotations

import contextlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# --------------------------------------------------------------------------- checkpoint-aware BN
_RECOMPUTING = False


@contextlib.contextmanager
def _recompute_flag():
    global _RECOMPUTING
    prev, _RECOMPUTING = _RECOMPUTING, True
    try:
        yield
    finally:
        _RECOMPUTING = prev


def _ckpt_context():
    return contextlib.nullcontext(), _recompute_flag()


class BatchNorm1d(nn.BatchNorm1d):
    """BatchNorm1d with an optional row mask, which never updates running stats while an
    activation-checkpointed step is being recomputed."""

    def forward(self, x, mask=None):  # x: [N, D], mask: [N] bool or None
        if not self.training:
            return super().forward(x)
        if mask is None:
            if _RECOMPUTING:  # same op & saved tensors as forward, but update throw-away copies
                return F.batch_norm(x, self.running_mean.clone(), self.running_var.clone(), self.weight,
                                    self.bias, True, self.momentum, self.eps)
            return super().forward(x)
        w = mask.to(x.dtype).unsqueeze(-1)
        n = w.sum()
        mean = (x * w).sum(0) / n
        var = ((x - mean) ** 2 * w).sum(0) / n
        y = (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias
        if not _RECOMPUTING:
            with torch.no_grad():
                mom = self.momentum
                self.num_batches_tracked.add_(1)
                self.running_mean.mul_(1 - mom).add_(mom * mean)
                self.running_var.mul_(1 - mom).add_(mom * var * n / (n - 1).clamp_min(1))
        return y


class MLP(nn.Module):
    """Two-layer ReLU MLP + BatchNorm, identical to pykt/jhljx ``MLP``.

    ``forward_parts`` evaluates ``MLP(cat(parts, -1))`` without materialising the concat:
    fc1 is applied piecewise and the pieces are broadcast-added.
    """

    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.0, bias=True):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim, bias=bias)
        self.fc2 = nn.Linear(hidden_dim, output_dim, bias=bias)
        self.norm = BatchNorm1d(output_dim)
        self.dropout = dropout
        self.output_dim = output_dim
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight.data)
                m.bias.data.fill_(0.1)
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _tail(self, x, mask):
        x = F.relu(x)
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.relu(self.fc2(x))
        if x.numel() == self.output_dim or x.numel() == 0:  # pykt skips BN for a single row
            return x
        shape = x.shape
        y = self.norm(x.reshape(-1, shape[-1]), None if mask is None else mask.reshape(-1))
        return y.reshape(shape)

    def forward(self, x, mask=None):
        return self._tail(self.fc1(x), mask)

    def forward_parts(self, parts, mask=None):
        W, b = self.fc1.weight, self.fc1.bias
        h, off = None, 0
        for p in parts:
            d = p.shape[-1]
            t = F.linear(p, W[:, off:off + d])
            h = t if h is None else h + t
            off += d
        assert off == W.shape[1]
        if b is not None:
            h = h + b
        return self._tail(h, mask)


class EraseAddGate(nn.Module):
    def __init__(self, feature_dim, num_c, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.rand(num_c))
        stdv = 1.0 / math.sqrt(self.weight.size(0))
        self.weight.data.uniform_(-stdv, stdv)
        self.erase = nn.Linear(feature_dim, feature_dim, bias=bias)
        self.add = nn.Linear(feature_dim, feature_dim, bias=bias)

    def forward(self, x):  # [B, C, H]
        w = self.weight.unsqueeze(1)
        erase_gate = torch.sigmoid(self.erase(x))
        tmp_x = x - w * erase_gate * x
        return tmp_x + w * torch.tanh(self.add(x))


# --------------------------------------------------------------------------- graph learners
class MultiHeadAttention(nn.Module):
    def __init__(self, n_head, num_c, input_dim, d_k, dropout=0.0):
        super().__init__()
        self.n_head, self.num_c, self.d_k, self.dropout = n_head, num_c, d_k, dropout
        self.w_qs = nn.Linear(input_dim, n_head * d_k, bias=False)
        self.w_ks = nn.Linear(input_dim, n_head * d_k, bias=False)
        self.temperature = d_k ** 0.5

    def full(self, emb):  # emb [C, E] -> [K, C, C]
        C = emb.shape[0]
        q = self.w_qs(emb).view(C, self.n_head, self.d_k).transpose(0, 1)
        k = self.w_ks(emb).view(C, self.n_head, self.d_k).transpose(0, 1)
        attn = torch.matmul(q / self.temperature, k.transpose(1, 2))
        eye = torch.eye(C, dtype=torch.bool, device=emb.device)
        attn = attn.masked_fill(eye, -1e9)
        return F.softmax(attn, dim=0)  # over heads, as in jhljx ("dim=0 is better")

    def rows(self, attn, qt):  # -> [K, B, C]
        return F.dropout(attn[:, qt, :], self.dropout, training=self.training)


def _pairs(x):
    """(sender i, receiver j) parts for a dense [C, C] edge grid."""
    return [x.unsqueeze(1), x.unsqueeze(0)]


class MLPEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, factor=True, dropout=0.0, bias=True):
        super().__init__()
        self.factor = factor
        self.mlp = MLP(input_dim * 2, hidden_dim, hidden_dim, dropout=dropout, bias=bias)
        self.mlp2 = MLP(hidden_dim, hidden_dim, hidden_dim, dropout=dropout, bias=bias)
        self.mlp3 = MLP(hidden_dim * (3 if factor else 2), hidden_dim, hidden_dim, dropout=dropout, bias=bias)
        self.fc_out = nn.Linear(hidden_dim, output_dim)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight.data)
                m.bias.data.fill_(0.1)

    def forward(self, x, M):  # x [C, D], M [C, C] bool (edge i -> j present)
        C = x.shape[0]
        h = self.mlp.forward_parts(_pairs(x), mask=M)  # [C, C, H]
        skip = h
        if self.factor:
            n = (h * M.unsqueeze(-1)).sum(0)  # edge2node: incoming edges of each receiver
            n = self.mlp2(n)
            h = self.mlp3.forward_parts(_pairs(n) + [skip], mask=M)
        else:
            h = self.mlp2(h, mask=M)
            h = self.mlp3.forward_parts([h, skip], mask=M)
        return self.fc_out(h)  # [C, C, K]


class MLPDecoder(nn.Module):
    def __init__(self, input_dim, msg_hidden_dim, msg_output_dim, hidden_dim, edge_type_num, dropout=0.0, bias=True):
        super().__init__()
        self.edge_type_num, self.dropout = edge_type_num, dropout
        self.msg_fc1 = nn.ModuleList([nn.Linear(2 * input_dim, msg_hidden_dim, bias=bias) for _ in range(edge_type_num)])
        self.msg_fc2 = nn.ModuleList([nn.Linear(msg_hidden_dim, msg_output_dim, bias=bias) for _ in range(edge_type_num)])
        self.out_fc1 = nn.Linear(msg_output_dim, hidden_dim, bias=bias)
        self.out_fc2 = nn.Linear(hidden_dim, hidden_dim, bias=bias)
        self.out_fc3 = nn.Linear(hidden_dim, input_dim, bias=bias)

    def forward(self, x, edges, M):  # x [C, E], edges [C, C, K], M [C, C]
        E = x.shape[-1]
        msgs = 0
        for i in range(self.edge_type_num):
            W, b = self.msg_fc1[i].weight, self.msg_fc1[i].bias
            h = F.linear(x, W[:, :E]).unsqueeze(1) + F.linear(x, W[:, E:]).unsqueeze(0)
            if b is not None:
                h = h + b
            h = F.dropout(F.relu(h), self.dropout, training=self.training)
            h = F.relu(self.msg_fc2[i](h))
            msgs = msgs + h * edges[..., i:i + 1]
        agg = (msgs * M.unsqueeze(-1)).sum(0)  # [C, msg_out]
        pred = F.dropout(F.relu(self.out_fc1(agg)), self.dropout, training=self.training)
        pred = F.dropout(F.relu(self.out_fc2(pred)), self.dropout, training=self.training)
        return self.out_fc3(pred)


def gumbel_softmax(logits, tau=1.0, eps=1e-10):
    U = torch.rand_like(logits)
    g = -torch.log(eps - torch.log(U + eps))
    return F.softmax((logits + g) / tau, dim=-1)


class VAE(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, msg_hidden_dim, msg_output_dim, num_c,
                 edge_type_num=2, tau=0.1, factor=True, dropout=0.0, bias=True):
        super().__init__()
        self.edge_type_num, self.num_c, self.tau = edge_type_num, num_c, tau
        self.encoder = MLPEncoder(input_dim, hidden_dim, output_dim, factor=factor, dropout=dropout, bias=bias)
        self.decoder = MLPDecoder(input_dim, msg_hidden_dim, msg_output_dim, hidden_dim, edge_type_num, dropout=dropout, bias=bias)

    def forward(self, x, M):
        logits = self.encoder(x, M)
        edges = gumbel_softmax(logits, tau=self.tau)
        prob = F.softmax(logits, dim=-1)
        rec = self.decoder(x, edges, M)
        return edges, rec, prob


# --------------------------------------------------------------------------- GKT
class GKT(nn.Module):
    model_name = "gkt"

    def __init__(self, num_c, hidden_dim=64, emb_size=64, graph=None, graph_learner="static",
                 dropout=0.5, bias=True, use_eag=True, use_gru=True, strict_update=False,
                 direction="both", edge_types=2, attn_dim=32, vae_hidden=32, tau=0.5, factor=True,
                 prior=None, vae_var=1.0, grad_ckpt=False, emb_type="qid"):
        super().__init__()
        assert graph_learner in ("static", "pam", "mha", "vae")
        assert direction in ("both", "out", "in")
        self.num_c, self.hidden_dim, self.emb_size = num_c, hidden_dim, emb_size
        self.res_len = 2
        self.emb_type = emb_type
        self.graph_learner = graph_learner
        self.use_eag, self.use_gru, self.strict_update = use_eag, use_gru, strict_update
        self.direction, self.edge_types = direction, edge_types
        self.vae_var, self.grad_ckpt = vae_var, grad_ckpt
        self.aux_loss = None

        if graph_learner == "static":
            assert graph is not None
            self.graph = nn.Parameter(torch.as_tensor(graph, dtype=torch.float32), requires_grad=False)
        elif graph_learner == "pam":
            self.graph = nn.Parameter(torch.rand(num_c, num_c))
        else:
            self.graph = None

        self.interaction_emb = nn.Embedding(self.res_len * num_c, emb_size)
        self.emb_c = nn.Embedding(num_c + 1, emb_size, padding_idx=-1)
        mlp_in = hidden_dim + emb_size
        self.f_self = MLP(mlp_in, hidden_dim, hidden_dim, dropout=dropout, bias=bias)
        n_neigh = 2 if graph_learner in ("static", "pam") else edge_types
        self.f_neighbor_list = nn.ModuleList(
            [MLP(2 * mlp_in, hidden_dim, hidden_dim, dropout=dropout, bias=bias) for _ in range(n_neigh)])
        self.erase_add_gate = EraseAddGate(hidden_dim, num_c)
        self.gru = nn.GRUCell(hidden_dim, hidden_dim, bias=bias)
        self.predict = nn.Linear(hidden_dim, 1, bias=bias)

        if graph_learner == "mha":
            self.graph_model = MultiHeadAttention(edge_types, num_c, emb_size, attn_dim, dropout=dropout)
        elif graph_learner == "vae":
            self.graph_model = VAE(emb_size, vae_hidden, edge_types, vae_hidden, vae_hidden, num_c,
                                   edge_type_num=edge_types, tau=tau, factor=factor, dropout=dropout, bias=bias)
            if prior is not None:
                p0 = float(prior)
                lp = torch.full((edge_types,), (1 - p0) / (edge_types - 1))
                lp[0] = p0
                self.register_buffer("log_prior", lp.log(), persistent=False)
            else:
                self.log_prior = None

    # ------------------------------------------------------------------ one time step
    def _step(self, ht, qt, xt, q_next, A, base_ce):
        B, C, H = ht.shape
        oh = F.one_hot(qt, C).bool()                               # [B, C]
        res_emb = self.interaction_emb(xt)                         # [B, E]
        ce = torch.where(oh.unsqueeze(-1), res_emb.unsqueeze(1), base_ce.unsqueeze(0))
        tmp = torch.cat([ht, ce], dim=-1)                          # [B, C, H+E]
        bidx = torch.arange(B, device=qt.device)
        self_ht = tmp[bidx, qt]                                    # [B, H+E]
        self_feat = self.f_self(self_ht)                           # [B, H]
        parts = [self_ht.unsqueeze(1), tmp]                        # == cat(expand(self_ht), tmp)
        aux = ht.new_zeros(())

        if self.graph_learner in ("static", "pam"):
            adj = A[qt]                                            # [B, C]  A[i, k]
            radj = A[:, qt].t()                                    # [B, C]  A[k, i]
            neigh = 0
            nb = oh
            if self.direction in ("both", "out"):
                neigh = neigh + adj.unsqueeze(-1) * self.f_neighbor_list[0].forward_parts(parts)
                nb = nb | (adj != 0)
            if self.direction in ("both", "in"):
                neigh = neigh + radj.unsqueeze(-1) * self.f_neighbor_list[1].forward_parts(parts)
                nb = nb | (radj != 0)
        else:
            if self.graph_learner == "mha":
                adjs = self.graph_model.rows(A, qt)                # [K, B, C]
            else:  # vae
                answered = oh.any(0)                               # concepts answered by anyone
                eye = torch.eye(C, dtype=torch.bool, device=qt.device)
                M = (answered.unsqueeze(1) | answered.unsqueeze(0)) & ~eye
                edges, rec, prob = self.graph_model(base_ce, M)
                G = (edges * M.unsqueeze(-1)).permute(2, 1, 0)     # [K, C, C]; G[k, j, i] = e(i->j)
                adjs = G[:, qt, :]
                nll = ((rec - base_ce) ** 2 / (2 * self.vae_var)).mean()
                lp = torch.log(prob + 1e-16)
                if self.log_prior is not None:
                    lp = lp - self.log_prior
                kl = ((prob * lp).sum(-1) * M).sum() / (C * M.sum())
                aux = nll + kl
            neigh = 0
            for k in range(self.edge_types):
                neigh = neigh + adjs[k].unsqueeze(-1) * self.f_neighbor_list[k].forward_parts(parts)
            if self.graph_learner == "mha":
                neigh = neigh / self.edge_types
            nb = oh | (adjs != 0).any(0)

        if not torch.is_tensor(neigh):  # no direction selected cannot happen, but keep shapes sane
            neigh = ht.new_zeros(B, C, H)
        m = torch.where(oh.unsqueeze(-1), self_feat.unsqueeze(1), neigh)
        if self.use_eag:
            m = self.erase_add_gate(m)
        if self.use_gru:
            h = self.gru(m.reshape(-1, H), ht.reshape(-1, H)).reshape(B, C, H)
        else:
            h = m
        if self.strict_update:
            h = torch.where(nb.unsqueeze(-1), h, ht)
        pred = torch.sigmoid(self.predict(h[bidx, q_next]).squeeze(-1))
        return h, pred, aux

    # ------------------------------------------------------------------ forward
    def forward(self, c, r):
        """c, r: [B, L] (pykt ``cc``/``cr``). Returns next-step predictions [B, L-1]."""
        B, L = c.shape
        C = self.num_c
        x = c * 2 + r
        ht = torch.zeros(B, C, self.hidden_dim, device=c.device, dtype=self.emb_c.weight.dtype)
        base_ce = self.emb_c.weight[:C]
        if self.graph_learner in ("static", "pam"):
            A = self.graph
        elif self.graph_learner == "mha":
            A = self.graph_model.full(base_ce)
        else:
            A = None
        use_ckpt = self.grad_ckpt and self.training and torch.is_grad_enabled()
        preds, aux_total = [], 0.0
        for t in range(L):
            q_next = c[:, t + 1] if t < L - 1 else c[:, t]  # last step: dummy, prediction unused
            if use_ckpt:
                ht, pred, aux = checkpoint(self._step, ht, c[:, t], x[:, t], q_next, A, base_ce,
                                           use_reentrant=False, context_fn=_ckpt_context)
            else:
                ht, pred, aux = self._step(ht, c[:, t], x[:, t], q_next, A, base_ce)
            if t < L - 1:
                preds.append(pred)
            aux_total = aux_total + aux
        self.aux_loss = aux_total / L if self.graph_learner == "vae" else None
        return torch.stack(preds, dim=1)

    # ------------------------------------------------------------------ analysis helpers
    @torch.no_grad()
    def export_graph(self):
        """Learned / used adjacency as a numpy array ([C, C] or [K, C, C])."""
        C = self.num_c
        base_ce = self.emb_c.weight[:C]
        if self.graph_learner in ("static", "pam"):
            return self.graph.detach().float().cpu().numpy()
        if self.graph_learner == "mha":
            return self.graph_model.full(base_ce).float().cpu().numpy()
        was = self.training
        self.eval()
        M = ~torch.eye(C, dtype=torch.bool, device=base_ce.device)
        logits = self.graph_model.encoder(base_ce, M)
        self.train(was)
        return F.softmax(logits, -1).permute(2, 0, 1).float().cpu().numpy()  # [K, C(send), C(rec)]
