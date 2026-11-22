"""Bundle loading and inference for the dashboard. No W&B, pykt or Streamlit dependency."""
from __future__ import annotations

import json
import csv
import os
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from gktab.models.gkt import GKT  # noqa: E402

DEFAULT_BUNDLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bundle")
VARIANTS = {
    "trans": "GKT · đồ thị transition (baseline)",
    "dkt": "DKT (baseline)",
    "dense": "GKT · đồ thị đầy đủ",
    "perm": "GKT · đồ thị hoán vị",
    "zero": "GKT · không có cạnh",
    "dropstrong25": "GKT · bỏ 25% cạnh mạnh nhất",
    "no_gru": "GKT · bỏ GRU",
}
GKT_KEYS = ("hidden_dim", "emb_size", "dropout", "use_eag", "use_gru", "strict_update", "direction")
NOT_SEEN, EARLIER_SEGMENT, SEEN = 0, 1, 2


class DKT(nn.Module):
    """Same parameter names and forward as pykt's DKT, so the dashboard does not need pykt."""
    model_name = "dkt"

    def __init__(self, num_c: int, emb_size: int, dropout: float = 0.1):
        super().__init__()
        self.num_c = num_c
        self.interaction_emb = nn.Embedding(num_c * 2, emb_size)
        self.lstm_layer = nn.LSTM(emb_size, emb_size, batch_first=True)
        self.dropout_layer = nn.Dropout(dropout)
        self.out_layer = nn.Linear(emb_size, num_c)

    def forward(self, q, r):
        h, _ = self.lstm_layer(self.interaction_emb(q + self.num_c * r))
        return torch.sigmoid(self.out_layer(self.dropout_layer(h)))


class Bundle:
    def __init__(self, root: str = DEFAULT_BUNDLE):
        self.root = root
        with np.load(os.path.join(root, "test.npz")) as z:
            self.student, self.segment = z["student"], z["segment"]
            self.concepts, self.responses = z["concepts"], z["responses"]
        with open(os.path.join(root, "concepts.json"), encoding="utf-8") as f:
            self.concept_info = json.load(f)
        with open(os.path.join(root, "manifest.json"), encoding="utf-8") as f:
            self.manifest = json.load(f)
        self.num_c = len(self.concept_info)
        self.names = [c["name"] for c in self.concept_info]
        self.train_rate = np.array([np.nan if c["train_rate"] is None else c["train_rate"]
                                    for c in self.concept_info], dtype=np.float32)
        self.lengths = (self.concepts != -1).sum(1)
        self.num_students = int(self.student.max()) + 1
        self.rows = [np.flatnonzero(self.student == s) for s in range(self.num_students)]

    def available_variants(self, fold: int = 0) -> list[str]:
        return [v for v in VARIANTS if os.path.exists(self.model_path(v, fold))]

    def model_path(self, variant: str, fold: int = 0) -> str:
        return os.path.join(self.root, "models", variant, f"f{fold}.pt")

    def segments(self, student: int) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(self.concepts[i, :self.lengths[i]].astype(np.int64),
                 self.responses[i, :self.lengths[i]].astype(np.int64)) for i in self.rows[student]]

    def student_summary(self, student: int) -> dict:
        segs = self.segments(student)
        c = np.concatenate([s[0] for s in segs])
        r = np.concatenate([s[1] for s in segs])
        return {"n": len(c), "correct": float(r.mean()), "concepts": len(np.unique(c)), "segments": len(segs)}

    def report_cases(self) -> list[dict]:
        """Load optional, zero-based report examples shipped with this bundle."""
        path = os.path.join(self.root, "report_cases.csv")
        if not os.path.exists(path):
            return []
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            for key in ("student_idx", "segment_idx", "step_idx", "prior_correct", "prior_attempts", "target"):
                row[key] = int(row[key])
            for key in ("p_gkt", "p_dkt"):
                row[key] = float(row[key])
        return rows


def load_model(bundle: Bundle, variant: str, fold: int = 0):
    """Return ``(model, payload)``; only static-graph GKT and DKT are supported."""
    payload = torch.load(bundle.model_path(variant, fold), map_location="cpu", weights_only=True)
    cfg, sd = payload["config"], payload["state_dict"]
    if cfg["model"] == "dkt":
        model = DKT(bundle.num_c, int(cfg["emb_size"]), float(cfg.get("dropout", 0.1)))
    else:
        if cfg.get("graph_learner", "static") != "static":
            raise ValueError("the dashboard only supports static graphs")
        model = GKT(bundle.num_c, graph=sd["graph"], **{k: cfg[k] for k in GKT_KEYS if k in cfg})
    model.load_state_dict(sd)
    return model.eval(), payload


@torch.inference_mode()
def trace(model, c: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """``out[b, t, k]`` = P(correct on concept k at the next turn | interactions 0..t)."""
    model.eval()
    if model.model_name == "dkt":
        return model(c, r)
    B, L = c.shape
    h = torch.zeros(B, model.num_c, model.hidden_dim, dtype=model.emb_c.weight.dtype)
    base = model.emb_c.weight[:model.num_c]
    x = c * 2 + r
    out = []
    for t in range(L):
        h, _, _ = model._step(h, c[:, t], x[:, t], c[:, t], model.graph, base)
        out.append(torch.sigmoid(model.predict(h).squeeze(-1)))
    return torch.stack(out, dim=1)


@torch.inference_mode()
def initial_probability(model) -> np.ndarray:
    """Model output before it has seen any interaction."""
    if model.model_name == "dkt":
        zero = torch.zeros(1, model.out_layer.in_features)
        return torch.sigmoid(model.out_layer(zero))[0].numpy()
    zero = torch.zeros(1, model.hidden_dim)
    return np.full(model.num_c, float(torch.sigmoid(model.predict(zero))[0, 0]), dtype=np.float32)


def trace_student(model, bundle: Bundle, student: int) -> list[np.ndarray]:
    """One ``[n_steps, num_c]`` array per segment; the state resets per segment, as in evaluation."""
    segs = bundle.segments(student)
    L = max(len(c) for c, _ in segs)
    c = torch.zeros(len(segs), L, dtype=torch.long)
    r = torch.zeros(len(segs), L, dtype=torch.long)
    for i, (ci, ri) in enumerate(segs):
        c[i, :len(ci)], r[i, :len(ri)] = torch.from_numpy(ci), torch.from_numpy(ri)
    P = trace(model, c, r).numpy()
    return [P[i, :len(ci)].copy() for i, (ci, _) in enumerate(segs)]


def predictions_before(P: np.ndarray, c: np.ndarray, p_init: np.ndarray) -> np.ndarray:
    """Probability for each interaction before its answer is seen (index 0 is not scored)."""
    out = np.empty(len(c), dtype=np.float32)
    out[0] = p_init[c[0]]
    out[1:] = P[np.arange(len(c) - 1), c[1:]]
    return out


def concept_status(bundle: Bundle, student: int, segment: int, step: int) -> np.ndarray:
    """Per concept: SEEN by the model now, answered only in an EARLIER_SEGMENT, or NOT_SEEN."""
    segs = bundle.segments(student)
    out = np.full(bundle.num_c, NOT_SEEN, dtype=np.int8)
    for c, _ in segs[:segment]:
        out[c] = EARLIER_SEGMENT
    out[segs[segment][0][:step + 1]] = SEEN
    return out


def attempts_until(bundle: Bundle, student: int, segment: int, step: int, concept: int) -> tuple[int, int]:
    """(attempts, correct) on ``concept`` over the student's history up to and including the step."""
    n = k = 0
    for i, (c, r) in enumerate(bundle.segments(student)[:segment + 1]):
        if i == segment:
            c, r = c[:step + 1], r[:step + 1]
        hit = c == concept
        n += int(hit.sum())
        k += int(r[hit].sum())
    return n, k
