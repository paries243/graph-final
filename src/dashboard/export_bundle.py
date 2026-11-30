"""Build the offline dashboard bundle.

  python src/dashboard/export_bundle.py data --data-dir <folder with pykt's *_sequences.csv>
  python src/dashboard/export_bundle.py models [--entity ENTITY] [--project gkt-ablation]

``models`` only reads from W&B: it creates no run and uploads nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile

import numpy as np
import pandas as pd
import torch

from core import DEFAULT_BUNDLE, GKT_KEYS, VARIANTS

CONFIG_KEYS = ("model", "variant", "fold", "graph", "graph_learner", *GKT_KEYS)


def _parse(col) -> np.ndarray:
    return np.array([s.split(",") for s in col], dtype=np.int16)


def data_hash(concepts: np.ndarray, responses: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(concepts.astype(np.int16).tobytes())
    h.update(responses.astype(np.int8).tobytes())
    return h.hexdigest()


def _write_manifest(out: str, **updates) -> None:
    path = os.path.join(out, "manifest.json")
    m = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(m.get(k), dict):
            m[k].update(v)
        else:
            m[k] = v
    with open(path, "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)


def build_data(data_dir: str, out: str, fold: int = 0) -> None:
    os.makedirs(out, exist_ok=True)
    df = pd.read_csv(os.path.join(data_dir, "test_sequences.csv"), usecols=["uid", "concepts", "responses"])
    student, _ = pd.factorize(df["uid"])  # anonymous index; the original uid is not stored
    segment = df.groupby("uid").cumcount().to_numpy()
    concepts, responses = _parse(df["concepts"]), _parse(df["responses"]).astype(np.int8)
    np.savez_compressed(os.path.join(out, "test.npz"), student=student.astype(np.int16),
                        segment=segment.astype(np.int8), concepts=concepts, responses=responses)

    with open(os.path.join(data_dir, "keyid2idx.json"), encoding="utf-8") as f:
        idx = json.load(f)["concepts"]
    tv = pd.read_csv(os.path.join(data_dir, "train_valid_sequences.csv"), usecols=["fold", "concepts", "responses"])
    tv = tv[tv["fold"] != fold]  # same training folds as the exported model
    tc, tr = _parse(tv["concepts"]).ravel(), _parse(tv["responses"]).ravel()
    keep = tc != -1
    n = np.bincount(tc[keep], minlength=len(idx))
    k = np.bincount(tc[keep], weights=tr[keep], minlength=len(idx))
    info = [{"id": int(i), "name": str(name), "train_n": int(n[i]),
             "train_rate": None if n[i] == 0 else round(float(k[i] / n[i]), 5)}
            for name, i in sorted(idx.items(), key=lambda x: x[1])]
    with open(os.path.join(out, "concepts.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    _write_manifest(out, dataset="assist2017", fold=fold, data_sha256=data_hash(concepts, responses))
    print(f"data: {student.max() + 1} students, {len(df)} segments, {len(info)} concepts")


def export_models(out: str, entity: str | None, project: str, prefix: str, fold: int, variants: list[str]) -> None:
    import wandb

    api = wandb.Api(timeout=60)
    path = f"{entity or api.default_entity}/{project}"
    manifest = json.load(open(os.path.join(out, "manifest.json"), encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="gkt-bundle-") as tmp:
        api.artifact(f"{path}/assist2017-pykt:latest").get_entry("test_sequences.npz").download(root=tmp)
        with np.load(os.path.join(tmp, "test_sequences.npz")) as z:
            if data_hash(z["concepts"], z["responses"]) != manifest["data_sha256"]:
                raise SystemExit("bundle test data differs from the W&B artifact; rebuild it with `data`")
        for v in variants:
            job = f"{prefix}-{v}-f{fold}"
            art = api.artifact(f"{path}/model-{job}:latest")
            root = art.download(root=os.path.join(tmp, job))
            sd = torch.load(os.path.join(root, "model.pt"), map_location="cpu", weights_only=True)
            cfg = json.load(open(os.path.join(root, "config.json"), encoding="utf-8"))
            summary = json.load(open(os.path.join(root, "summary.json"), encoding="utf-8"))
            payload = {"state_dict": sd, "config": {k: cfg[k] for k in CONFIG_KEYS if k in cfg},
                       "summary": {k: summary[k] for k in ("test/auc", "test/acc", "best_epoch") if k in summary}}
            os.makedirs(os.path.join(out, "models", v), exist_ok=True)
            torch.save(payload, os.path.join(out, "models", v, f"f{fold}.pt"))
            _write_manifest(out, models={v: {"artifact": f"model-{job}:{art.version}", **payload["summary"]}})
            print(f"{v}: test AUC {payload['summary'].get('test/auc', float('nan')):.4f}", flush=True)
    shutil.rmtree(os.path.join(out, "__pycache__"), ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--data-dir", required=True)
    m = sub.add_parser("models")
    m.add_argument("--entity", default=os.environ.get("WANDB_ENTITY"))
    m.add_argument("--project", default="gkt-ablation")
    m.add_argument("--prefix", default="v1")
    m.add_argument("--variants", default=",".join(VARIANTS))
    for p in (d, m):
        p.add_argument("--out", default=DEFAULT_BUNDLE)
        p.add_argument("--fold", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "data":
        build_data(a.data_dir, a.out, a.fold)
    else:
        export_models(a.out, a.entity, a.project, a.prefix, a.fold, a.variants.split(","))


if __name__ == "__main__":
    main()
