"""Everything that talks to Weights & Biases: dataset/graph artifacts, run bookkeeping, model upload."""
from __future__ import annotations

import json
import os
import shutil
import tempfile

import numpy as np
import pandas as pd

from .data import RAW_NAME, preprocess_assist2017, read_data_config
from .graphs import build_fold_graphs

PROCESSED_ARTIFACT = "assist2017-pykt"
GRAPHS_ARTIFACT = "assist2017-graphs"


def _wandb():
    import wandb
    return wandb


def api():
    return _wandb().Api(timeout=60)


def project_path(entity: str | None, project: str) -> str:
    entity = entity or api().default_entity
    return f"{entity}/{project}"


def get_artifact(path: str, name: str):
    """Return the latest version of ``name`` in ``path`` or None."""
    wandb = _wandb()
    try:
        return api().artifact(f"{path}/{name}:latest")
    except (wandb.errors.CommError, ValueError):
        return None
    except Exception as e:  # older/newer clients raise different "not found" errors
        if "not found" in str(e).lower() or "does not contain" in str(e).lower():
            return None
        raise


def _find_raw_csv(root: str) -> str:
    hits = []
    for d, _, files in os.walk(root):
        hits += [os.path.join(d, f) for f in files if f.endswith(".csv")]
    exact = [h for h in hits if os.path.basename(h) == RAW_NAME]
    if exact:
        return exact[0]
    if len(hits) == 1:
        return hits[0]
    raise FileNotFoundError(f"cannot find {RAW_NAME} in raw artifact (csv files: {hits})")


def ensure_processed(path: str, raw_ref: str, cache: str) -> str:
    """Download the processed-data artifact, creating it from the raw artifact if missing."""
    wandb = _wandb()
    out = os.path.join(cache, "processed")
    art = get_artifact(path, PROCESSED_ARTIFACT)
    if art is not None:
        if not os.path.exists(os.path.join(out, "data_config.json")) or \
                read_data_config(out).get("_artifact_version") != art.version:
            shutil.rmtree(out, ignore_errors=True)
            art.download(root=out)
            cfg = read_data_config(out)
            cfg["_artifact_version"] = art.version
            with open(os.path.join(out, "data_config.json"), "w") as f:
                json.dump(cfg, f, indent=2)
        return out

    entity, project = path.split("/")
    raw_full = raw_ref if raw_ref.count("/") >= 2 else f"{path}/{raw_ref}"
    run = wandb.init(entity=entity, project=project, job_type="prepare", name="prepare-data")
    try:
        raw = run.use_artifact(raw_full)
        raw_dir = raw.download(root=os.path.join(cache, "raw"))
        csv = _find_raw_csv(raw_dir)
        print(f"[prepare] preprocessing {csv} with pykt (takes a few minutes) ...", flush=True)
        shutil.rmtree(out, ignore_errors=True)
        cfg = preprocess_assist2017(csv, out)
        art = wandb.Artifact(PROCESSED_ARTIFACT, type="dataset",
                             description="ASSISTments 2017 preprocessed + split by pykt (concept level)",
                             metadata={k: cfg[k] for k in ("num_c", "num_q", "maxlen", "min_seq_len", "folds", "pykt_commit")})
        art.add_dir(out)
        run.log_artifact(art)
        art.wait()
        cfg["_artifact_version"] = art.version
        with open(os.path.join(out, "data_config.json"), "w") as f:
            json.dump(cfg, f, indent=2)
    finally:
        run.finish()
    return out


def ensure_graphs(path: str, data_dir: str, names, cache: str) -> str:
    """Download the static-graph artifact (re-building it when graph names are missing)."""
    wandb = _wandb()
    names = sorted(set(names))
    out = os.path.join(cache, "graphs")
    data_version = read_data_config(data_dir).get("_artifact_version")
    art = get_artifact(path, GRAPHS_ARTIFACT)
    if art is not None and set(names) <= set(art.metadata.get("names", [])) \
            and art.metadata.get("data_version") == data_version:
        marker = os.path.join(out, ".version")
        if not os.path.exists(marker) or open(marker).read() != art.version:
            shutil.rmtree(out, ignore_errors=True)
            art.download(root=out)
            open(marker, "w").write(art.version)
        return out

    all_names = sorted(set(names) | set(art.metadata.get("names", []) if art is not None else []))
    entity, project = path.split("/")
    run = wandb.init(entity=entity, project=project, job_type="prepare", name="prepare-graphs")
    try:
        run.use_artifact(f"{path}/{PROCESSED_ARTIFACT}:{data_version or 'latest'}")
        shutil.rmtree(out, ignore_errors=True)
        build_fold_graphs(data_dir, all_names, out)
        art = wandb.Artifact(GRAPHS_ARTIFACT, type="graph",
                             description="Static concept graphs per fold (transition from train folds only)",
                             metadata={"names": all_names, "data_version": data_version})
        art.add_dir(out)
        run.log_artifact(art)
        art.wait()
        open(os.path.join(out, ".version"), "w").write(art.version)
    finally:
        run.finish()
    return out


# ----------------------------------------------------------------------------- run bookkeeping
def runs_by_job(path: str, prefix: str) -> dict[str, list]:
    """job_id -> list of lightweight run records for every run of this grid prefix."""
    out: dict[str, list] = {}
    for r in api().runs(path, filters={"config.grid_prefix": prefix}, per_page=500):
        job = r.config.get("job_id")
        if not job or "duplicate" in (r.tags or []):
            continue
        out.setdefault(job, []).append({
            "id": r.id, "state": r.state, "created": r.created_at,
            "done": r.state == "finished" and "test/auc" in r.summary,
        })
    return out


def model_artifact_name(job_id: str) -> str:
    return f"model-{job_id}"


def upload_result(run, job_id: str, cfg: dict, result: dict) -> None:
    import torch
    wandb = _wandb()
    tmp = tempfile.mkdtemp(prefix="gktab-")
    try:
        torch.save(result["state_dict"], os.path.join(tmp, "model.pt"))
        with open(os.path.join(tmp, "config.json"), "w") as f:
            json.dump(cfg, f, indent=2, default=str)
        with open(os.path.join(tmp, "summary.json"), "w") as f:
            json.dump(result["summary"], f, indent=2, default=float)
        for split, p in result["preds"].items():
            pd.DataFrame(p).to_parquet(os.path.join(tmp, f"preds_{split}.parquet"), index=False)
        if result.get("graph") is not None:
            np.savez_compressed(os.path.join(tmp, "graph.npz"), matrix=result["graph"])
        art = wandb.Artifact(model_artifact_name(job_id), type="model",
                             metadata={"job_id": job_id, **{k: v for k, v in result["summary"].items()
                                                            if isinstance(v, (int, float))}})
        art.add_dir(tmp)
        run.log_artifact(art, aliases=["best"])
        art.wait()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def download_model(path: str, job_id: str, root: str) -> str:
    art = api().artifact(f"{path}/{model_artifact_name(job_id)}:latest")
    return art.download(root=root)
