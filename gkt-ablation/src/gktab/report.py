"""Aggregate finished runs: mean ± std over folds, paired differences to a reference variant and
(optionally) a paired bootstrap over test *students* (all folds share the same test set)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd


def collect(path: str, prefix: str) -> pd.DataFrame:
    from .wandb_io import api
    rows = []
    for r in api().runs(path, filters={"config.grid_prefix": prefix, "state": "finished"}, per_page=500):
        s = r.summary
        if "test/auc" not in s:
            continue
        c = r.config
        rows.append({
            "variant": c["variant"], "fold": c["fold"], "tier": c.get("tier"), "job_id": c["job_id"],
            "test_auc": s["test/auc"], "test_acc": s["test/acc"], "test_window_auc": s.get("test_window/auc"),
            "valid_auc": s.get("valid/best_auc"), "best_epoch": s.get("best_epoch"), "epochs": s.get("epochs_run"),
            "minutes": s.get("time/total_s", np.nan) / 60, "n_params": s.get("n_params"),
            "batch_size": c.get("batch_size"), "platform": c.get("platform"), "gpu": c.get("gpu"),
            "created": r.created_at, "run_id": r.id,
        })
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values("created").drop_duplicates("job_id", keep="last")
    return df


def summarize(df: pd.DataFrame, order: list[str], ref: str) -> pd.DataFrame:
    agg = df.groupby("variant").agg(
        n=("fold", "count"), auc=("test_auc", "mean"), auc_sd=("test_auc", "std"),
        acc=("test_acc", "mean"), acc_sd=("test_acc", "std"), epochs=("epochs", "mean"),
        minutes=("minutes", "mean"), params=("n_params", "first"))
    if ref in set(df["variant"]):
        r = df[df.variant == ref].set_index("fold")["test_auc"]
        d = df.join(r.rename("ref_auc"), on="fold")
        d["diff"] = d["test_auc"] - d["ref_auc"]
        pd_ = d.dropna(subset=["ref_auc"]).groupby("variant")["diff"].agg(["mean", "std", "count"])
        wins = d.dropna(subset=["ref_auc"]).groupby("variant")["diff"].apply(lambda x: int((x > 0).sum()))
        agg[f"d_vs_{ref}"] = pd_["mean"]
        agg["d_sd"] = pd_["std"]
        agg["wins"] = wins.astype(str) + "/" + pd_["count"].astype(int).astype(str)
    agg = agg.reindex([v for v in order if v in agg.index])
    return agg


def _load_preds(path, job_id, cache):
    from .wandb_io import download_model
    d = download_model(path, job_id, os.path.join(cache, "preds", job_id))
    return pd.read_parquet(os.path.join(d, "preds_test.parquet"))


def paired_bootstrap(path, df, variant, ref, reps, cache, seed=0):
    from sklearn.metrics import roc_auc_score
    folds = sorted(set(df[df.variant == variant].fold) & set(df[df.variant == ref].fold))
    data = []
    for f in folds:
        a = _load_preds(path, df[(df.variant == variant) & (df.fold == f)].job_id.iloc[0], cache)
        b = _load_preds(path, df[(df.variant == ref) & (df.fold == f)].job_id.iloc[0], cache)
        assert np.array_equal(a["t"].values, b["t"].values) and np.array_equal(a["seq"].values, b["seq"].values)
        data.append((a["y"].values, b["y"].values, a["t"].values, a["seq"].values))
    nseq = int(max(d[3].max() for d in data)) + 1
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(reps):
        w_seq = np.bincount(rng.integers(0, nseq, nseq), minlength=nseq)
        dd = []
        for ya, yb, t, s in data:
            w = w_seq[s]
            dd.append(roc_auc_score(t, ya, sample_weight=w) - roc_auc_score(t, yb, sample_weight=w))
        diffs.append(np.mean(dd))
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return lo, hi, min(p, 1.0)


def report(path: str, g: dict, ref: str = "trans", bootstrap: int = 0, out: str | None = None, cache: str = "."):
    df = collect(path, g["prefix"])
    if df.empty:
        print("no finished runs yet")
        return df
    order = list(g["variants"].keys())
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    calib = df[df.tier == 0]
    if len(calib):
        print("== tier 0: batch-size calibration (fold 0) ==")
        print(calib[["variant", "batch_size", "valid_auc", "test_auc", "best_epoch", "epochs", "minutes", "gpu"]]
              .sort_values("batch_size").to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print()
    main = df[df.tier != 0]
    tab = summarize(main, order, ref)
    if bootstrap and ref in set(main.variant):
        ci = {}
        for v in tab.index:
            if v != ref and tab.loc[v, "n"] >= 2:
                lo, hi, p = paired_bootstrap(path, main, v, ref, bootstrap, cache)
                ci[v] = (f"[{lo:+.4f}, {hi:+.4f}]", p)
        tab["ci95"] = pd.Series({k: v[0] for k, v in ci.items()})
        tab["p_boot"] = pd.Series({k: v[1] for k, v in ci.items()})
    print(f"== test AUC over folds (reference: {ref}) ==")
    print(tab.to_string(float_format=lambda x: f"{x:.4f}"))
    if out:
        tab.to_csv(out)
        df.to_csv(os.path.splitext(out)[0] + "_runs.csv", index=False)
    return tab
