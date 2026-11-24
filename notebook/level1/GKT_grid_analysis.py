# /// script
# dependencies = [
#   "marimo>=0.25.2",
#   "matplotlib",
#   "numpy>=2.0,<2.5",
#   "pandas>=2.2,<3",
#   "pyarrow",
#   "scikit-learn",
#   "wandb==0.30.0",
# ]
# ///


import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import os
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

    return Path, brier_score_loss, json, log_loss, mo, np, os, pd, plt, roc_auc_score


@app.cell
def _(Path, mo, os):
    intro = mo.md("# Phân tích lưới GKT — ASSIST2017\n\nNotebook chỉ đọc model artifacts trên W&B; không huấn luyện và không upload. W&B không được truy cập mặc định.")
    enable_wandb = mo.ui.checkbox(value=False, label="Cho phép tải artifacts từ W&B")
    make_plot = mo.ui.checkbox(value=True, label="Tạo reliability plot")
    cache_path = mo.ui.text(value=str(Path.home() / ".cache/gkt-level1-analysis"), label="Artifact cache")
    output_path = mo.ui.text(value=str(Path.cwd() / "outputs/level1_grid"), label="Output directory")
    run = mo.ui.run_button(label="Chạy phân tích")
    mo.vstack([intro, enable_wandb, make_plot, cache_path, output_path, run])
    return cache_path, enable_wandb, make_plot, output_path, run


@app.cell
def _(Path, cache_path, enable_wandb, make_plot, mo, os, output_path, run):
    mo.stop(not run.value, mo.md("Chọn các tùy chọn rồi nhấn **Chạy phân tích**."))
    def secret(name):
        value = os.environ.get(name, "")
        if value:
            return value
        for candidate in (Path.cwd() / ".env", Path("/marimo/.env")):
            if candidate.exists():
                for line in candidate.read_text().splitlines():
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        key, candidate_value = line.split("=", 1)
                        if key.strip() == name:
                            return candidate_value.strip().strip("'\"")
        return ""
    cfg = {
        "entity": "23c11046-hcmus",
        "project": "gkt-ablation",
        "prefixes": ["v1", "seed123", "seed2026"],
        "variants": ["trans", "zero", "dkt"],
        "folds": list(range(5)),
        "cache": Path(cache_path.value).expanduser(),
        "out": Path(output_path.value).expanduser(),
        "ece_bins": 15,
        "wandb_key": secret("WANDB_API_KEY"),
    }
    cfg["cache"].mkdir(parents=True, exist_ok=True)
    cfg["out"].mkdir(parents=True, exist_ok=True)
    if enable_wandb.value and not cfg["wandb_key"]:
        raise RuntimeError("W&B is enabled, but WANDB_API_KEY is missing from Molab Secrets/environment/.env.")
    return cfg,


@app.cell
def _(cfg, enable_wandb):
    def download_artifact(name):
        root = cfg["cache"] / name
        if (root / "preds_test.parquet").exists():
            return root
        if not enable_wandb.value:
            raise FileNotFoundError(f"Missing local artifact {name!r} in {cfg['cache']}. Enable W&B explicitly to download it.")
        import wandb
        wandb.login(key=cfg["wandb_key"], relogin=False, quiet=True)
        artifact = wandb.Api(timeout=120).artifact(f"{cfg['entity']}/{cfg['project']}/{name}:latest")
        artifact.download(root=str(root))
        if not (root / "preds_test.parquet").exists():
            raise FileNotFoundError(f"Downloaded artifact {name!r} has no preds_test.parquet.")
        return root
    return download_artifact,

@app.cell
def _(download_artifact, json, pd):
    def load_job(prefix, variant, fold):
        name = f"model-{prefix}-{variant}-f{fold}"
        root = download_artifact(name)
        summary_path = root / "summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"Artifact {name!r} has no summary.json.")
        pred = pd.read_parquet(root / "preds_test.parquet")
        required = {"y", "t"}
        if not required.issubset(pred.columns):
            raise ValueError(f"Artifact {name!r} prediction is missing {required - set(pred.columns)}.")
        return {"name": name, "pred": pred, "summary": json.loads(summary_path.read_text())}
    return load_job,

@app.cell
def _(np):
    def ece_mce(y, t, bins=15):
        edges = np.linspace(0, 1, bins + 1)
        ece = mce = 0.0
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (y >= lo) & ((y < hi) if hi < 1 else (y <= hi))
            if mask.any():
                gap = abs(float(y[mask].mean()) - float(t[mask].mean()))
                ece += mask.mean() * gap
                mce = max(mce, gap)
        return ece, mce
    return ece_mce,

@app.cell
def _(brier_score_loss, cfg, ece_mce, log_loss, np, roc_auc_score):
    def metrics(job):
        data = job["pred"]
        y = data["y"].to_numpy(float)
        t = data["t"].to_numpy(int)
        ece, mce = ece_mce(y, t, cfg["ece_bins"])
        auc = roc_auc_score(t, y)
        acc = float(np.mean((y >= 0.5) == (t == 1)))
        return {"auc": auc, "acc": acc, "bce": log_loss(t, y, labels=[0, 1]), "brier": brier_score_loss(t, y), "ece": ece, "mce": mce, "n_pred": len(y), "summary_auc": job["summary"].get("test/auc"), "summary_acc": job["summary"].get("test/acc"), "auc_diff": abs(auc - job["summary"].get("test/auc", auc)), "acc_diff": abs(acc - job["summary"].get("test/acc", acc))}
    return metrics,

@app.cell
def _(cfg, load_job, metrics, pd):
    def collect_metrics():
        rows = []
        for prefix in cfg["prefixes"]:
            for variant in cfg["variants"]:
                for fold in cfg["folds"]:
                    job = load_job(prefix, variant, fold)
                    rows.append({"prefix": prefix, "seed": 42 if prefix == "v1" else int(prefix[4:]), "variant": variant, "fold": fold, "job_id": job["name"], **metrics(job)})
        result = pd.DataFrame(rows)
        expected = len(cfg["prefixes"]) * len(cfg["variants"]) * len(cfg["folds"])
        if len(result) != expected:
            raise RuntimeError("Analysis did not load the complete configured grid.")
        return result
    return collect_metrics,


@app.cell
def _(brier_score_loss, cfg, collect_metrics, load_job, log_loss, make_plot, mo, np, pd, plt, roc_auc_score):
    runs = collect_metrics()
    runs.to_csv(cfg["out"] / "metrics_per_run.csv", index=False)
    if max(runs["auc_diff"].max(), runs["acc_diff"].max()) > 1e-4:
        raise AssertionError("Recomputed metrics differ from artifact summaries by more than 1e-4.")

    cols = ["auc", "acc", "bce", "brier", "ece", "mce"]
    complete = runs.groupby(["variant", "seed"]).filter(lambda frame: len(frame) == 5)
    seedmeans = complete.groupby(["variant", "seed"])[cols].mean().reset_index()
    table_seeds = seedmeans.groupby("variant")[cols].agg(["mean", "std", "count"])
    table_seeds.columns = [f"{a}_{b}" for a, b in table_seeds.columns]
    table_seeds = table_seeds.reset_index()
    table_seeds.to_csv(cfg["out"] / "table_seeds.csv", index=False)
    table_runs = runs.groupby("variant")[cols].agg(["mean", "std", "count"])
    table_runs.columns = [f"{a}_{b}" for a, b in table_runs.columns]
    table_runs = table_runs.reset_index()
    table_runs.to_csv(cfg["out"] / "table_runs.csv", index=False)

    wide = runs.pivot_table(index=["seed", "fold"], columns="variant", values=cols)
    deltas = []
    for variant in cfg["variants"]:
        if variant == "trans":
            continue
        for metric in cols:
            if (metric, variant) in wide and (metric, "trans") in wide:
                delta = (wide[(metric, variant)] - wide[(metric, "trans")]).dropna()
                deltas.append({"variant": variant, "metric": metric, "mean": delta.mean(), "sd": delta.std(), "n": len(delta)})
    pd.DataFrame(deltas).to_csv(cfg["out"] / "delta_vs_trans.csv", index=False)

    if make_plot.value:
        fig, ax = plt.subplots(figsize=(5, 4))
        for variant, color in [("trans", "tab:blue"), ("dkt", "tab:orange")]:
            job = load_job("v1", variant, 0)
            y = job["pred"]["y"].to_numpy()
            t = job["pred"]["t"].to_numpy()
            xs, ys = [], []
            for lo, hi in zip(np.linspace(0, 1, 16)[:-1], np.linspace(0, 1, 16)[1:]):
                mask = (y >= lo) & ((y < hi) if hi < 1 else (y <= hi))
                if mask.any():
                    xs.append(y[mask].mean())
                    ys.append(t[mask].mean())
            ax.plot(xs, ys, "o-", label=variant, color=color)
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set(xlabel="Xác suất dự đoán", ylabel="Tần suất đúng", title="Reliability — seed 42, fold 0")
        ax.legend()
        fig.tight_layout()
        fig.savefig(cfg["out"] / "reliability_trans_vs_dkt.png", dpi=160)
        plt.close(fig)

    mo.vstack([
        mo.md(f"**Complete:** {len(runs)} configured runs; no missing artifacts."),
        mo.ui.table(table_seeds),
        mo.ui.table(table_runs),
        mo.md(f"Outputs: `{cfg['out']}`"),
    ])
    return runs, table_runs, table_seeds


if __name__ == "__main__":
    app.run()
