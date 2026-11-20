import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import os
    import subprocess
    import sys

    return mo, os, subprocess, sys


@app.cell
def _(mo):
    mo.md(r"""
    # GKT ablation — molab runner (shard `molab`)

    Same pipeline as the Colab notebook, for the other (larger) half of the grid. Both
    platforms coordinate through W&B: finished jobs are skipped, crashed ones are retried,
    and with *steal* on, whoever finishes first takes the other platform's leftovers.

    1. Fill in the fields (W&B key / GitHub token can also come from environment variables
       `WANDB_API_KEY`, `GH_TOKEN`). The GitHub token only needs *Contents: read-only* on the repo.
    2. Press the buttons in order. Defaults (attach the RTX Pro 6000 GPU first): batch 128,
       compiled, no checkpointing, 3 workers (~11 GB each; 4 vCPUs, one left for W&B/logging).
    """)
    return


@app.cell
def _(mo, os):
    repo = mo.ui.text(value="paries243/graph-final", label="GitHub repo", full_width=True)
    branch = mo.ui.text(value="gkt-ablation", label="Branch")
    raw = mo.ui.text(value="assist2017-raw:v0", label="Raw-data artifact (in gkt-ablation)", full_width=True)
    entity = mo.ui.text(value=os.environ.get("WANDB_ENTITY", ""), label="W&B entity (empty = default)")
    wandb_key = mo.ui.text(value=os.environ.get("WANDB_API_KEY", ""), kind="password", label="WANDB_API_KEY")
    gh_token = mo.ui.text(value=os.environ.get("GH_TOKEN", ""), kind="password", label="GH_TOKEN")
    tiers = mo.ui.text(value="1,2,3", label="Tiers")
    workers = mo.ui.number(start=1, stop=16, value=3, label="Worker processes (~11 GB each)")
    steal = mo.ui.checkbox(value=True, label="Steal Colab's leftovers")
    grad_ckpt = mo.ui.dropdown(["auto", "on", "off"], value="off", label="grad_ckpt")
    mem_fraction = mo.ui.number(start=0.1, stop=1.0, step=0.05, value=0.9, label="VRAM share (all workers)")
    use_compile = mo.ui.checkbox(value=True, label="torch.compile GKT step")
    mo.vstack([
        mo.hstack([repo, branch]), raw, mo.hstack([entity, wandb_key, gh_token]),
        mo.hstack([tiers, workers, steal]), mo.hstack([grad_ckpt, mem_fraction, use_compile]),
        mo.md(f"vCPUs on this machine: **{os.cpu_count()}** (use at most this many workers)"),
    ])
    return (
        branch,
        entity,
        gh_token,
        grad_ckpt,
        mem_fraction,
        raw,
        repo,
        steal,
        tiers,
        use_compile,
        wandb_key,
        workers,
    )


@app.cell
def _(entity, os, raw, subprocess, wandb_key):
    REPO_DIR = os.path.abspath("graph-final")  # team repo
    PKG_DIR = os.path.join(REPO_DIR, "gkt-ablation")  # this project
    CACHE = os.path.abspath("gktab_cache")

    def run_env():
        env = dict(os.environ, WANDB_API_KEY=wandb_key.value, GKTAB_CACHE=CACHE,
                   GKTAB_RAW_ARTIFACT=raw.value, PYTHONUNBUFFERED="1")
        if entity.value:
            env["WANDB_ENTITY"] = entity.value
        return env

    def stream(cmd, cwd=None):
        """Run a command and print its output live in this cell."""
        proc = subprocess.Popen(cmd, cwd=cwd, env=run_env(), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            print(line, end="", flush=True)
        return proc.wait()

    return CACHE, REPO_DIR, stream


@app.cell
def _(mo):
    setup_btn = mo.ui.run_button(label="1 · Clone / update repo + install")
    setup_btn
    return (setup_btn,)


@app.cell
def _(
    REPO_DIR,
    branch,
    gh_token,
    mo,
    os,
    repo,
    setup_btn,
    stream,
    subprocess,
    sys,
):
    mo.stop(not setup_btn.value, mo.md("Press **1 · Clone / update repo + install**."))
    _token = gh_token.value

    def _git(*args):
        _r = subprocess.run(["git", *args], capture_output=True, text=True)
        if _r.returncode != 0:  # never echo the command line: it contains the token
            raise RuntimeError("git failed: " + _r.stderr.replace(_token, "***"))
        return _r.stdout

    _url = f"https://x-access-token:{_token}@github.com/{repo.value}.git"
    if not os.path.exists(REPO_DIR):
        _git("clone", "-q", "-b", branch.value, _url, REPO_DIR)
    else:
        _git("-C", REPO_DIR, "pull", "-q", _url, branch.value)
    print(_git("-C", REPO_DIR, "log", "-1", "--format=%h %s"))
    _pkg = f"{PKG_DIR}[test]"
    _rc = stream([sys.executable, "-m", "pip", "install", "-q", "-e", _pkg])
    if _rc != 0:  # uv-managed environments may not ship pip
        _rc = stream(["uv", "pip", "install", "--python", sys.executable, "-e", _pkg])
    stream(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    installed = _rc == 0
    mo.md(f"Install {'OK' if installed else '**failed** (see output)'}")
    return (installed,)


@app.cell
def _(mo):
    check_btn = mo.ui.run_button(label="2 · Tests + benchmark")
    check_btn
    return (check_btn,)


@app.cell
def _(PKG_DIR, check_btn, installed, mo, stream, sys):
    mo.stop(not (check_btn.value and installed), mo.md("Press **2 · Tests + benchmark** (after step 1)."))
    stream([sys.executable, "-m", "pytest", "-q", "tests"], cwd=PKG_DIR)
    stream([sys.executable, "-m", "gktab", "bench", "--batch-sizes", "128", "--ckpt", "off",
            "--learners", "static,vae", "--compile"], cwd=PKG_DIR)
    return


@app.cell
def _(mo):
    run_btn = mo.ui.run_button(label="3 · Run my shard of the grid", kind="success")
    run_btn
    return (run_btn,)


@app.cell
def _(
    REPO_DIR,
    grad_ckpt,
    installed,
    mem_fraction,
    mo,
    run_btn,
    steal,
    stream,
    sys,
    tiers,
    use_compile,
    workers,
):
    mo.stop(not (run_btn.value and installed), mo.md("Press **3 · Run my shard of the grid** (after step 1)."))
    _cmd = [sys.executable, "-m", "gktab", "run", "--grid", "configs/grid.yaml", "--shard", "molab", "--platform", "molab",
            "--tiers", tiers.value, "--workers", str(int(workers.value)), "--grad-ckpt", grad_ckpt.value,
            "--mem-fraction", str(mem_fraction.value)]
    if steal.value:
        _cmd.append("--steal")
    if use_compile.value:
        _cmd.append("--compile")
    _rc = stream(_cmd, cwd=PKG_DIR)
    mo.md(f"Grid runner exited with code {_rc}.")
    return


@app.cell
def _(mo):
    report_btn = mo.ui.run_button(label="4 · Status + report")
    report_btn
    return (report_btn,)


@app.cell
def _(CACHE, PKG_DIR, installed, mo, os, report_btn, stream, sys):
    mo.stop(not (report_btn.value and installed), mo.md("Press **4 · Status + report**."))
    stream([sys.executable, "-m", "gktab", "status", "--grid", "configs/grid.yaml"], cwd=PKG_DIR)
    stream([sys.executable, "-m", "gktab", "report", "--grid", "configs/grid.yaml",
            "--out", os.path.join(CACHE, "report.csv")], cwd=PKG_DIR)
    return


if __name__ == "__main__":
    app.run()
