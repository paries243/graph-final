import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import os
    import pathlib
    import subprocess
    import sys
    import tempfile
    return mo, os, pathlib, subprocess, sys, tempfile


@app.cell
def _(mo):
    mo.md(r"""
    # GKT ablation — Molab runner (shard `molab`)

    This runner uses `src/` from `paries243/graph-final@main`. Set `WANDB_API_KEY`
    and read-only `GH_TOKEN` in Molab Secrets/environment or a local `.env`.
    Press the buttons in order. No training/upload happens during setup.

    Defaults preserve the original grid (batch 128, no checkpointing, 3 workers), but
    `torch.compile` is off until compatibility is confirmed on the selected GPU.
    """)
    return


@app.cell
def _(mo, os, pathlib):
    def env_file():
        for candidate in (pathlib.Path.cwd() / ".env", pathlib.Path("/marimo/.env")):
            if candidate.exists():
                values = {}
                for line in candidate.read_text().splitlines():
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        key, value = line.split("=", 1)
                        values[key.strip()] = value.strip().strip("'\"")
                return values
        return {}

    dotenv = env_file()
    repo = mo.ui.text(value="paries243/graph-final", label="GitHub repo", full_width=True)
    branch = mo.ui.text(value="main", label="Branch")
    raw = mo.ui.text(value=dotenv.get("GKTAB_RAW_ARTIFACT", "23c11046-hcmus/gkt-ablation/assist2017-raw:v0"), label="Read-only raw artifact", full_width=True)
    entity = mo.ui.text(value=os.environ.get("WANDB_ENTITY", dotenv.get("WANDB_ENTITY", "")), label="W&B entity")
    project = mo.ui.text(value=os.environ.get("WANDB_PROJECT", dotenv.get("WANDB_PROJECT", "")), label="Writable W&B project")
    grid = mo.ui.dropdown(["configs/grid.yaml", "configs/grid-seed123.yaml", "configs/grid-seed2026.yaml"], value="configs/grid.yaml", label="Grid config")
    tiers = mo.ui.text(value="1,2,3", label="Tiers")
    workers = mo.ui.number(start=1, stop=16, value=3, label="Worker processes")
    steal = mo.ui.checkbox(value=True, label="Steal Colab leftovers")
    grad_ckpt = mo.ui.dropdown(["auto", "on", "off"], value="off", label="grad_ckpt")
    mem_fraction = mo.ui.number(start=0.1, stop=1.0, step=0.05, value=0.9, label="VRAM share")
    use_compile = mo.ui.checkbox(value=False, label="torch.compile GKT step")
    mo.vstack([mo.hstack([repo, branch]), raw, mo.hstack([entity, project, grid]), mo.hstack([tiers, workers, steal]), mo.hstack([grad_ckpt, mem_fraction, use_compile])])
    return branch, entity, grad_ckpt, grid, mem_fraction, project, raw, repo, steal, tiers, use_compile, workers


@app.cell
def _(entity, grid, os, pathlib, project, raw, subprocess, tempfile):
    REPO_DIR = os.path.abspath(os.environ.get("KT_REPO_DIR", "graph-final"))
    PKG_DIR = os.path.join(REPO_DIR, "src")
    CACHE = os.path.abspath(os.environ.get("GKTAB_CACHE", "gktab_cache"))

    def secret(name):
        value = os.environ.get(name, "")
        if not value:
            for candidate in (pathlib.Path.cwd() / ".env", pathlib.Path("/marimo/.env")):
                if candidate.exists():
                    for line in candidate.read_text().splitlines():
                        if line.strip().startswith(name + "="):
                            value = line.split("=", 1)[1].strip().strip("'\"")
                            break
                if value: break
        if not value: raise RuntimeError(f"Missing {name}; set Molab Secret/environment.")
        return value

    def run_env(use_wandb=False):
        env = dict(os.environ, GKTAB_CACHE=CACHE, GKTAB_RAW_ARTIFACT=raw.value, PYTHONUNBUFFERED="1")
        if use_wandb:
            env["WANDB_API_KEY"] = secret("WANDB_API_KEY")
        if entity.value: env["WANDB_ENTITY"] = entity.value
        if project.value: env["WANDB_PROJECT"] = project.value
        return env

    def stream(cmd, cwd=None, check=True, use_wandb=False):
        proc = subprocess.Popen(cmd, cwd=cwd, env=run_env(use_wandb), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            print(line, end="", flush=True)
        rc = proc.wait()
        if check and rc:
            raise RuntimeError(f"command failed with exit code {rc}: {cmd[0]}")
        return rc

    def wb_args(require_project=False):
        if require_project and not project.value:
            raise RuntimeError("Set the writable W&B project before an action.")
        args = []
        if entity.value: args += ["--entity", entity.value]
        if project.value: args += ["--project", project.value]
        return args

    def git(*args):
        env = run_env()
        with tempfile.NamedTemporaryFile("w", prefix="git-askpass-", delete=False) as askpass:
            askpass.write("#!/bin/sh\ncase \"$1\" in *Username*) printf '%s\n' x-access-token;; *) printf '%s\n' \"$GH_TOKEN\";; esac\n")
            path = askpass.name
        os.chmod(path, 0o700)
        env.update(GIT_ASKPASS=path, GIT_TERMINAL_PROMPT="0", GH_TOKEN=secret("GH_TOKEN"))
        try:
            result = subprocess.run(["git", "-c", "credential.helper=", *args], capture_output=True, text=True, env=env)
            if result.returncode:
                raise RuntimeError("git failed: " + result.stderr.strip())
            return result.stdout
        finally:
            os.unlink(path)

    return CACHE, PKG_DIR, REPO_DIR, git, stream, wb_args


@app.cell
def _(mo):
    setup_btn = mo.ui.run_button(label="1 · Clone/update repo + install")
    setup_btn
    return (setup_btn,)

@app.cell
def _(mo, subprocess):
    gpu_btn = mo.ui.run_button(label="GPU check (nvidia-smi)")
    gpu_btn
    return (gpu_btn,)

@app.cell
def _(gpu_btn, mo, subprocess):
    mo.stop(not gpu_btn.value, mo.md("Optional: check the selected GPU before cloning or installing."))
    result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"nvidia-smi failed with exit code {result.returncode}: {result.stderr.strip()}")
    print(result.stdout, end="")


@app.cell
def _(PKG_DIR, REPO_DIR, branch, git, mo, repo, setup_btn, stream, os):
    mo.stop(not setup_btn.value, mo.md("Press **1 · Clone/update repo + install**."))
    if not os.path.isdir(os.path.join(REPO_DIR, ".git")):
        if os.path.exists(REPO_DIR):
            raise RuntimeError(f"{REPO_DIR} exists but is not a git checkout")
        git("clone", "-q", "-b", branch.value, f"https://github.com/{repo.value}.git", REPO_DIR)
    else:
        remote = git("-C", REPO_DIR, "remote", "get-url", "origin").strip()
        if remote != f"https://github.com/{repo.value}.git": raise RuntimeError("unexpected repository origin")
        git("-C", REPO_DIR, "fetch", "-q", "origin", branch.value)
        git("-C", REPO_DIR, "checkout", "-q", branch.value)
        git("-C", REPO_DIR, "pull", "-q", "--ff-only", "origin", branch.value)
        if git("-C", REPO_DIR, "branch", "--show-current").strip() != branch.value: raise RuntimeError("checkout is not on requested branch")
    print(git("-C", REPO_DIR, "log", "-1", "--format=%h %s").strip())
    stream([__import__("sys").executable, "-m", "pip", "install", "-q", "-e", f"{PKG_DIR}[test]"])
    installed = True
    mo.md("Install **OK**")
    return installed,


@app.cell
def _(mo):
    check_btn = mo.ui.run_button(label="2 · Tests + benchmark")
    check_btn
    return (check_btn,)


@app.cell
def _(PKG_DIR, check_btn, installed, mo, stream):
    mo.stop(not (check_btn.value and installed), mo.md("Press **2 · Tests + benchmark** after step 1."))
    stream([__import__("sys").executable, "-m", "pytest", "-q", "tests"], cwd=PKG_DIR)
    stream([__import__("sys").executable, "-m", "gktab", "bench", "--batch-sizes", "128", "--ckpt", "off"], cwd=PKG_DIR)
    return


@app.cell
def _(mo):
    run_btn = mo.ui.run_button(label="3 · Run my shard of the grid", kind="success")
    run_btn
    return (run_btn,)


@app.cell
def _(PKG_DIR, grad_ckpt, grid, installed, mem_fraction, mo, run_btn, steal, stream, tiers, use_compile, wb_args, workers):
    mo.stop(not (run_btn.value and installed), mo.md("Press **3 · Run my shard of the grid** after step 1."))
    cmd = [__import__("sys").executable, "-m", "gktab", "run", "--grid", grid.value, *wb_args(True), "--shard", "molab", "--platform", "molab", "--tiers", tiers.value, "--workers", str(int(workers.value)), "--grad-ckpt", grad_ckpt.value, "--mem-fraction", str(mem_fraction.value)]
    if steal.value: cmd.append("--steal")
    if use_compile.value: cmd.append("--compile")
    stream(cmd, cwd=PKG_DIR, use_wandb=True)
    return


@app.cell
def _(mo):
    report_btn = mo.ui.run_button(label="4 · Status + report")
    report_btn
    return (report_btn,)


@app.cell
def _(CACHE, PKG_DIR, grid, installed, mo, os, report_btn, stream, wb_args):
    mo.stop(not (report_btn.value and installed), mo.md("Press **4 · Status + report**."))
    stream([__import__("sys").executable, "-m", "gktab", "status", "--grid", grid.value, *wb_args(True)], cwd=PKG_DIR, use_wandb=True)
    stream([__import__("sys").executable, "-m", "gktab", "report", "--grid", grid.value, *wb_args(True), "--out", os.path.join(CACHE, "report.csv")], cwd=PKG_DIR, use_wandb=True)
    return


if __name__ == "__main__":
    app.run()
