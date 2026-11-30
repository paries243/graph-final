"""Grid definition, job scheduling across platforms, and the worker process.

Coordination model (no extra infrastructure, W&B is the shared state):

* a job is *done* when a finished W&B run with ``config.job_id == job`` has ``test/auc``;
* a job is *taken* while such a run is in state ``running``;
* workers on the same machine additionally hold a file lock per job;
* if two platforms start the same job at the same moment, the younger run notices the older
  one right after ``wandb.init`` and aborts itself.

A disconnected Colab session leaves its run "running" until W&B marks it "crashed"
(a few minutes without heartbeat); after that the job becomes available again and restarts
from scratch (only best weights are stored, by design).
"""
from __future__ import annotations

import copy
import errno
import fcntl
import json
import os
import platform
import socket
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field

import yaml

META_KEYS = {"tier", "folds", "shard", "cost", "needs", "min_vram_gb"}
FAILED_STATES = {"failed", "crashed", "killed"}


@dataclass
class Job:
    job_id: str
    variant: str
    fold: int
    tier: int
    shard: str
    cost: float
    order: int
    needs: str | None
    min_vram_gb: float
    cfg: dict = field(repr=False)


def find_grid_file(path: str | None = None) -> str:
    if path is not None:
        if os.path.isfile(path):
            return os.path.abspath(path)
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)

    cands = [os.path.join(os.getcwd(), "configs", "grid.yaml"),
             os.path.join(os.path.dirname(__file__), "..", "configs", "grid.yaml"),
             os.path.join(os.environ.get("VIRTUAL_ENV", sys.prefix), "configs", "grid.yaml")]
    for c in cands:
        if os.path.isfile(c):
            return os.path.abspath(c)
    raise FileNotFoundError("configs/grid.yaml not found; pass --grid")


def load_grid(path: str) -> tuple[dict, list[Job]]:
    with open(path) as f:
        g = yaml.safe_load(f)
    jobs = []
    for order, (name, v) in enumerate(g["variants"].items()):
        v = dict(v or {})
        meta = {k: v.pop(k) for k in list(v) if k in META_KEYS}
        model = v.get("model", "gkt")
        cfg = {**g["defaults"].get("common", {}), **g["defaults"][model], **v}
        for fold in meta.get("folds", g["folds"]):
            job_id = f"{g['prefix']}-{name}-f{fold}"
            jcfg = dict(cfg, fold=int(fold), seed=int(g["seed"]), variant=name, job_id=job_id,
                        grid_prefix=g["prefix"], tier=int(meta["tier"]), shard=meta.get("shard", "any"))
            jobs.append(Job(job_id, name, int(fold), int(meta["tier"]), meta.get("shard", "any"),
                            float(meta.get("cost", 1.0)), order, meta.get("needs"),
                            float(meta.get("min_vram_gb", 0)), jcfg))
    return g, jobs


def static_graph_names(jobs) -> list[str]:
    from .graphs import is_static_graph
    return sorted({j.cfg["graph"] for j in jobs if j.cfg.get("model") == "gkt"
                   and j.cfg.get("graph_learner", "static") == "static" and is_static_graph(str(j.cfg.get("graph")))})


def dep_job_id(job: Job) -> str | None:
    return f"{job.cfg['grid_prefix']}-{job.needs}-f{job.fold}" if job.needs else None


def ordered_candidates(jobs, shard, steal, tiers=None, variants=None, folds=None) -> list[Job]:
    sel = [j for j in jobs if (tiers is None or j.tier in tiers) and (variants is None or j.variant in variants)
           and (folds is None or j.fold in folds)]
    own = sorted([j for j in sel if j.shard in (shard, "any")], key=lambda j: (j.tier, j.order, j.fold))
    other = sorted([j for j in sel if j.shard not in (shard, "any")], key=lambda j: (j.tier, -j.order, -j.fold))
    # dependencies of selected own jobs are pulled in front of them (e.g. dkt before dkt_graph)
    return own + (other if steal else [])


def status_of(records: list) -> tuple[str, int]:
    if any(r["done"] for r in records):
        return "done", 0
    if any(r["state"] == "running" for r in records):
        return "running", 0
    return "todo", sum(r["state"] in FAILED_STATES for r in records)


# ----------------------------------------------------------------------------- locking
class FileLock:
    def __init__(self, path):
        self.path = path
        self.fh = None

    def acquire(self) -> bool:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.fh = open(self.path, "w")
        try:
            fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            self.fh.close()
            self.fh = None
            return False

    def release(self):
        if self.fh:
            fcntl.flock(self.fh, fcntl.LOCK_UN)
            self.fh.close()
            self.fh = None


# ----------------------------------------------------------------------------- memory policy
# measured on a T4 (hidden=emb=64, C=102, L=200), peak GB per sequence without checkpointing
GB_PER_SEQ_NO_CKPT = 0.131         # eager   (B=64: 8.35 GB)
GB_PER_SEQ_NO_CKPT_COMPILED = 0.086  # torch.compile (B=64: 5.58 GB, B=128: 11.0 GB)
GB_VAE_NO_CKPT = 5.5               # dense C x C encoder/decoder at each step (measured on MPS), batch-independent


def gpu_info():
    import torch
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        return {"gpu": p.name, "vram_gb": round(p.total_memory / 2**30, 1)}
    return {"gpu": "none", "vram_gb": 0.0}


def decide_grad_ckpt(cfg: dict, mode: str, budget_gb: float) -> bool:
    if cfg.get("model") != "gkt":
        return False
    if mode in ("on", "off"):
        return mode == "on"
    scale = (cfg.get("hidden_dim", 64) + cfg.get("emb_size", 64)) / 128
    per_seq = GB_PER_SEQ_NO_CKPT_COMPILED if cfg.get("compile") else GB_PER_SEQ_NO_CKPT
    need = per_seq * scale * int(cfg["batch_size"])
    if cfg.get("graph_learner") == "vae":
        need += GB_VAE_NO_CKPT
    need = need * 1.1 + 0.5  # safety margin + CUDA context
    return need > budget_gb


# ----------------------------------------------------------------------------- one job
def _print(*a):
    print(*a, flush=True)


def run_one(job: Job, args, path: str, data_dir: str, graphs_dir: str) -> str:
    import torch
    import wandb

    from . import wandb_io
    from .data import read_data_config
    from .graphs import dkt_influence_graph, load_graph
    from .models import build_model
    from .train import pick_device, train_job

    cfg = copy.deepcopy(job.cfg)
    device = pick_device(args.device)
    info = gpu_info()
    budget = info["vram_gb"] * args.mem_fraction if device.type == "cuda" else 1e9
    if args.compile and cfg.get("model", "gkt") == "gkt":
        cfg["compile"] = True
    cfg["grad_ckpt"] = decide_grad_ckpt(cfg, args.grad_ckpt, budget)
    num_c = read_data_config(data_dir)["num_c"]
    entity, project = path.split("/")
    run = wandb.init(entity=entity, project=project, name=job.job_id, group=job.variant,
                     job_type=cfg["model"], tags=[f"tier{job.tier}", job.shard, args.platform],
                     config={**cfg, "platform": args.platform, "host": socket.gethostname(), **info,
                             "worker": args.worker_id, "torch": torch.__version__})
    try:
        # cross-platform duplicate check: the older run wins
        time.sleep(3)
        mine = _created(run, path)
        others = [r for r in wandb_io.api().runs(path, filters={"config.job_id": job.job_id})
                  if r.id != run.id and r.state == "running" and r.created_at <= mine]
        if others:
            _print(f"[{job.job_id}] already running elsewhere ({others[0].id}); aborting this duplicate")
            run.tags = run.tags + ("duplicate",)
            run.finish(exit_code=2)
            return "duplicate"

        data_art = read_data_config(data_dir).get("_artifact_version")
        if data_art:
            run.use_artifact(f"{path}/{wandb_io.PROCESSED_ARTIFACT}:{data_art}")
        graph = None
        if cfg["model"] == "gkt" and cfg.get("graph_learner", "static") == "static":
            if cfg["graph"] == "dkt":
                dep = dep_job_id(job)
                art = run.use_artifact(f"{path}/{wandb_io.model_artifact_name(dep)}:latest")
                d = art.download(root=os.path.join(args.cache, "deps", dep))
                with open(os.path.join(d, "config.json")) as f:
                    dcfg = json.load(f)
                dkt = build_model(dcfg, num_c).to(device)
                dkt.load_state_dict(torch.load(os.path.join(d, "model.pt"), map_location=device))
                graph = dkt_influence_graph(dkt, num_c, device)
                del dkt
            else:
                gver = open(os.path.join(graphs_dir, ".version")).read() if os.path.exists(
                    os.path.join(graphs_dir, ".version")) else "latest"
                run.use_artifact(f"{path}/{wandb_io.GRAPHS_ARTIFACT}:{gver}")
                graph = load_graph(graphs_dir, cfg["graph"], job.fold)

        run.define_metric("epoch")
        run.define_metric("*", step_metric="epoch")

        def log(rec):
            run.log(rec)
            _print(f"[{job.job_id}] ep {rec['epoch']:3d} loss {rec['train/loss']:.4f} "
                   f"vAUC {rec['valid/auc']:.4f} best {rec['best/valid_auc']:.4f}@{rec['best/epoch']} "
                   f"{rec['time/epoch_s']:.0f}s mem {rec['gpu/peak_mem_gb']:.1f}G")

        _print(f"[{job.job_id}] start on {info['gpu']} (grad_ckpt={cfg['grad_ckpt']}, batch={cfg['batch_size']})")
        try:
            result = train_job(cfg, data_dir, graph, device, log=log)
        except torch.OutOfMemoryError:
            if cfg.get("grad_ckpt"):
                raise
            _print(f"[{job.job_id}] OOM -> restarting with grad_ckpt=True (results are unaffected)")
            torch.cuda.empty_cache()
            cfg["grad_ckpt"] = True
            run.config.update({"grad_ckpt": True, "oom_restart": True}, allow_val_change=True)
            result = train_job(cfg, data_dir, graph, device, log=log)
        if graph is not None and cfg["graph"] == "dkt":
            result["graph"] = graph
        run.summary.update(result["summary"])
        wandb_io.upload_result(run, job.job_id, cfg, result)
        s = result["summary"]
        _print(f"[{job.job_id}] DONE test AUC {s['test/auc']:.4f} (best epoch {s['best_epoch']}, "
               f"{s['time/total_s'] / 60:.1f} min)")
        run.finish()
        return "done"
    except BaseException:
        traceback.print_exc()
        run.finish(exit_code=1)
        raise


def _created(run, path):
    from . import wandb_io
    try:
        return wandb_io.api().run(f"{path}/{run.id}").created_at
    except Exception:
        return "9999"


# ----------------------------------------------------------------------------- worker loop
def worker_main(args) -> None:
    import torch

    from . import wandb_io

    g, jobs = load_grid(args.grid)
    path = wandb_io.project_path(args.entity, args.project or g["project"])
    data_dir = os.path.join(args.cache, "processed")
    graphs_dir = os.path.join(args.cache, "graphs")
    if torch.cuda.is_available() and args.mem_fraction < 1:
        torch.cuda.set_per_process_memory_fraction(args.mem_fraction)
    vram = gpu_info()["vram_gb"]
    cands = ordered_candidates(jobs, args.shard, args.steal, args.tiers, args.variants, args.folds)
    cands = [j for j in cands if j.min_vram_gb <= vram or vram == 0]
    by_id = {j.job_id: j for j in jobs}
    tried, waited = set(), 0.0
    lock_dir = os.path.join(args.cache, "locks")
    while True:
        runs = wandb_io.runs_by_job(path, g["prefix"])
        picked, waiting = None, False
        for j in cands:
            if j.job_id in tried:
                continue
            st, n_failed = status_of(runs.get(j.job_id, []))
            if st != "todo" or n_failed >= args.max_attempts:
                continue
            dep = dep_job_id(j)
            if dep and status_of(runs.get(dep, []))[0] != "done":
                waiting = waiting or dep in by_id
                continue
            lock = FileLock(os.path.join(lock_dir, f"{j.job_id}.lock"))
            if not lock.acquire():
                continue
            # re-check with fresh state now that we hold the local lock
            fresh = {k: v for k, v in wandb_io.runs_by_job(path, g["prefix"]).items() if k == j.job_id}
            if status_of(fresh.get(j.job_id, []))[0] != "todo":
                lock.release()
                continue
            picked = (j, lock)
            break
        if picked is None:
            if waiting and waited < args.max_wait_min * 60:
                _print(f"[worker {args.worker_id}] waiting for dependencies ...")
                time.sleep(120)
                waited += 120
                continue
            _print(f"[worker {args.worker_id}] nothing left to do")
            return
        j, lock = picked
        waited = 0.0
        try:
            run_one(j, args, path, data_dir, graphs_dir)
        except KeyboardInterrupt:
            raise
        except Exception as e:  # keep the worker alive; the failed run is visible in W&B
            _print(f"[worker {args.worker_id}] job {j.job_id} failed: {type(e).__name__}: {e}")
        finally:
            lock.release()
            tried.add(j.job_id)
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass


# ----------------------------------------------------------------------------- launcher
def _pump(proc, tag):
    for line in iter(proc.stdout.readline, ""):
        sys.stdout.write(f"{tag} {line}")
        sys.stdout.flush()


def worker_cli_args(args, worker_id: int) -> list[str]:
    a = [sys.executable, "-m", "gktab", "worker", "--grid", args.grid, "--cache", args.cache,
         "--shard", args.shard, "--platform", args.platform, "--grad-ckpt", args.grad_ckpt,
         "--mem-fraction", f"{args.mem_fraction / args.workers:.4f}", "--max-attempts", str(args.max_attempts),
         "--max-wait-min", str(args.max_wait_min), "--worker-id", str(worker_id)]
    if args.entity:
        a += ["--entity", args.entity]
    if args.project:
        a += ["--project", args.project]
    if args.steal:
        a += ["--steal"]
    if args.compile:
        a += ["--compile"]
    if args.device:
        a += ["--device", args.device]
    for flag, vals in (("--tiers", args.tiers), ("--variants", args.variants), ("--folds", args.folds)):
        if vals:
            a += [flag, ",".join(map(str, vals))]
    return a


def launch(args) -> None:
    procs = []
    env = dict(os.environ, PYTHONUNBUFFERED="1", WANDB_SILENT="true", WANDB_CONSOLE="off")
    for i in range(args.workers):
        p = subprocess.Popen(worker_cli_args(args, i), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1, env=env)
        threading.Thread(target=_pump, args=(p, f"[w{i}]"), daemon=True).start()
        procs.append(p)
        time.sleep(20)  # stagger start-up so workers do not race for the first job
    try:
        for p in procs:
            p.wait()
    except KeyboardInterrupt:
        for p in procs:
            p.terminate()
        raise


def print_plan(g, jobs, runs, shard=None):
    from collections import Counter
    rows = Counter()
    cost = Counter()
    for j in jobs:
        st, _ = status_of(runs.get(j.job_id, []))
        rows[(j.shard, j.tier, st)] += 1
        if st != "done":
            cost[j.shard] += j.cost
    tot = sum(cost.values()) or 1
    print(f"grid prefix={g['prefix']}  jobs={len(jobs)}")
    for s in sorted({j.shard for j in jobs}):
        line = "  ".join(f"t{t}: " + "/".join(f"{rows[(s, t, st)]}{st[0]}" for st in ("done", "running", "todo"))
                         for t in sorted({j.tier for j in jobs}))
        print(f"  {s:6s} remaining cost {cost[s]:6.1f} ({100 * cost[s] / tot:4.1f}%)  |  {line}   (d/r/t = done/running/todo)")


def platform_name() -> str:
    if "COLAB_RELEASE_TAG" in os.environ or os.path.exists("/content"):
        return "colab"
    if os.environ.get("MARIMO") or "marimo" in sys.modules:
        return "molab"
    return platform.node()
