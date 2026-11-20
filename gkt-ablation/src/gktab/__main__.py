"""Command line: ``python -m gktab {prepare,bench,run,worker,status,report}``."""
from __future__ import annotations

import argparse
import os
import sys


def _ints(s):
    return [int(x) for x in s.split(",")] if s else None


def _strs(s):
    return s.split(",") if s else None


def _common(p):
    p.add_argument("--grid", default=None, help="path to configs/grid.yaml")
    p.add_argument("--entity", default=os.environ.get("WANDB_ENTITY"))
    p.add_argument("--project", default=None, help="defaults to grid.yaml `project`")
    p.add_argument("--cache", default=os.environ.get("GKTAB_CACHE", os.path.expanduser("~/.cache/gktab")))


def _sched(p):
    from .grid import platform_name
    p.add_argument("--shard", default="colab", help="which shard this platform owns (colab / molab)")
    p.add_argument("--steal", action="store_true", help="after the own shard, take other shards' leftovers")
    p.add_argument("--tiers", type=_ints, default=None, help="e.g. 0 or 1,2,3 (default: all)")
    p.add_argument("--variants", type=_strs, default=None)
    p.add_argument("--folds", type=_ints, default=None)
    p.add_argument("--grad-ckpt", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--mem-fraction", type=float, default=0.9, help="share of GPU memory for all workers together (run) / for this process (worker)")
    p.add_argument("--max-attempts", type=int, default=3,
                   help="skip jobs that failed/crashed this often (a Colab disconnect counts as a crash)")
    p.add_argument("--max-wait-min", type=float, default=180, help="max wait for dependencies")
    p.add_argument("--platform", default=platform_name())
    p.add_argument("--device", default=None)
    p.add_argument("--compile", action="store_true", help="torch.compile the GKT step (experimental)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gktab")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="download/create processed data + graph artifacts")
    _common(p)
    p.add_argument("--raw", default=os.environ.get("GKTAB_RAW_ARTIFACT", "assist2017-raw:v0"),
                   help="raw-data artifact, e.g. assist2017-raw:latest or entity/project/name:v0")

    p = sub.add_parser("bench", help="time/memory per training batch")
    p.add_argument("--batch-sizes", type=_ints, default=[16, 64, 128])
    p.add_argument("--learners", type=_strs, default=["static"])
    p.add_argument("--ckpt", type=_strs, default=["off", "on"])
    p.add_argument("--compile", action="store_true")
    p.add_argument("--device", default=None)

    p = sub.add_parser("run", help="prepare, then run the grid with N worker processes")
    _common(p)
    _sched(p)
    p.add_argument("--raw", default=os.environ.get("GKTAB_RAW_ARTIFACT", "assist2017-raw:v0"))
    p.add_argument("--workers", type=int, default=2)

    p = sub.add_parser("worker", help="(internal) one worker process")
    _common(p)
    _sched(p)
    p.add_argument("--worker-id", type=int, default=0)

    p = sub.add_parser("status", help="show grid progress from W&B")
    _common(p)

    p = sub.add_parser("report", help="aggregate finished runs")
    _common(p)
    p.add_argument("--ref", default="trans")
    p.add_argument("--bootstrap", type=int, default=0, help="paired bootstrap replicates (downloads predictions)")
    p.add_argument("--out", default=None, help="write the table as CSV")

    a = ap.parse_args(argv)

    if a.cmd == "bench":
        import torch

        from .bench import bench_one
        from .train import pick_device
        dev = pick_device(a.device)
        print(f"device: {dev} {torch.cuda.get_device_name(0) if dev.type == 'cuda' else ''}")
        for gl in a.learners:
            for ck in a.ckpt:
                for B in a.batch_sizes:
                    cfg = dict(model="gkt", hidden_dim=64, emb_size=64, dropout=0.5, graph_learner=gl,
                               grad_ckpt=(ck == "on"), compile=a.compile)
                    try:
                        r = bench_one(cfg, B, dev)
                        print(f"{gl:6s} ckpt={ck:3s} B={B:4d}  {r['s_per_batch']:.3f} s/batch  "
                              f"{r['seq_per_s']:7.1f} seq/s  peak {r['peak_gb']:.2f} GB  act {r['act_gb']:.2f} GB",
                              flush=True)
                    except torch.OutOfMemoryError:
                        print(f"{gl:6s} ckpt={ck:3s} B={B:4d}  OOM", flush=True)
                        torch.cuda.empty_cache()
        return

    from . import wandb_io
    from .grid import find_grid_file, launch, load_grid, print_plan, static_graph_names, worker_main
    a.grid = find_grid_file(a.grid)
    g, jobs = load_grid(a.grid)
    path = wandb_io.project_path(a.entity, a.project or g["project"])
    os.makedirs(a.cache, exist_ok=True)

    if a.cmd in ("prepare", "run"):
        data_dir = wandb_io.ensure_processed(path, a.raw, a.cache)
        graphs_dir = wandb_io.ensure_graphs(path, data_dir, static_graph_names(jobs), a.cache)
        print(f"data: {data_dir}\ngraphs: {graphs_dir}")
        if a.cmd == "prepare":
            return
        print_plan(g, jobs, wandb_io.runs_by_job(path, g["prefix"]))
        launch(a)
        print_plan(g, jobs, wandb_io.runs_by_job(path, g["prefix"]))
    elif a.cmd == "worker":
        worker_main(a)
    elif a.cmd == "status":
        from .grid import status_of
        runs = wandb_io.runs_by_job(path, g["prefix"])
        print_plan(g, jobs, runs)
        for j in sorted(jobs, key=lambda j: (j.tier, j.order, j.fold)):
            st, nf = status_of(runs.get(j.job_id, []))
            if st != "done":
                print(f"  {j.job_id:28s} {j.shard:6s} {st}{f' (failed x{nf})' if nf else ''}")
    elif a.cmd == "report":
        from .report import report
        report(path, g, ref=a.ref, bootstrap=a.bootstrap, out=a.out, cache=a.cache)


if __name__ == "__main__":
    sys.exit(main())
