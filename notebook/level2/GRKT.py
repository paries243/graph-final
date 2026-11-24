# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "marimo>=0.25.2",
#   "gdown",
#   "matplotlib",
#   "numpy>=2.0,<2.5",
#   "pandas>=2.2,<3",
#   "pykt-toolkit @ git+https://github.com/pykt-team/pykt-toolkit.git@ccbaf37b07e3e7ff7b2415475b2faacb967d54ea",
#   "entmax==1.3",
#   "einops",
#   "rarfile",
#   "scikit-learn",
#   "torch>=2.11",
#   "wandb==0.30.0",
#   "ipywidgets>=8.1",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # GRKT — Knowledge Tracing trên đồ thị (KDD 2024)

    Notebook triển khai Graph-based Knowledge Tracing (GRKT) theo bài báo KDD 2024 trên ASSISTments 2009/2017. Mã nguồn upstream: https://github.com/JJCui96/GRKT (commit `a46c79a87a7c3338b9d76f226202b514924efef3`). Notebook dùng toàn bộ dữ liệu và cùng giao thức split/target với DKT Level 2.
    """)
    return


@app.cell
def _():
    import os
    import sys
    import json
    import random
    import time
    import subprocess
    import importlib
    import importlib.metadata
    import shutil
    from pathlib import Path

    # Molab Secrets are written to .env but not exported to the kernel.
    _env_path = Path(".env")
    if _env_path.exists():
        for _env_line in _env_path.read_text().splitlines():
            _env_line = _env_line.strip()
            if _env_line and not _env_line.startswith("#") and "=" in _env_line:
                _env_key, _env_value = _env_line.split("=", 1)
                _env_key = _env_key.strip()
                if _env_key:
                    _env_value = _env_value.strip().strip('"').strip("'").strip()
                    if _env_key == "WANDB_API_KEY":
                        _env_value = "".join(_env_value.split())
                    if not os.environ.get(_env_key) or os.environ[_env_key].strip() == _env_value:
                        os.environ[_env_key] = _env_value
                    else:
                        os.environ.setdefault(_env_key, _env_value)

    import numpy
    import pandas
    import torch
    from torch import nn
    from torch.utils.data import DataLoader

    from sklearn.metrics import (
        log_loss,
        brier_score_loss,
        roc_auc_score,
    )

    import matplotlib.pyplot

    print("Libraries imported successfully!")
    try:
        import marimo
    except ImportError:
        marimo = None
    try:
        from IPython.display import display
    except ImportError:
        display = print
    try:
        import ipywidgets
    except ImportError:
        ipywidgets = None

    def detect_grkt_platform():
        if "google.colab" in sys.modules:
            return "colab"
        if marimo is not None:
            try:
                if marimo.running_in_notebook():
                    return "molab"
            except Exception:
                pass
        if marimo is not None and (
            os.environ.get("MARIMO_SESSION_ID")
            or os.environ.get("MARIMO_APP_ID")
            or os.environ.get("MARIMO_RUNTIME")
        ):
            return "molab"
        return "jupyter"

    grkt_platform = detect_grkt_platform()
    grkt_default_workspace = (
        Path("/content") if grkt_platform == "colab"
        else Path("/marimo") if grkt_platform == "molab"
        else Path.home() / "kt-workspace"
    )
    grkt_workspace = Path(os.environ.get("KT_WORKSPACE", grkt_default_workspace)).expanduser()
    grkt_workspace.mkdir(parents=True, exist_ok=True)

    def grkt_require_cuda():
        if not torch.cuda.is_available():
            raise RuntimeError("This GRKT operation requires a CUDA GPU; enable a GPU runtime first.")
        return torch.device("cuda")
    PYKT_UPSTREAM_REVISION = "ccbaf37b07e3e7ff7b2415475b2faacb967d54ea"
    def _grkt_pykt_is_pinned():
        try:
            _dist = importlib.metadata.distribution("pykt-toolkit")
            _direct = json.loads(_dist.read_text("direct_url.json") or "{}")
            return (
                _direct.get("vcs_info", {}).get("commit_id") == PYKT_UPSTREAM_REVISION
                and "github.com/pykt-team/pykt-toolkit"
                in _direct.get("url", "").rstrip("/").lower()
            )
        except (importlib.metadata.PackageNotFoundError, TypeError, json.JSONDecodeError):
            return False

    _grkt_workspace = Path(os.environ.get("KT_WORKSPACE", "/marimo")).expanduser()
    _grkt_checkout = _grkt_workspace / f"pykt-toolkit-{PYKT_UPSTREAM_REVISION[:12]}"
    _grkt_use_checkout = not _grkt_pykt_is_pinned()
    if _grkt_use_checkout:
        _grkt_workspace.mkdir(parents=True, exist_ok=True)
        _grkt_valid_checkout = False
        if (_grkt_checkout / ".git").is_dir():
            _grkt_head = subprocess.run(
                ["git", "-C", str(_grkt_checkout), "rev-parse", "HEAD"],
                check=False, capture_output=True, text=True,
            ).stdout.strip()
            _grkt_valid_checkout = _grkt_head == PYKT_UPSTREAM_REVISION
        if _grkt_checkout.exists() and not _grkt_valid_checkout:
            raise RuntimeError(
                f"Existing checkout {_grkt_checkout} is not the pinned revision; "
                "remove or rename it manually, then rerun the notebook."
            )
        if "pykt" in sys.modules:
            _grkt_loaded_path = Path(sys.modules["pykt"].__file__).resolve()
            if not _grkt_valid_checkout or not _grkt_loaded_path.is_relative_to(_grkt_checkout.resolve()):
                raise RuntimeError(
                    "A foreign pykt-toolkit is already loaded. Restart Molab "
                    "before installing the pinned checkout."
                )
        if not _grkt_valid_checkout:
            _grkt_tmp_checkout = _grkt_workspace / f".{_grkt_checkout.name}.tmp-{os.getpid()}"
            if _grkt_tmp_checkout.exists():
                shutil.rmtree(_grkt_tmp_checkout)
            subprocess.run(
                ["git", "clone", "--quiet", "https://github.com/pykt-team/pykt-toolkit.git", str(_grkt_tmp_checkout)],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(_grkt_tmp_checkout), "checkout", "--quiet", PYKT_UPSTREAM_REVISION],
                check=True,
            )
            _grkt_head = subprocess.run(
                ["git", "-C", str(_grkt_tmp_checkout), "rev-parse", "HEAD"],
                check=True, capture_output=True, text=True,
            ).stdout.strip()
            if _grkt_head != PYKT_UPSTREAM_REVISION:
                raise RuntimeError("Fetched pykt-toolkit checkout has the wrong revision.")
            _grkt_tmp_checkout.replace(_grkt_checkout)
        sys.path.insert(0, str(_grkt_checkout))
        _grkt_missing = [
            _name for _name in ("entmax", "einops")
            if importlib.util.find_spec(_name) is None
        ]
        if _grkt_missing:
            _grkt_pip = shutil.which("uv")
            _grkt_install = (
                [_grkt_pip, "pip", "install", "--python", sys.executable, "--no-deps"]
                if _grkt_pip else [sys.executable, "-m", "pip", "install", "--no-deps"]
            )
            _grkt_specs = [
                "entmax==1.3" if _name == "entmax" else "einops"
                for _name in _grkt_missing
            ]
            subprocess.run(_grkt_install + _grkt_specs, check=True)
            importlib.invalidate_caches()

    try:
        import pykt
    except ImportError as exc:
        raise RuntimeError(
            f"Pinned pykt-toolkit import failed (missing dependency: {exc})."
        ) from exc
    if _grkt_use_checkout and not Path(pykt.__file__).resolve().is_relative_to(_grkt_checkout.resolve()):
        raise RuntimeError("Imported pykt is outside the verified pinned checkout.")
    from pykt.datasets.data_loader import KTDataset

    GRKT_UPSTREAM_REPO = "https://github.com/JJCui96/GRKT"
    GRKT_UPSTREAM_REVISION = "a46c79a87a7c3338b9d76f226202b514924efef3"
    print("GRKT upstream:", GRKT_UPSTREAM_REPO, GRKT_UPSTREAM_REVISION)
    GRKT_ASSIST2017_GZ_SHA256 = "c6e21e4d65c036a08aeec11ef72eb689b0d8609cd5719052d1ea946055107a6b"
    GRKT_ASSIST2017_CSV_SHA256 = "b5b366b11d9250af319f3117c5ccb39544fd72379026bfd33514e4bbd047bf73"

    # Shared canonical pyKT folds, chunks and target provenance.
    def export_pykt_sequences(events, seq_len, output_path):
        """Write native KTDataset rows and aligned report/XAI provenance."""
        required = {"user_id", "event_pos", "skill_idx", "correct", "split", "problem_id", "concept_id"}
        missing = required.difference(events.columns)
        if missing:
            raise ValueError(f"Events missing required columns: {sorted(missing)}")
        if seq_len < 1:
            raise ValueError("seq_len must be positive")
        fold_by_split = {"train": 0, "valid": 1, "test": 2}
        ordered = events.sort_values(["user_id", "event_pos"], kind="stable")
        if ordered.groupby("user_id", sort=False)["split"].nunique().gt(1).any():
            raise ValueError("A student appears in more than one split")
        rows, expected_target_count, target_count = [], 0, 0
        for (student_id, split), group in ordered.groupby(["user_id", "split"], sort=False):
            if split not in fold_by_split:
                raise ValueError(f"Unknown split {split!r}")
            positions = group["event_pos"].to_numpy(dtype="int64")
            concepts = group["skill_idx"].to_numpy(dtype="int64")
            responses = group["correct"].to_numpy(dtype="int64")
            problem_ids = group["problem_id"].astype(str).tolist()
            concept_ids = group["concept_id"].astype(str).tolist()
            if len(positions) != len(concepts) or len(concepts) != len(responses):
                raise ValueError(f"Misaligned events for student {student_id!r}")
            if len(positions) > 1 and not (positions[1:] > positions[:-1]).all():
                raise ValueError(f"Non-increasing event_pos for student {student_id!r}")
            if not set(responses.tolist()) <= {0, 1}:
                raise ValueError(f"Invalid response for student {student_id!r}")
            expected_target_count += max(len(positions) - 1, 0)
            covered_until = 1
            for chunk_index, start in enumerate(range(0, max(len(concepts) - 1, 0), seq_len)):
                if start + 1 != covered_until:
                    raise ValueError(f"Chunk target gap/overlap for student {student_id!r}")
                end = min(start + seq_len + 1, len(concepts))
                length = end - start
                if length < 2:
                    continue
                cseq = concepts[start:end].tolist() + [-1] * (seq_len + 1 - length)
                rseq = responses[start:end].tolist() + [-1] * (seq_len + 1 - length)
                smask = [0] + [1] * (length - 1) + [-1] * (seq_len + 1 - length)
                rows.append({
                    "fold": fold_by_split[split],
                    "questions": ",".join(map(str, cseq)),
                    "concepts": ",".join(map(str, cseq)),
                    "responses": ",".join(map(str, rseq)),
                    "selectmasks": ",".join(map(str, smask)),
                    "split": split,
                    "student_id": str(student_id),
                    "chunk_index": chunk_index,
                    "event_positions": json.dumps(positions[start:end].tolist(), separators=(",", ":")),
                    "problem_ids": json.dumps(problem_ids[start:end], ensure_ascii=False, separators=(",", ":")),
                    "concept_ids": json.dumps(concept_ids[start:end], ensure_ascii=False, separators=(",", ":")),
                })
                target_count += length - 1
                covered_until = end
            if covered_until != len(positions):
                raise ValueError(f"Uncovered next-event targets for student {student_id!r}")
        if not rows:
            raise ValueError("No student sequence with at least two interactions")
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        frame = pandas.DataFrame(rows)
        frame.to_csv(output_path, index=False)
        assert set(frame["fold"].unique()) <= {0, 1, 2}
        assert frame[["split", "student_id"]].notna().all().all()
        assert target_count == expected_target_count
        return frame

    return (
        DataLoader,
        GRKT_ASSIST2017_CSV_SHA256,
        GRKT_ASSIST2017_GZ_SHA256,
        GRKT_UPSTREAM_REPO,
        GRKT_UPSTREAM_REVISION,
        KTDataset,
        PYKT_UPSTREAM_REVISION,
        Path,
        brier_score_loss,
        display,
        export_pykt_sequences,
        grkt_platform,
        grkt_require_cuda,
        grkt_workspace,
        ipywidgets,
        json,
        log_loss,
        marimo,
        matplotlib,
        numpy,
        os,
        pandas,
        random,
        roc_auc_score,
        subprocess,
        sys,
        time,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Môi trường, dữ liệu và điều khiển

    Dữ liệu dùng `pykt-toolkit` ghim tại `ccbaf37b07e3e7ff7b2415475b2faacb967d54ea` (kèm `entmax==1.3`) để tạo `KTDataset` giống hệt Cấp độ 1; mô hình là mã `GRKT` upstream ghim tại `a46c79a87a7c3338b9d76f226202b514924efef3`. Cài dependency theo `src/requirements-level2.txt` trước khi chạy; notebook không tự nâng cấp gói. GRKT cần CUDA chỉ khi bật smoke test, training, evaluation, analysis hoặc report; mọi cờ mặc định tắt nên có thể mở notebook trên CPU. Các cờ chạy mặc định tắt: bật `grkt_run_data_pipeline`, rồi `grkt_run_training`, rồi `grkt_run_evaluation`; `grkt_run_smoke_test` là tùy chọn. Mỗi seed huấn luyện tối đa 25 epoch, dừng sớm sau 10 epoch không tăng AUC validation. Chỉ tái sử dụng checkpoint có đúng cấu hình, revision, đồ thị và ánh xạ khái niệm.
    Mỗi lượt chạy hoàn tất được sao lưu lên W&B và khôi phục khi khởi động lại, vì sandbox Molab có thể bị thu hồi.
    """)
    return


@app.cell
def _():
    grkt_dataset = "assist2009"
    grkt_run_data_pipeline = False
    grkt_run_smoke_test = False
    grkt_run_training = False
    grkt_run_evaluation = False
    grkt_run_analysis = False
    grkt_run_report = False
    grkt_wandb_run_backup = False
    grkt_wandb_entity = "25c1101716-i-h-c-qu-c-gia-tp-hcm"
    grkt_wandb_project = "kt-level2"
    return (
        grkt_dataset,
        grkt_run_analysis,
        grkt_run_data_pipeline,
        grkt_run_evaluation,
        grkt_run_report,
        grkt_run_smoke_test,
        grkt_run_training,
        grkt_wandb_entity,
        grkt_wandb_project,
        grkt_wandb_run_backup,
    )


@app.cell
def _(
    GRKT_UPSTREAM_REPO,
    GRKT_UPSTREAM_REVISION,
    PYKT_UPSTREAM_REVISION,
    grkt_dataset,
):
    grkt_cfg = {
        "dataset": grkt_dataset,
        "sample_fraction": 1.0,
        "split_seed": 42,
        "split_ratios": [0.70, 0.15, 0.15],
        "min_interactions": 3,
        "dataset_namespace": grkt_dataset,
        "seq_len": 100,
        "batch_size": 128,
        "d_hidden": 128,
        "k_hidden": 16,
        "k_hop": 1,
        "thresh": 0.6,
        "tau": 0.2,
        "alpha": 0.01,
        "pos_mode": "sigmoid",
        "rel_pre_cold_thresh": 5,
        "graph_construction": "train_only_grkt_rel_pre_statistics",
        "time_mode": "step_index",
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "max_epochs": 25,
        "patience": 10,
        "seeds": [42, 123, 2026],
        "implementation": "grkt-upstream",
        "upstream_repo": GRKT_UPSTREAM_REPO,
        "upstream_revision": GRKT_UPSTREAM_REVISION,
        "pykt_revision": PYKT_UPSTREAM_REVISION,
        "experiment_name": f"GRKT_{grkt_dataset}",
    }

    print("Configuration initialized!")
    print("Dataset:", grkt_cfg["dataset"])
    print("Graph construction:", grkt_cfg["graph_construction"])
    print("Training seeds:", grkt_cfg["seeds"])
    return (grkt_cfg,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Cấu hình GRKT

    | Nhóm | Giá trị |
    |---|---|
    | Dataset và split | ASSISTments 2009/2017; toàn bộ dữ liệu, chia 70/15/15 cố định |
    | Đồ thị | `rel_map` và `pre_map`, chỉ thống kê sự kiện train |
    | GRKT | `d_hidden=128`, `k_hidden=16`, `k_hop=1`, `thresh=0.6`, `tau=0.2`, `alpha=0.01` |
    | Huấn luyện | Adam, learning rate `0.001`, weight decay `0.0`, tối đa 25 epoch, patience 10 |

    Thời gian được biểu diễn bằng chỉ số bước (`step_index`) cho cả hai dataset. Các giá trị khác theo mặc định upstream GRKT, ngoại trừ số epoch và patience.
    """)
    return


@app.cell
def _(grkt_cfg, grkt_run_data_pipeline, grkt_workspace, json):
    if grkt_run_data_pipeline:
        grkt_root = grkt_workspace / "kt_grkt"

        grkt_dataset_namespace = grkt_cfg["dataset"]

        grkt_root = grkt_root / grkt_dataset_namespace


        grkt_data_dir = grkt_root / "data"

        grkt_processed_dir = grkt_data_dir / "processed"


        grkt_output_dir = grkt_root / "outputs"

        grkt_checkpoint_dir = grkt_output_dir / "checkpoints"

        grkt_metrics_dir = grkt_output_dir / "metrics"

        grkt_figures_dir = grkt_output_dir / "figures"

        grkt_explain_dir = grkt_output_dir / "explanations"


        # Create directories

        grkt_root.mkdir(parents=True, exist_ok=True)

        grkt_data_dir.mkdir(parents=True, exist_ok=True)

        grkt_processed_dir.mkdir(parents=True, exist_ok=True)


        grkt_output_dir.mkdir(parents=True, exist_ok=True)

        grkt_checkpoint_dir.mkdir(parents=True, exist_ok=True)

        grkt_metrics_dir.mkdir(parents=True, exist_ok=True)

        grkt_figures_dir.mkdir(parents=True, exist_ok=True)

        grkt_explain_dir.mkdir(parents=True, exist_ok=True)


        # Save experiment config

        (grkt_root / "config.json").write_text(
            json.dumps(grkt_cfg, indent=2),
            encoding="utf-8"
        )

        print("Directories initialized!")

        print("Root:", grkt_root)

        print("Dataset:", grkt_data_dir)

        print("Checkpoints:", grkt_checkpoint_dir)

        print("Metrics:", grkt_metrics_dir)

        print("Figures:", grkt_figures_dir)
    return (
        grkt_checkpoint_dir,
        grkt_data_dir,
        grkt_figures_dir,
        grkt_metrics_dir,
        grkt_processed_dir,
    )


@app.cell
def _(
    grkt_cfg,
    grkt_require_cuda,
    grkt_run_analysis,
    grkt_run_evaluation,
    grkt_run_report,
    grkt_run_smoke_test,
    grkt_run_training,
    numpy,
    random,
    sys,
    torch,
):
    grkt_device = grkt_require_cuda() if (grkt_run_smoke_test or grkt_run_training or grkt_run_evaluation or grkt_run_analysis or grkt_run_report) else torch.device("cpu")

    def grkt_set_seed(seed):

        random.seed(seed)
        numpy.random.seed(seed)
        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    grkt_set_seed(grkt_cfg["split_seed"])

    print("=" * 50)
    print("GRKT ENVIRONMENT")
    print("=" * 50)

    print("Python:", sys.version.split()[0])
    print("PyTorch:", torch.__version__)
    print("Device:", grkt_device)

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

        print(
            "GPU Memory (GB):",
            round(
                torch.cuda.get_device_properties(0).total_memory
                / (1024 ** 3),
                2
            )
        )

    print("\nExperiment:", grkt_cfg["experiment_name"])
    print("Random seed:", grkt_cfg["split_seed"])

    print("\nSECTION 1 COMPLETED!")
    return grkt_device, grkt_set_seed


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Chuẩn bị dữ liệu và chia cố định

    Làm sạch toàn bộ tương tác ASSISTments 2009/2017, rồi chia học viên không chồng lấn theo tỷ lệ 70/15/15 với seed cố định.
    """)
    return


@app.cell
def _(
    GRKT_ASSIST2017_CSV_SHA256,
    GRKT_ASSIST2017_GZ_SHA256,
    Path,
    gdown,
    grkt_cfg,
    grkt_data_dir,
    grkt_run_data_pipeline,
    os,
):
    def grkt_download_dataset(data_dir):
        import gzip
        import hashlib
        import shutil

        if grkt_cfg["dataset"] == "assist2009":
            dataset_path = data_dir / "skill_builder_data_corrected_collapsed.csv"
            if dataset_path.exists() and dataset_path.stat().st_size > 1_000_000:
                return dataset_path
            import importlib.util
            result = gdown.download(id="1NNXHFRxcArrU0ZJSb9BIL56vmUt5FhlE", output=str(dataset_path), quiet=False)
            if result is None or not dataset_path.exists() or dataset_path.stat().st_size < 1_000_000:
                raise RuntimeError("ASSISTments 2009 download failed")
            return dataset_path
        if grkt_cfg["dataset"] != "assist2017":
            raise ValueError(f"Unsupported dataset: {grkt_cfg['dataset']}")
        import wandb
        gz_name = "anonymized_full_release_competition_dataset.csv.gz"
        gz_path = data_dir / gz_name
        if not gz_path.exists():
            api_key = os.environ.get("WANDB_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError("WANDB_API_KEY is required to download ASSISTments 2017")
            wandb.login(key=api_key, relogin=False)
            artifact = wandb.Api().artifact(
                "25c1101716-i-h-c-qu-c-gia-tp-hcm/kt-level2/assist2017-raw:v0",
                type="dataset",
            )
            artifact_dir = artifact.download(root=str(data_dir / "_assist2017_artifact"))
            candidates = list(Path(artifact_dir).rglob(gz_name))
            if len(candidates) != 1:
                raise RuntimeError(f"ASSISTments 2017 artifact file missing or ambiguous: {candidates}")
            shutil.copyfile(candidates[0], gz_path)
        if hashlib.sha256(gz_path.read_bytes()).hexdigest() != GRKT_ASSIST2017_GZ_SHA256:
            raise RuntimeError("ASSISTments 2017 gzip SHA256 mismatch")
        digest = hashlib.sha256()
        with gzip.open(gz_path, "rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != GRKT_ASSIST2017_CSV_SHA256:
            raise RuntimeError("ASSISTments 2017 CSV SHA256 mismatch")
        return gz_path

    if grkt_run_data_pipeline:
        grkt_raw_path = grkt_download_dataset(grkt_data_dir)
        print("Dataset:", grkt_raw_path)
    return (grkt_raw_path,)


@app.cell
def _(
    grkt_cfg,
    grkt_data_dir,
    grkt_raw_path,
    grkt_run_data_pipeline,
    numpy,
    pandas,
):
    def grkt_clean_assist2009(raw_path):
        columns = ["user_id", "problem_id", "skill_id", "correct", "order_id"]
        df = pandas.read_csv(
            raw_path, usecols=columns,
            dtype={"user_id": "string", "problem_id": "string", "skill_id": "string"},
            encoding="cp1252", low_memory=False,
        )
        df["raw_position"] = numpy.arange(len(df), dtype="int64")
        df = df.dropna(subset=columns).copy()
        df["correct"] = pandas.to_numeric(df["correct"], errors="coerce")
        df["order_id"] = pandas.to_numeric(df["order_id"], errors="coerce")
        df = df[df["correct"].isin([0, 1]) & df["order_id"].notna()].copy()
        for column in ["user_id", "problem_id", "skill_id"]:
            df[column] = df[column].str.strip()
        df = df[
            ~df["skill_id"].str.lower().isin(["", "nan", "none", "null", "na"])
            & (df["user_id"].str.len() > 0) & (df["problem_id"].str.len() > 0)
        ].copy()
        return df.drop_duplicates(
            subset=["user_id", "order_id", "problem_id"], keep="first"
        ).sort_values(["user_id", "order_id", "raw_position"], kind="stable").reset_index(drop=True)

    def grkt_clean_assist2017(raw_path):
        raw = pandas.read_csv(
            raw_path,
            usecols=["studentId", "skill", "problemId", "startTime", "correct"],
            dtype={"studentId": "string", "skill": "string", "problemId": "string"},
            compression="gzip" if raw_path.suffix == ".gz" else None,
            low_memory=False,
        )
        raw["raw_position"] = numpy.arange(len(raw), dtype="int64")
        raw["correct"] = pandas.to_numeric(raw["correct"], errors="coerce")
        raw["startTime"] = pandas.to_datetime(raw["startTime"], errors="coerce", utc=True)
        raw = raw.dropna(subset=["studentId", "skill", "problemId", "startTime", "correct"])
        raw = raw[raw["correct"].isin([0, 1])].copy()
        for column in ["studentId", "skill", "problemId"]:
            raw[column] = raw[column].str.strip()
        raw = raw[
            (raw["studentId"].str.len() > 0) & (raw["skill"].str.len() > 0)
            & (raw["problemId"].str.len() > 0)
        ].copy()
        raw = raw.sort_values(["studentId", "startTime", "raw_position"], kind="stable")
        canonical = pandas.DataFrame({
            "user_id": raw["studentId"], "problem_id": raw["problemId"],
            "skill_id": raw["skill"], "correct": raw["correct"],
            "order_id": raw["startTime"].astype("int64"),
        })
        canonical_path = grkt_data_dir / "_assist2017_canonical.csv"
        canonical.to_csv(canonical_path, index=False)
        try:
            return grkt_clean_assist2009(canonical_path)
        finally:
            canonical_path.unlink(missing_ok=True)

    if grkt_run_data_pipeline:
        if grkt_cfg["dataset"] == "assist2009":
            grkt_clean_df = grkt_clean_assist2009(grkt_raw_path)
        elif grkt_cfg["dataset"] == "assist2017":
            grkt_clean_df = grkt_clean_assist2017(grkt_raw_path)
        else:
            raise ValueError(f"Unsupported dataset: {grkt_cfg['dataset']}")
        print("\nSection 2.2 completed!")
    return (grkt_clean_df,)


@app.cell
def _(grkt_cfg, grkt_clean_df, grkt_run_data_pipeline, numpy):
    def grkt_create_student_split(df, cfg):

        # Filter students
        counts = df.groupby("user_id").size()

        eligible_users = counts[
            counts >= cfg["min_interactions"]
        ].index

        filtered = df[
            df["user_id"].isin(eligible_users)
        ].copy()

        # Sample students
        users = numpy.asarray(
            sorted(filtered["user_id"].unique())
        )

        rng = numpy.random.default_rng(
            cfg["split_seed"]
        )

        n_sample = min(
            max(
                3,
                round(
                    len(users) * cfg["sample_fraction"]
                )
            ),
            len(users)
        )

        selected = rng.permutation(users)[:n_sample]

        # Split ratios
        train_ratio, valid_ratio, _ = (
            cfg["split_ratios"]
        )

        n_train = int(n_sample * train_ratio)
        n_valid = int(n_sample * valid_ratio)

        split_map = {}

        for user in selected[:n_train]:
            split_map[str(user)] = "train"

        for user in selected[n_train:n_train + n_valid]:
            split_map[str(user)] = "valid"

        for user in selected[n_train + n_valid:]:
            split_map[str(user)] = "test"

        # Assign split
        filtered = filtered[
            filtered["user_id"].isin(selected)
        ].copy()

        filtered["split"] = filtered[
            "user_id"
        ].map(split_map)

        print("===== STUDENT SPLIT =====")
        print("Selected students:", len(selected))

        print(
            filtered.groupby("split").agg(
                students=("user_id", "nunique"),
                interactions=("correct", "size")
            ).to_string()
        )

        return filtered, split_map
    if grkt_run_data_pipeline:
        grkt_split_df, grkt_split_map = grkt_create_student_split(grkt_clean_df, grkt_cfg)
        print("\nSection 2.3 completed!")
    return grkt_split_df, grkt_split_map


@app.cell
def _(grkt_run_data_pipeline, grkt_split_df):
    def grkt_prepare_concepts(df):

        processed = df.copy()

        # 1. PARSE MULTI-SKILL

        def parse_skills(value):
            return list(dict.fromkeys(
                token.strip()
                for token in str(value).split("_")
                if token.strip()
            ))

        processed["skill_tokens"] = processed[
            "skill_id"
        ].map(parse_skills)

        processed = processed[
            processed["skill_tokens"].map(len) > 0
        ].copy()

        # First concept for baseline
        processed["concept_id"] = processed[
            "skill_tokens"
        ].map(lambda tokens: tokens[0])

        # 2. BUILD VOCABULARY

        all_skills = sorted({
            skill
            for tokens in processed["skill_tokens"]
            for skill in tokens
        })

        skill_map = {
            skill: index
            for index, skill in enumerate(all_skills)
        }

        processed["skill_idx"] = processed[
            "concept_id"
        ].map(skill_map).astype("int64")

        # 3. EVENT POSITIONS

        processed["correct"] = processed[
            "correct"
        ].astype("int64")

        processed["order_id"] = processed[
            "order_id"
        ].astype("int64")

        processed["event_pos"] = processed.groupby(
            "user_id",
            sort=False
        ).cumcount()

        # 4. FINAL EVENT FORMAT

        events = processed[
            [
                "user_id",
                "problem_id",
                "order_id",
                "event_pos",
                "skill_id",
                "concept_id",
                "skill_idx",
                "correct",
                "split"
            ]
        ].copy()

        print("===== CONCEPT MAPPING =====")
        print("Concepts:", len(skill_map))
        print("Interactions:", len(events))
        print("Students:", events["user_id"].nunique())

        return events, skill_map
    if grkt_run_data_pipeline:
        grkt_events, grkt_skill_map = grkt_prepare_concepts(grkt_split_df)
        grkt_n_skills = len(grkt_skill_map)
        print("Number of GRKT concepts:", grkt_n_skills)
        print("\nSection 2.4 completed!")
    return grkt_events, grkt_n_skills, grkt_skill_map


@app.cell
def _(
    grkt_events,
    grkt_processed_dir,
    grkt_run_data_pipeline,
    grkt_skill_map,
    grkt_split_map,
    json,
):
    def grkt_save_preprocessed_data(
        events,
        skill_map,
        split_map,
        output_dir
    ):
        import hashlib

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # Save events
        events_path = (
            output_dir / "events_with_split.csv"
        )

        events.to_csv(
            events_path,
            index=False
        )

        # Save concept vocabulary
        (
            output_dir / "concept_to_idx.json"
        ).write_text(
            json.dumps(skill_map, indent=2),
            encoding="utf-8"
        )

        # Save student splits
        (
            output_dir / "student_split.json"
        ).write_text(
            json.dumps(split_map, indent=2),
            encoding="utf-8"
        )

        # DATASET STATISTICS

        stats = (
            events.groupby("split")
            .agg(
                students=("user_id", "nunique"),
                interactions=("correct", "size"),
                correct_rate=("correct", "mean"),
                concepts=("skill_idx", "nunique")
            )
            .reset_index()
        )

        stats.to_csv(
            output_dir / "dataset_statistics.csv",
            index=False
        )

        # REPRODUCIBILITY FINGERPRINT

        canonical = events.sort_values(
            ["user_id", "event_pos"]
        )[
            [
                "user_id",
                "event_pos",
                "skill_idx",
                "correct",
                "split"
            ]
        ].to_csv(index=False)

        fingerprint = hashlib.sha256(
            canonical.encode("utf-8")
        ).hexdigest()

        (
            output_dir / "dataset_fingerprint.txt"
        ).write_text(
            fingerprint,
            encoding="utf-8"
        )

        print("===== DATASET STATISTICS =====")
        print(stats.to_string(index=False))

        print("\nTotal students:", events["user_id"].nunique())
        print("Total interactions:", len(events))
        print("Total concepts:", len(skill_map))
        print("Fingerprint:", fingerprint)
        print("\nSaved to:", output_dir)

        return stats, fingerprint

    if grkt_run_data_pipeline:

        grkt_dataset_stats, grkt_dataset_fingerprint = (
            grkt_save_preprocessed_data(
                events=grkt_events,
                skill_map=grkt_skill_map,
                split_map=grkt_split_map,
                output_dir=grkt_processed_dir
            )
        )


        print("\nSECTION 2 COMPLETED!")
    return (grkt_dataset_fingerprint,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Đồ thị GRKT: tương tự và tiên quyết

    Hai ma trận rel/pre được xây chỉ từ các sự kiện train. ASSIST không có thời gian thực; `times` dùng chỉ số bước trong chuỗi.
    """)
    return


@app.cell
def _(grkt_cfg, grkt_events, grkt_n_skills, grkt_run_data_pipeline, numpy):
    def grkt_build_rel_pre_maps(events, n_skills, cold_thresh=5):
        train = events[events["split"] == "train"].sort_values(
            ["user_id", "event_pos"], kind="stable"
        )
        tt = numpy.zeros((n_skills + 1, n_skills + 1), dtype=numpy.float64)
        tf = numpy.zeros_like(tt)
        ft = numpy.zeros_like(tt)
        ff = numpy.zeros_like(tt)

        for _, group in train.groupby("user_id", sort=False):
            t = numpy.zeros(n_skills + 1, dtype=numpy.float64)
            f = numpy.zeros(n_skills + 1, dtype=numpy.float64)
            for row in group.itertuples(index=False):
                know = int(row.skill_idx) + 1
                if int(row.correct):
                    tt[:, know] += t
                    tt[know, :] += t
                    ft[:, know] += f
                    tf[know, :] += f
                    t[know] += 1
                else:
                    ff[:, know] += f
                    ff[know, :] += f
                    tf[:, know] += t
                    ft[know, :] += t
                    f[know] += 1

        rel_total = tt + ff + tf + ft
        pre_total = tf + ft
        rel_filt = rel_total >= 4 * cold_thresh
        pre_filt = pre_total >= 2 * cold_thresh
        rel_map = (tt + ff) / numpy.clip(rel_total, 1, None)
        pre_map = ft / numpy.clip(pre_total, 1, None)
        numpy.fill_diagonal(rel_map, 0)
        numpy.fill_diagonal(pre_map, 0)
        rel_map *= rel_filt
        pre_map *= pre_filt
        rel_map[0, :] = rel_map[:, 0] = 0
        pre_map[0, :] = pre_map[:, 0] = 0
        stats = {
            "train_interactions": int(len(train)),
            "learners": int(train["user_id"].nunique()),
            "cold_threshold": int(cold_thresh),
            "rel_edges": int(numpy.count_nonzero(rel_map)),
            "pre_edges": int(numpy.count_nonzero(pre_map)),
        }
        return rel_map.astype(numpy.float32), pre_map.astype(numpy.float32), stats

    if grkt_run_data_pipeline:
        (
            grkt_rel_map,
            grkt_pre_map,
            grkt_graph_stats,
        ) = grkt_build_rel_pre_maps(
            grkt_events,
            grkt_n_skills,
            grkt_cfg["rel_pre_cold_thresh"],
        )
    return (
        grkt_build_rel_pre_maps,
        grkt_graph_stats,
        grkt_pre_map,
        grkt_rel_map,
    )


@app.cell
def _(
    grkt_n_skills,
    grkt_pre_map,
    grkt_rel_map,
    grkt_run_data_pipeline,
    numpy,
):
    if grkt_run_data_pipeline:
        assert grkt_rel_map.shape == (grkt_n_skills + 1, grkt_n_skills + 1)
        assert grkt_pre_map.shape == grkt_rel_map.shape
        assert numpy.all(grkt_rel_map[0, :] == 0)
        assert numpy.all(grkt_rel_map[:, 0] == 0)
        assert numpy.all(grkt_pre_map[0, :] == 0)
        assert numpy.all(grkt_pre_map[:, 0] == 0)
        assert numpy.allclose(numpy.diag(grkt_rel_map), 0)
        assert numpy.allclose(numpy.diag(grkt_pre_map), 0)
        assert numpy.all((0 <= grkt_rel_map) & (grkt_rel_map <= 1))
        assert numpy.all((0 <= grkt_pre_map) & (grkt_pre_map <= 1))
    return


@app.cell
def _(
    grkt_figures_dir,
    grkt_graph_stats,
    grkt_pre_map,
    grkt_processed_dir,
    grkt_rel_map,
    grkt_run_data_pipeline,
    json,
    matplotlib,
    numpy,
    pandas,
):
    def grkt_export_graph(rel_map, pre_map, data_dir, figures_dir, stats):
        data_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)
        numpy.save(data_dir / "grkt_rel_map.npy", rel_map)
        numpy.save(data_dir / "grkt_pre_map.npy", pre_map)
        source, target = numpy.nonzero((rel_map != 0) | (pre_map != 0))
        edges = pandas.DataFrame({
            "source": source,
            "target": target,
            "rel": rel_map[source, target],
            "pre": pre_map[source, target],
        })
        edges.to_csv(data_dir / "grkt_graph_edges.csv", index=False)
        graph_stats = {
            **stats,
            "n_skills": int(rel_map.shape[0] - 1),
            "rel_edges": int(numpy.count_nonzero(rel_map)),
            "pre_edges": int(numpy.count_nonzero(pre_map)),
            "source_split": "train",
        }
        (data_dir / "grkt_graph_stats.json").write_text(
            json.dumps(graph_stats, indent=2), encoding="utf-8"
        )
        fig, axes = matplotlib.pyplot.subplots(1, 2, figsize=(10, 4))
        for axis, matrix, title in zip(
            axes, (rel_map, pre_map), ("GRKT similarity", "GRKT prerequisite")
        ):
            image = axis.imshow(
                matrix, cmap="viridis", aspect="auto", interpolation="nearest"
            )
            axis.set_title(title)
            axis.set_xlabel("Destination concept")
            axis.set_ylabel("Source concept")
            fig.colorbar(image, ax=axis, fraction=0.046)
        fig.tight_layout()
        fig.savefig(figures_dir / "grkt_graph_maps.png", dpi=160)
        matplotlib.pyplot.close(fig)
        return edges, graph_stats

    if grkt_run_data_pipeline:
        grkt_graph_edges, _grkt_exported_graph_stats = grkt_export_graph(
            grkt_rel_map,
            grkt_pre_map,
            grkt_processed_dir,
            grkt_figures_dir,
            grkt_graph_stats,
        )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Chuỗi dữ liệu và DataLoader

    Xuất sequence CSV theo mapping/split/window chung với DKT rồi đọc bằng `pykt.datasets.data_loader.KTDataset`; native loader quản lý shift, mask và padding cho dự đoán bước kế tiếp.
    """)
    return


@app.cell
def _(
    DataLoader,
    KTDataset,
    export_pykt_sequences,
    grkt_cfg,
    grkt_data_dir,
    grkt_events,
    grkt_run_data_pipeline,
    json,
    pandas,
):
    if grkt_run_data_pipeline:
        grkt_pykt_sequence_path = grkt_data_dir / "pykt_sequences.csv"
        _grkt_level2_sequences = export_pykt_sequences(
            grkt_events,
            seq_len=grkt_cfg["seq_len"],
            output_path=grkt_pykt_sequence_path,
        )
        _grkt_train_problem_ids = sorted({
            str(problem_id)
            for value in _grkt_level2_sequences.loc[
                _grkt_level2_sequences["split"] == "train", "problem_ids"
            ]
            for problem_id in json.loads(value)
        })
        grkt_problem_map = {
            problem_id: index
            for index, problem_id in enumerate(_grkt_train_problem_ids, start=1)
        }
        grkt_n_problems = len(grkt_problem_map) + 1
        _grkt_sequences = _grkt_level2_sequences.copy()
        for _grkt_index, _grkt_row in _grkt_sequences.iterrows():
            _grkt_questions = str(_grkt_row["questions"]).split(",")
            _grkt_problem_ids = json.loads(_grkt_row["problem_ids"])
            _grkt_mapped_questions = [
                str(grkt_problem_map.get(str(problem_id), 0))
                if question != "-1" and problem_position < len(_grkt_problem_ids)
                else "-1"
                for problem_position, (question, problem_id) in enumerate(
                    zip(_grkt_questions, _grkt_problem_ids + [None] * len(_grkt_questions))
                )
            ]
            _grkt_sequences.at[_grkt_index, "questions"] = ",".join(_grkt_mapped_questions)
        grkt_grkt_sequence_path = grkt_data_dir / "pykt_sequences_grkt.csv"
        _grkt_sequences.to_csv(grkt_grkt_sequence_path, index=False)
        _grkt_cache_paths = [
            _grkt_cache_path
            for _grkt_csv_path in (grkt_pykt_sequence_path, grkt_grkt_sequence_path)
            for _grkt_cache_path in grkt_data_dir.glob(f"{_grkt_csv_path.name}*.pkl")
        ]
        for _grkt_cache_path in _grkt_cache_paths:
            _grkt_cache_path.unlink()
        print("Removed pyKT cache pickles:", len(_grkt_cache_paths))
        (grkt_data_dir / "processed").mkdir(parents=True, exist_ok=True)
        (grkt_data_dir / "processed" / "grkt_problem_map.json").write_text(
            json.dumps(grkt_problem_map, ensure_ascii=False, sort_keys=True, indent=2),
            encoding="utf-8",
        )
        _grkt_reloaded_sequences = pandas.read_csv(grkt_grkt_sequence_path, dtype=str)
        _grkt_original_reloaded = pandas.read_csv(grkt_pykt_sequence_path, dtype=str)
        for _grkt_column in ("concepts", "responses", "selectmasks", "fold"):
            assert _grkt_reloaded_sequences[_grkt_column].tolist() == _grkt_original_reloaded[_grkt_column].tolist()
        grkt_pykt_sequences = _grkt_sequences
        grkt_fold_by_split = {"train": 0, "valid": 1, "test": 2}
        grkt_datasets = {
            split: KTDataset(
                str(grkt_grkt_sequence_path),
                input_type=["questions", "concepts"],
                folds={fold},
            )
            for split, fold in grkt_fold_by_split.items()
        }
        grkt_loaders = {
            split: DataLoader(
                dataset,
                batch_size=grkt_cfg["batch_size"],
                shuffle=(split == "train"),
                num_workers=0,
                pin_memory=False,
            )
            for split, dataset in grkt_datasets.items()
        }
        grkt_train_dataset, grkt_valid_dataset, grkt_test_dataset = (
            grkt_datasets["train"], grkt_datasets["valid"], grkt_datasets["test"]
        )
        grkt_train_loader, grkt_valid_loader, grkt_test_loader = (
            grkt_loaders["train"], grkt_loaders["valid"], grkt_loaders["test"]
        )
        print("KTDataset folds:", {key: len(value) for key, value in grkt_datasets.items()})
        print("Native pyKT data device:", grkt_train_dataset.dori["cseqs"].device)
    return (
        grkt_datasets,
        grkt_loaders,
        grkt_n_problems,
        grkt_pykt_sequences,
        grkt_test_loader,
        grkt_train_loader,
        grkt_valid_loader,
    )


@app.cell
def _(
    grkt_cfg,
    grkt_datasets,
    grkt_events,
    grkt_loaders,
    grkt_run_data_pipeline,
):
    def grkt_inspect_sequences(events, datasets, loaders, seq_len):
        batch = next(iter(loaders["train"]))
        c, r = batch["cseqs"], batch["rseqs"]
        cshft, rshft = batch["shft_cseqs"], batch["shft_rseqs"]
        mask, smask = batch["masks"], batch["smasks"]
        assert c.shape == r.shape and cshft.shape == rshft.shape
        assert c.shape[1] == seq_len and smask.shape[1] == seq_len
        print("Native KTDataset batch:", tuple(c.shape), "target mask:", tuple(smask.shape))
        for split, dataset in datasets.items():
            split_events = events[events["split"] == split]
            expected = len(split_events) - split_events["user_id"].nunique()
            actual = int(dataset.dori["smasks"].sum().item())
            if actual != expected:
                raise RuntimeError(f"{split}: native select-mask coverage {actual} != {expected}")
            print(f"{split}: native next-event targets {actual}/{expected} — OK")
        print("Causality: GRKT receives the current (concept,response); KTDataset shifts target response to rshft.")

    if grkt_run_data_pipeline:
        grkt_inspect_sequences(grkt_events, grkt_datasets, grkt_loaders, grkt_cfg["seq_len"])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Kiến trúc GRKT

    GRKT được nạp trực tiếp từ bản upstream đã ghim tại revision cố định; adapter giữ nguyên KTDataset, smasks và căn chỉnh dự đoán bước kế tiếp của DKT Level 2. `times` là chỉ số bước trong chuỗi cho cả hai bộ dữ liệu. Đồ thị quan hệ và tiên quyết chỉ dùng thống kê của train.

    GRKT upstream dùng Gumbel-softmax cả khi suy luận nên đánh giá cố định nhiễu bằng seed 0 để kết quả tái lập được.
    """)
    return


@app.cell
def _(
    GRKT_UPSTREAM_REPO,
    GRKT_UPSTREAM_REVISION,
    Path,
    grkt_cfg,
    grkt_dataset_fingerprint,
    grkt_datasets,
    grkt_device,
    grkt_loaders,
    grkt_n_problems,
    grkt_n_skills,
    grkt_pre_map,
    grkt_rel_map,
    grkt_run_smoke_test,
    grkt_skill_map,
    grkt_workspace,
    json,
    numpy,
    subprocess,
    sys,
    torch,
):
    def grkt_load_upstream():
        upstream = grkt_workspace / "grkt_upstream"
        if not upstream.exists():
            subprocess.run(["git", "clone", GRKT_UPSTREAM_REPO, str(upstream)], check=True)
        subprocess.run(["git", "-C", str(upstream), "checkout", GRKT_UPSTREAM_REVISION], check=True)
        revision = subprocess.check_output(
            ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True
        ).strip()
        if revision != GRKT_UPSTREAM_REVISION:
            raise RuntimeError("GRKT upstream revision mismatch")
        if str(upstream) not in sys.path:
            sys.path.insert(0, str(upstream))
        from model.GRKT import GRKT
        return GRKT
    def grkt_fixed_noise(seed=0):
        import contextlib
        @contextlib.contextmanager
        def _fixed_noise():
            devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(seed)
                yield
        return _fixed_noise()


    def grkt_make_model(n_skills, n_problems, cfg):
        if grkt_device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Upstream GRKT requires the real CUDA device")
        import argparse
        args = argparse.Namespace(
            n_knows=n_skills,
            n_probs=n_problems,
            device=grkt_device,
            rel_map=grkt_rel_map,
            pre_map=grkt_pre_map,
            d_hidden=cfg["d_hidden"],
            k_hidden=cfg["k_hidden"],
            k_hop=cfg["k_hop"],
            thresh=cfg["thresh"],
            tau=cfg["tau"],
            alpha=cfg["alpha"],
            pos_mode=cfg["pos_mode"],
            lr=cfg["learning_rate"],
            l2=cfg["weight_decay"],
            batch_size=cfg["batch_size"],
        )
        return grkt_load_upstream()(args).to(grkt_device)

    def grkt_feed_dict(batch):
        device = grkt_device
        concepts = torch.cat((batch["cseqs"][:, :1], batch["shft_cseqs"]), dim=1).long().to(device) + 1
        # KTDataset questions are mapped problems: 0 is UNK, and feed indices add one for padding.
        problems = torch.cat((batch["qseqs"][:, :1], batch["shft_qseqs"]), dim=1).long().to(device) + 1
        responses = torch.cat((batch["rseqs"][:, :1], batch["shft_rseqs"]), dim=1).long().to(device)
        times = torch.arange(concepts.shape[1], device=device).expand_as(concepts)
        filt = batch["smasks"].bool().to(device)
        assert torch.equal(filt, batch["smasks"].bool().to(device))
        return {
            "knows": concepts.unsqueeze(-1),
            "corrs": responses.bool(),
            "probs": problems,
            "times": times,
            "filt": filt,
        }

    def grkt_graph_hash(rel_map, pre_map):
        import hashlib
        data = numpy.concatenate((rel_map, pre_map)).astype(numpy.float32, copy=False)
        return hashlib.sha256(numpy.ascontiguousarray(data).tobytes()).hexdigest()

    def grkt_concept_mapping_hash():
        import hashlib
        canonical = json.dumps(
            {str(key): int(value) for key, value in grkt_skill_map.items()},
            sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def grkt_data_identity():
        return {
            "events_hash": str(grkt_dataset_fingerprint),
            "split_target_counts": {
                split: int(dataset.dori["smasks"].sum().item())
                for split, dataset in grkt_datasets.items()
            },
        }

    def grkt_make_checkpoint_metadata(model, cfg, seed, epoch, valid_metrics):
        identity = grkt_data_identity()
        return {
            "model": "GRKT",
            "config": dict(cfg),
            "implementation": "grkt-upstream",
            "upstream_revision": GRKT_UPSTREAM_REVISION,
            "dataset": cfg["dataset"],
            "events_hash": identity["events_hash"],
            "split_target_counts": identity["split_target_counts"],
            "graph_hash": grkt_graph_hash(grkt_rel_map, grkt_pre_map),
            "concept_mapping_hash": grkt_concept_mapping_hash(),
            "n_skills": int(model.args.n_knows),
            "n_problems": int(model.args.n_probs),
            "seed": int(seed),
            "epoch": int(epoch),
            "valid_metrics": dict(valid_metrics),
        }

    def grkt_checkpoint_identity_mismatches(metadata):
        expected = grkt_data_identity()
        return [
            (field, expected[field], metadata.get(field))
            for field in expected
            if metadata.get(field) != expected[field]
        ]

    def grkt_load_checkpoint(path, cfg, n_skills, n_problems):
        metadata_path = path.with_suffix(".json")
        if not path.is_file() or not metadata_path.is_file():
            raise RuntimeError("Missing native state_dict or GRKT provenance sidecar")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        checks = {
            "implementation": ("grkt-upstream", metadata.get("implementation")),
            "upstream_revision": (GRKT_UPSTREAM_REVISION, metadata.get("upstream_revision")),
            "dataset": (cfg["dataset"], metadata.get("dataset")),
            "config": (cfg, metadata.get("config")),
            "graph_hash": (grkt_graph_hash(grkt_rel_map, grkt_pre_map), metadata.get("graph_hash")),
            "concept_mapping_hash": (grkt_concept_mapping_hash(), metadata.get("concept_mapping_hash")),
            "n_skills": (n_skills, metadata.get("n_skills")),
            "n_problems": (n_problems, metadata.get("n_problems")),
        }
        checks.update({
            field: (expected, actual)
            for field, expected, actual in grkt_checkpoint_identity_mismatches(metadata)
        })
        mismatches = [
            (field, expected, actual)
            for field, (expected, actual) in checks.items()
            if actual != expected
        ]
        if mismatches:
            for field, expected, actual in mismatches:
                print(f"GRKT checkpoint provenance mismatch: {field}: expected {expected!r}, found {actual!r}")
            raise RuntimeError("Checkpoint provenance is incompatible with the current GRKT data/graph/config")
        model = grkt_make_model(n_skills, n_problems, cfg)
        model.load_state_dict(torch.load(path, map_location=grkt_device, weights_only=True), strict=True)
        expected_rel = torch.as_tensor(grkt_rel_map > cfg["thresh"], device=grkt_device)
        expected_pre = torch.as_tensor(grkt_pre_map > cfg["thresh"], device=grkt_device)
        if cfg["thresh"] == 0:
            expected_rel = torch.ones_like(expected_rel)
            expected_pre = torch.ones_like(expected_pre)
        if not torch.equal(model.rel_map, expected_rel) or not torch.equal(model.pre_map, expected_pre):
            raise RuntimeError("Checkpoint graph parameters do not match their provenance graph hash")
        model.eval()
        return model, metadata

    # Returns mastery before each of the L+1 interactions of the full sequence.
    def grkt_mastery_timeline(model, batch):
        values = []
        hook = model.know_master_proj.register_forward_hook(
            lambda _, __, output: values.append(output.detach())
        )
        try:
            with grkt_fixed_noise(0):
                model(grkt_feed_dict(batch))
        finally:
            hook.remove()
        if not values:
            raise RuntimeError("GRKT mastery hook captured no timesteps")
        return torch.stack(values, dim=1).squeeze(-1)[:, :, 1:]

    def grkt_smoke_test(loaders, cfg, n_skills, n_problems):
        model = grkt_make_model(n_skills, n_problems, cfg)
        batch = next(iter(loaders["train"]))
        feed = grkt_feed_dict(batch)
        model.train()
        model(feed)
        scores = feed["scores"]
        if scores.numel() != int(batch["smasks"].sum().item()):
            raise RuntimeError("GRKT score/mask alignment failed")
        labels = feed["corrs"][:, 1:][feed["filt"]].float()
        loss = torch.nn.functional.binary_cross_entropy(scores, labels)
        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite upstream GRKT training loss")
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        if not gradients or not all(torch.isfinite(grad).all().item() for grad in gradients):
            raise RuntimeError("Missing/non-finite GRKT gradients")
        model.eval()
        with torch.inference_mode():
            first = grkt_feed_dict(batch)
            with grkt_fixed_noise(0):
                model(first)
            flipped_batch = {key: value.clone() if torch.is_tensor(value) else value for key, value in batch.items()}
            flipped_batch["shft_rseqs"][:, 0] = 1 - flipped_batch["shft_rseqs"][:, 0]
            changed = grkt_feed_dict(flipped_batch)
            with grkt_fixed_noise(0):
                model(changed)
        position_one = torch.zeros_like(feed["filt"])
        position_one[:, 0] = True
        position_one &= feed["filt"]
        position_one = position_one[feed["filt"]]
        _diff = (first["scores"][position_one] - changed["scores"][position_one]).abs().max().item()
        if _diff > 1e-5:
            raise RuntimeError(f"GRKT next-target causality check failed: max |Δ| = {_diff:.3e}")
        import tempfile
        with tempfile.TemporaryDirectory(prefix="grkt-native-smoke-") as directory:
            checkpoint_path = Path(directory) / "grkt_smoke.ckpt"
            torch.save(model.state_dict(), checkpoint_path)
            metadata = grkt_make_checkpoint_metadata(model, cfg, 42, 1, {"auc": 0.0})
            checkpoint_path.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
            reloaded, loaded_metadata = grkt_load_checkpoint(checkpoint_path, cfg, n_skills, n_problems)
            if loaded_metadata["upstream_revision"] != GRKT_UPSTREAM_REVISION:
                raise RuntimeError("GRKT checkpoint provenance round-trip failed")
        timeline = grkt_mastery_timeline(reloaded, batch)
        expected_timeline_shape = (batch["cseqs"].shape[0], batch["cseqs"].shape[1] + 1, n_skills)
        if timeline.shape != expected_timeline_shape:
            raise RuntimeError(
                f"GRKT mastery timeline shape failed: actual={tuple(timeline.shape)}, expected={expected_timeline_shape}"
            )
        print(f"GRKT: finite loss/backward, next-target causality, mastery timeline and checkpoint round-trip OK; GRKT causality max |Δ| = {_diff:.3e}")

    if grkt_run_smoke_test:
        grkt_smoke_test(grkt_loaders, grkt_cfg, grkt_n_skills, grkt_n_problems)
    return (
        grkt_checkpoint_identity_mismatches,
        grkt_concept_mapping_hash,
        grkt_feed_dict,
        grkt_fixed_noise,
        grkt_load_checkpoint,
        grkt_make_checkpoint_metadata,
        grkt_make_model,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Huấn luyện

    GRKT dùng vòng lặp Adam tường minh, tối đa `max_epochs`, chọn checkpoint theo AUC validation và dừng sớm sau `patience` epoch không cải thiện. Mỗi seed lưu state_dict cùng sidecar provenance; nếu bật, W&B khôi phục trước khi huấn luyện và sao lưu checkpoint sau khi hoàn tất.
    """)
    return


@app.cell
def _(
    GRKT_UPSTREAM_REVISION,
    PYKT_UPSTREAM_REVISION,
    Path,
    brier_score_loss,
    grkt_checkpoint_identity_mismatches,
    grkt_concept_mapping_hash,
    grkt_feed_dict,
    grkt_fixed_noise,
    grkt_load_checkpoint,
    grkt_make_checkpoint_metadata,
    grkt_make_model,
    grkt_set_seed,
    grkt_wandb_entity,
    grkt_wandb_project,
    grkt_wandb_run_backup,
    json,
    log_loss,
    numpy,
    os,
    pandas,
    roc_auc_score,
    time,
    torch,
):
    def grkt_evaluate_model(model, loader, split, sequence_frame, collect_predictions=False):
        metadata = sequence_frame[sequence_frame["split"] == split].reset_index(drop=True)
        all_labels = []
        all_probabilities = []
        prediction_rows = []
        offset = 0
        model.eval()
        with torch.inference_mode():
            with grkt_fixed_noise(0):
                for batch in loader:
                    feed = grkt_feed_dict(batch)
                    model(feed)
                    selected = feed["filt"].detach().cpu().numpy().astype(bool)
                    labels = feed["corrs"][:, 1:].detach().cpu().numpy()
                    probabilities = feed["scores"].detach().cpu().numpy()
                    target_concepts = batch["shft_cseqs"].detach().cpu().numpy()
                    all_labels.append(labels[selected].astype(int))
                    all_probabilities.append(probabilities.astype(float))
                    if collect_predictions:
                        probability_offset = 0
                        batch_size = labels.shape[0]
                        for row_index in range(batch_size):
                            row = metadata.iloc[offset + row_index]
                            event_positions = json.loads(row["event_positions"])[1:]
                            row_positions = numpy.flatnonzero(selected[row_index])
                            for timestep in row_positions:
                                prediction_rows.append({
                                    "user_id": str(row["student_id"]),
                                    "event_pos": int(event_positions[timestep]),
                                    "skill_idx": int(target_concepts[row_index, timestep]),
                                    "correct": int(labels[row_index, timestep]),
                                    "prob_correct": float(probabilities[probability_offset]),
                                })
                                probability_offset += 1
                        offset += batch_size
        y_true = numpy.concatenate(all_labels)
        y_prob = numpy.clip(numpy.concatenate(all_probabilities), 1e-7, 1 - 1e-7)
        metrics = {
            "auc": float(roc_auc_score(y_true, y_prob)),
            "accuracy": float(((y_prob >= 0.5) == y_true).mean()),
            "bce": float(log_loss(y_true, y_prob, labels=[0, 1])),
            "brier": float(brier_score_loss(y_true, y_prob)),
            "n_targets": int(len(y_true)),
        }
        predictions = pandas.DataFrame(prediction_rows) if collect_predictions else None
        if predictions is not None:
            predictions["predicted"] = (predictions["prob_correct"] >= 0.5).astype(int)
            predictions["prediction_correct"] = predictions["predicted"] == predictions["correct"]
        return metrics, predictions

    def grkt_train_one_seed(seed, cfg, train_loader, valid_loader, n_skills, n_problems,
                            checkpoint_dir, metrics_dir, sequence_frame):
        grkt_set_seed(seed)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        metrics_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"grkt_seed_{seed}"
        best_path = checkpoint_dir / f"{prefix}_best.ckpt"
        checkpoint_metadata_path = best_path.with_suffix(".json")
        summary_path = metrics_dir / f"{prefix}_summary.json"
        api_key = os.environ.get("WANDB_API_KEY", "").strip()
        artifact_name = f"kt-grkt-{cfg['dataset']}-{prefix}-run"
        if grkt_wandb_run_backup and api_key and (
            not best_path.is_file() or not checkpoint_metadata_path.is_file() or not summary_path.is_file()
        ):
            try:
                import shutil
                import tempfile
                import wandb
                if not wandb.login(key=api_key, relogin=True, verify=True):
                    raise RuntimeError("W&B API-key verification failed")
                artifact = wandb.Api().artifact(
                    f"{grkt_wandb_entity}/{grkt_wandb_project}/{artifact_name}:latest"
                )
                with tempfile.TemporaryDirectory(prefix="grkt-wandb-restore-") as restore_dir:
                    download_root = Path(artifact.download(root=restore_dir))
                    source_metadata = download_root / checkpoint_metadata_path.name
                    if source_metadata.is_file():
                        restored_metadata = json.loads(source_metadata.read_text(encoding="utf-8"))
                        mismatches = grkt_checkpoint_identity_mismatches(restored_metadata)
                        if mismatches:
                            for field, expected, actual in mismatches:
                                print(f"W&B restore provenance mismatch for {prefix}: {field}: expected {expected!r}, found {actual!r}")
                            raise RuntimeError("W&B checkpoint data identity does not match the current GRKT data")
                    restored = []
                    for name, destination in (
                        (best_path.name, best_path),
                        (checkpoint_metadata_path.name, checkpoint_metadata_path),
                        (summary_path.name, summary_path),
                    ):
                        source = download_root / name
                        if not destination.exists():
                            if not source.is_file():
                                raise FileNotFoundError(f"W&B artifact is missing {name}")
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(source, destination)
                            restored.append(name)
                    if restored:
                        print(f"Restored {prefix} from W&B: {', '.join(restored)}")
            except Exception as restore_error:
                error_text = str(restore_error).lower()
                if "not found" not in error_text and "404" not in error_text:
                    print(f"W&B restore warning for {prefix}; continuing with local files: {restore_error}")
        if best_path.exists() or summary_path.exists():
            if best_path.is_file() and checkpoint_metadata_path.is_file() and summary_path.is_file():
                try:
                    _, checkpoint = grkt_load_checkpoint(best_path, cfg, n_skills, n_problems)
                    summary = json.loads(summary_path.read_text(encoding="utf-8"))
                    summary_mismatches = grkt_checkpoint_identity_mismatches(summary)
                    if summary_mismatches:
                        for field, expected, actual in summary_mismatches:
                            print(f"GRKT local reuse mismatch for {prefix}: {field}: expected {expected!r}, found {actual!r}")
                    if (
                        not summary_mismatches
                        and checkpoint.get("seed") == int(seed)
                        and summary.get("model") == "GRKT"
                        and summary.get("implementation") == "grkt-upstream"
                        and summary.get("upstream_revision") == GRKT_UPSTREAM_REVISION
                        and summary.get("pykt_revision") == cfg.get("pykt_revision", PYKT_UPSTREAM_REVISION)
                        and summary.get("dataset") == cfg["dataset"]
                        and summary.get("seed") == int(seed)
                        and summary.get("n_problems") == int(n_problems)
                        and summary.get("config") == cfg
                        and summary.get("graph_hash") == checkpoint.get("graph_hash")
                        and summary.get("concept_mapping_hash") == checkpoint.get("concept_mapping_hash")
                    ):
                        print(f"Reusing compatible GRKT run {prefix}")
                        return summary
                except (RuntimeError, ValueError, KeyError, OSError) as reuse_error:
                    print(f"Existing run {prefix} is incompatible; retraining without deleting old files: {reuse_error}")
            else:
                print(f"Existing run {prefix} is incomplete; retraining without deleting old files")
            print(f"Retraining {prefix}; old files remain until the new run saves successfully.")
        model = grkt_make_model(n_skills, n_problems, cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        best_auc = -float("inf")
        best_epoch = 0
        best_valid = None
        stale = 0
        started = time.time()
        for epoch in range(1, cfg["max_epochs"] + 1):
            model.train()
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                feed = grkt_feed_dict(batch)
                model(feed)
                loss = torch.nn.functional.binary_cross_entropy(
                    feed["scores"], feed["corrs"][:, 1:][feed["filt"]].float()
                )
                loss.backward()
                optimizer.step()
            valid_metrics, _ = grkt_evaluate_model(model, valid_loader, "valid", sequence_frame)
            if valid_metrics["auc"] > best_auc:
                best_auc = valid_metrics["auc"]
                best_epoch = epoch
                best_valid = valid_metrics
                stale = 0
                checkpoint_metadata = grkt_make_checkpoint_metadata(
                    model, cfg, seed, epoch, valid_metrics
                )
                torch.save(model.state_dict(), best_path)
                checkpoint_metadata_path.write_text(
                    json.dumps(checkpoint_metadata, indent=2), encoding="utf-8"
                )
            else:
                stale += 1
                if stale >= cfg["patience"]:
                    break
        if best_valid is None:
            raise RuntimeError(f"GRKT produced no validation checkpoint for {prefix}")
        concept_mapping_hash = grkt_concept_mapping_hash()
        summary = {
            "model": "GRKT", "dataset": cfg["dataset"], "seed": int(seed),
            "best_epoch": int(best_epoch), "best_valid_auc": float(best_valid["auc"]),
            "best_valid_accuracy": float(best_valid["accuracy"]),
            "best_valid_bce": float(best_valid["bce"]),
            "best_valid_brier": float(best_valid["brier"]),
            "n_valid_targets": int(best_valid["n_targets"]),
            "events_hash": checkpoint_metadata["events_hash"],
            "split_target_counts": checkpoint_metadata["split_target_counts"],
            "session_training_seconds": time.time() - started,
            "checkpoint": str(best_path), "implementation": "grkt-upstream",
            "upstream_revision": GRKT_UPSTREAM_REVISION,
            "pykt_revision": cfg.get("pykt_revision", PYKT_UPSTREAM_REVISION),
            "n_problems": int(n_problems), "config": dict(cfg),
            "graph_hash": checkpoint_metadata["graph_hash"],
            "concept_mapping_hash": concept_mapping_hash,
            "native_patience": int(cfg["patience"]),
            "native_train_model_valid_auc": float(best_auc),
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if not grkt_wandb_run_backup:
            print(f"W&B backup skipped for {prefix}: grkt_wandb_run_backup is disabled")
        elif not api_key:
            print(f"W&B backup skipped for {prefix}: WANDB_API_KEY is not set")
        else:
            try:
                import wandb
                if not wandb.login(key=api_key, relogin=True, verify=True):
                    raise RuntimeError("W&B API-key verification failed")
                run = wandb.init(
                    entity=grkt_wandb_entity, project=grkt_wandb_project,
                    job_type="grkt-run-backup", reinit=True, mode="online",
                )
                try:
                    artifact = wandb.Artifact(
                        name=artifact_name, type="grkt-run-checkpoint",
                        metadata={
                            "dataset": cfg["dataset"], "seed": int(seed),
                            "events_hash": checkpoint_metadata["events_hash"],
                            "split_target_counts": checkpoint_metadata["split_target_counts"],
                            "graph_hash": checkpoint_metadata["graph_hash"],
                            "concept_mapping_hash": concept_mapping_hash,
                            "best_valid_auc": best_valid["auc"],
                            "upstream_revision": GRKT_UPSTREAM_REVISION,
                        },
                    )
                    for path in (best_path, checkpoint_metadata_path, summary_path):
                        artifact.add_file(str(path), name=path.name)
                    uploaded = run.log_artifact(artifact, aliases=["latest"])
                    uploaded.wait()
                finally:
                    run.finish()
                print(f"Backed up {prefix} to W&B artifact {artifact_name}:latest")
            except Exception as upload_error:
                print(f"W&B upload warning for {prefix}; trained local files are safe: {upload_error}")
        return summary

    return grkt_evaluate_model, grkt_train_one_seed


@app.cell
def _(
    grkt_cfg,
    grkt_checkpoint_dir,
    grkt_metrics_dir,
    grkt_n_problems,
    grkt_n_skills,
    grkt_pykt_sequences,
    grkt_run_training,
    grkt_train_loader,
    grkt_train_one_seed,
    grkt_valid_loader,
    pandas,
):
    def grkt_train_all_seeds(seeds):
        summaries = [
            grkt_train_one_seed(
                seed=seed,
                cfg=grkt_cfg,
                train_loader=grkt_train_loader,
                valid_loader=grkt_valid_loader,
                n_skills=grkt_n_skills,
                n_problems=grkt_n_problems,
                checkpoint_dir=grkt_checkpoint_dir,
                metrics_dir=grkt_metrics_dir,
                sequence_frame=grkt_pykt_sequences,
            )
            for seed in seeds
        ]
        summary_df = pandas.DataFrame(summaries)
        summary_df.to_csv(grkt_metrics_dir / "grkt_train_summary.csv", index=False)
        return summary_df

    if grkt_run_training:
        grkt_training_summary = grkt_train_all_seeds(grkt_cfg["seeds"])
        print(grkt_training_summary.to_string(index=False))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Đánh giá test và so sánh DKT Level 2

    Đánh giá mọi seed GRKT trên đúng các mục tiêu `smasks` của DKT Level 2, sau đó
    so sánh với kết quả DKT đã được lưu trữ.
    """)
    return


@app.cell
def _(
    GRKT_UPSTREAM_REVISION,
    grkt_cfg,
    grkt_checkpoint_dir,
    grkt_evaluate_model,
    grkt_load_checkpoint,
    grkt_metrics_dir,
    grkt_n_problems,
    grkt_n_skills,
    grkt_pykt_sequences,
    grkt_run_evaluation,
    grkt_test_loader,
    pandas,
):
    def grkt_evaluate_all_test(
        cfg,
        checkpoint_dir,
        test_loader,
        n_skills,
        n_problems,
        metrics_dir,
        sequence_frame,
    ):
        records = []
        prediction_frames = []
        for seed in cfg["seeds"]:
            model, checkpoint = grkt_load_checkpoint(
                checkpoint_dir / f"grkt_seed_{seed}_best.ckpt",
                cfg,
                n_skills,
                n_problems,
            )
            if checkpoint["seed"] != seed:
                raise RuntimeError("Checkpoint seed metadata mismatch")
            metrics, predictions = grkt_evaluate_model(
                model,
                test_loader,
                "test",
                sequence_frame,
                collect_predictions=True,
            )
            records.append({
                "model": "GRKT",
                "dataset": cfg["dataset"],
                "seed": int(seed),
                "implementation": "grkt-upstream",
                "upstream_revision": GRKT_UPSTREAM_REVISION,
                "best_epoch": checkpoint["epoch"],
                "auc": metrics["auc"],
                "accuracy": metrics["accuracy"],
                "bce": metrics["bce"],
                "brier": metrics["brier"],
                "n_targets": metrics["n_targets"],
            })
            if predictions is None:
                raise RuntimeError("GRKT test evaluation did not return predictions")
            predictions = predictions.copy()
            predictions["seed"] = int(seed)
            prediction_frames.append(predictions)
        scores = pandas.DataFrame(records)
        predictions = pandas.concat(prediction_frames, ignore_index=True)
        scores.to_csv(metrics_dir / "grkt_test_scores.csv", index=False)
        predictions.to_csv(metrics_dir / "grkt_test_predictions.csv", index=False)
        return scores, predictions

    if grkt_run_evaluation:
        grkt_test_scores, grkt_test_predictions = grkt_evaluate_all_test(
            grkt_cfg,
            grkt_checkpoint_dir,
            grkt_test_loader,
            grkt_n_skills,
            grkt_n_problems,
            grkt_metrics_dir,
            grkt_pykt_sequences,
        )
    return grkt_test_predictions, grkt_test_scores


@app.cell
def _(grkt_metrics_dir, grkt_run_evaluation, grkt_test_scores, pandas):
    def grkt_compute_test_statistics(scores, metrics_dir):
        metrics = ["auc", "accuracy", "bce", "brier"]
        rows = []
        for metric in metrics:
            mean = float(scores[metric].mean())
            std = float(scores[metric].std(ddof=1))
            rows.append({
                "model": "GRKT",
                "metric": metric,
                "mean": mean,
                "std": std,
                "mean_std": f"{mean:.5f} ± {std:.5f}",
                "n_seeds": scores["seed"].nunique(),
            })
        summary = pandas.DataFrame(rows)
        summary.to_csv(metrics_dir / "grkt_test_mean_std.csv", index=False)
        return summary

    grkt_test_mean_std = None
    if grkt_run_evaluation:
        grkt_test_mean_std = grkt_compute_test_statistics(
            grkt_test_scores,
            grkt_metrics_dir,
        )
    return


@app.cell
def _(grkt_figures_dir, grkt_run_evaluation, grkt_test_scores, matplotlib):
    def grkt_plot_test_comparison(scores, figures_dir):
        metrics = [
            ("auc", "AUC"),
            ("accuracy", "Accuracy"),
            ("bce", "BCE"),
            ("brier", "Brier"),
        ]
        figures_dir.mkdir(parents=True, exist_ok=True)
        figure, axes = matplotlib.pyplot.subplots(2, 2, figsize=(10, 7))
        for axis, (metric, label) in zip(axes.flat, metrics):
            for seed, group in scores.groupby("seed"):
                axis.plot([int(seed)], [float(group[metric].iloc[0])], "o", label=str(seed))
            axis.set_title(label)
            axis.set_xlabel("Seed")
            axis.set_ylabel(label)
            axis.grid(axis="y", alpha=0.25)
        axes.flat[0].legend(title="Seed")
        figure.suptitle("GRKT — Test metrics by seed")
        figure.tight_layout()
        figure.savefig(
            figures_dir / "grkt_test_metrics_by_seed.png",
            dpi=160,
            bbox_inches="tight",
        )
        matplotlib.pyplot.show()
        matplotlib.pyplot.close(figure)

    if grkt_run_evaluation:
        grkt_plot_test_comparison(grkt_test_scores, grkt_figures_dir)
    return


@app.cell
def _(
    GRKT_UPSTREAM_REVISION,
    PYKT_UPSTREAM_REVISION,
    grkt_platform,
    grkt_workspace,
    os,
):
    def kt_wandb_safe_relative(name):
        from pathlib import PurePosixPath
        if not isinstance(name, str) or not name or "\\" in name or "\x00" in name:
            raise ValueError(f"Unsafe artifact path: {name!r}")
        if any(part in {"", ".", ".."} for part in name.split("/")):
            raise ValueError(f"Unsafe artifact path: {name!r}")
        path = PurePosixPath(name)
        if path.is_absolute() or ":" in path.parts[0]:
            raise ValueError(f"Unsafe artifact path: {name!r}")
        return path

    def kt_wandb_allowed_result_file(relative, model="GRKT"):
        parts = relative.parts
        lower = tuple(part.lower() for part in parts)
        name = lower[-1]
        if any(part in {"cache", ".cache", "wandb", ".wandb"} for part in lower):
            return False
        if any(token in name for token in ("credential", "secret", "token", ".env", ".netrc")):
            return False
        if model == "DKT":
            if name in {
                "skill_builder_data_corrected_collapsed.csv", "anonymized_full_release_competition_dataset.csv.gz",
                "events_with_split.csv", "events.csv", "practice_log.csv",
            } or name.endswith("_last.pt"):
                return False
            if parts == ("config.json",):
                return True
            if len(parts) >= 2 and parts[0] == "outputs":
                return relative.suffix.lower() in {".pt", ".pth", ".ckpt", ".csv", ".json", ".npy", ".png", ".txt", ".md"}
            if len(parts) >= 2 and parts[0] == "data":
                return name in {
                    "concept_to_idx.json", "student_split.json", "split_hash.txt",
                    "topic_labels.json", "dataset_statistics.csv", "dataset_fingerprint.txt",
                    "gkt_adj_transition.npy", "gkt_adj_identity.npy", "gkt_adj_no_edge.npy",
                    "gkt_adj_raw.npy", "gkt_graph_edges.csv", "gkt_graph_stats.json",
                    "train_q_edges.csv", "train_concept_edges.csv",
                }
            return False
        if name in {
            "skill_builder_data_corrected_collapsed.csv", "events_with_split.csv", "events.csv",
        } or name.endswith("_last.pt"):
            return False
        if parts == ("config.json",):
            return True
        if len(parts) == 3 and parts[0:2] == ("outputs", "checkpoints"):
            return (name.startswith(("grkt_seed_", "dkt_seed_"))
                    and relative.suffix.lower() in {".ckpt", ".pt", ".json"})
        if len(parts) == 3 and parts[0:2] == ("outputs", "metrics"):
            return name in {
                "grkt_test_scores.csv", "grkt_test_predictions.csv", "grkt_test_mean_std.csv",
                "grkt_train_summary.csv", "grkt_level2_audit.csv", "grkt_vs_dkt.csv",
                "grkt_trajectory_criteria.csv", "grkt_calibration.csv", "grkt_case_studies.csv",
                "dkt_test_scores.csv", "dkt_test_predictions.csv", "dkt_dataset_manifest.json",
            } or (name.startswith("grkt_seed_") and name.endswith("_summary.json"))
        if len(parts) == 3 and parts[0:2] == ("outputs", "figures"):
            return (name in {"grkt_test_metrics_by_seed.png", "grkt_graph_maps.png", "grkt_reliability_diagram.png"}
                    or (name.startswith("grkt_typical_") and name.endswith(".png")))
        if len(parts) >= 2 and parts[0] == "outputs":
            return name in {"dkt_test_scores.csv", "dkt_test_predictions.csv", "dkt_dataset_manifest.json"}
        if len(parts) >= 2 and parts[0] == "data":
            return name in {
                "concept_to_idx.json", "student_split.json", "split_hash.txt",
                "dataset_statistics.csv", "dataset_fingerprint.txt",
                "grkt_rel_map.npy", "grkt_pre_map.npy", "grkt_graph_edges.csv", "grkt_graph_stats.json",
            }
        return False

    def kt_wandb_result_files(root, model="GRKT"):
        from pathlib import Path
        root = Path(root)
        if not root.is_dir() or root.is_symlink():
            raise FileNotFoundError(f"Results directory is missing or unsafe: {root}")
        files = []
        root_real = root.resolve()
        for path in root.rglob("*"):
            relative = path.relative_to(root)
            if path.is_symlink() or not path.resolve().is_relative_to(root_real):
                continue
            ancestor = path.parent
            unsafe_parent = False
            while ancestor != root:
                if ancestor.is_symlink():
                    unsafe_parent = True
                    break
                ancestor = ancestor.parent
            if unsafe_parent or not path.is_file():
                continue
            if kt_wandb_allowed_result_file(relative, model):
                files.append((path, relative.as_posix()))
        return sorted(files, key=lambda item: item[1])

    def kt_wandb_validate_scores(model, dataset, score_path, seeds, modes):
        import csv
        from pathlib import Path
        score_path = Path(score_path)
        if not score_path.is_file() or score_path.stat().st_size == 0:
            raise RuntimeError(f"Missing test score CSV: {score_path}")
        with score_path.open("r", newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if model == "DKT":
                required = {"model", "dataset", "seed", "auc", "accuracy", "bce", "brier",
                            "n_targets", "implementation", "upstream_revision",
                            "events_hash", "mapping_hash"}
                if not reader.fieldnames or not required.issubset(reader.fieldnames):
                    raise RuntimeError(f"Test score CSV has an invalid schema: {score_path}")
                rows = list(reader)
                expected = {(int(seed), "") for seed in seeds}
                found = set()
                for row in rows:
                    if row["model"] != model or row["dataset"] != dataset:
                        raise RuntimeError("Test score CSV contains a different model or dataset")
                    if row["implementation"] != "pykt" or row["upstream_revision"] != PYKT_UPSTREAM_REVISION:
                        raise RuntimeError("Test score provenance does not match pinned pyKT upstream")
                    try:
                        seed = int(row["seed"])
                        n_targets = int(float(row["n_targets"]))
                        for metric in ("accuracy", "bce", "brier"):
                            float(row[metric])
                        float(row["auc"])
                    except (TypeError, ValueError) as exc:
                        raise RuntimeError("Test score CSV contains incomplete metrics") from exc
                    if n_targets <= 0:
                        raise RuntimeError("Test score CSV contains no evaluated targets")
                    key = (seed, "")
                    if key in found:
                        raise RuntimeError("Test score CSV contains duplicate seed results")
                    found.add(key)
                if found != expected or len(rows) != len(expected):
                    raise RuntimeError(f"Incomplete test scores: expected {sorted(expected)}, found {sorted(found)}")
                return rows
            reader = csv.DictReader(stream)
            required = {"model", "dataset", "seed", "implementation", "upstream_revision",
                        "auc", "accuracy", "bce", "brier", "n_targets"}
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise RuntimeError(f"Test score CSV has an invalid schema: {score_path}")
            rows = list(reader)
        expected_revision = GRKT_UPSTREAM_REVISION
        expected_implementation = "grkt-upstream"
        expected = {(int(seed), "") for seed in seeds}
        found = set()
        for row in rows:
            if row["model"] != model or row["dataset"] != dataset:
                raise RuntimeError("Test score CSV contains a different model or dataset")
            if row["implementation"] != expected_implementation or row["upstream_revision"] != expected_revision:
                raise RuntimeError("Test score CSV has incompatible implementation provenance")
            try:
                seed = int(row["seed"]); n_targets = int(float(row["n_targets"]))
                for metric in ("auc", "accuracy", "bce", "brier"):
                    float(row[metric])
            except (TypeError, ValueError) as exc:
                raise RuntimeError("Test score CSV contains incomplete metrics") from exc
            if n_targets <= 0:
                raise RuntimeError("Test score CSV contains no evaluated targets")
            found.add((seed, ""))
        if found != expected or len(rows) != len(expected):
            raise RuntimeError(f"Incomplete test scores: expected {sorted(expected)}, found {sorted(found)}")
        return rows

    def kt_wandb_validate_results(model, dataset, results_root, seeds, modes, score_name):
        from pathlib import Path
        results_root = Path(results_root)
        if model == "DKT":
            score_path = results_root / "outputs" / score_name
            rows = kt_wandb_validate_scores(model, dataset, score_path, seeds, modes)
            import json
            manifest_path = results_root / "outputs" / "dkt_dataset_manifest.json"
            if not manifest_path.is_file():
                raise RuntimeError("DKT dataset manifest is missing")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (manifest.get("implementation") != "pykt"
                or manifest.get("upstream_revision") != PYKT_UPSTREAM_REVISION
                or manifest.get("dataset") != dataset):
                raise RuntimeError("DKT manifest provenance is incompatible")
            for row in rows:
                if (row["events_hash"] != manifest.get("events_hash")
                    or row["mapping_hash"] != manifest.get("mapping_hash")):
                    raise RuntimeError("DKT score data hashes do not match the dataset manifest")
            for seed in seeds:
                seed_dir = results_root / "outputs" / "checkpoints" / f"dkt_seed_{seed}"
                checkpoint = seed_dir / "qid_model.ckpt"
                metadata_path = seed_dir / "metadata.json"
                if (not checkpoint.is_file() or checkpoint.is_symlink() or checkpoint.stat().st_size == 0
                    or not metadata_path.is_file() or metadata_path.is_symlink()):
                    raise RuntimeError(f"Missing expected native pyKT checkpoint/provenance: {seed_dir}")
                checkpoint_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if (checkpoint_metadata.get("model") != "DKT"
                    or checkpoint_metadata.get("implementation") != "pykt"
                    or checkpoint_metadata.get("upstream_revision") != PYKT_UPSTREAM_REVISION
                    or checkpoint_metadata.get("dataset") != dataset
                    or int(checkpoint_metadata.get("seed", -1)) != int(seed)
                    or checkpoint_metadata.get("events_hash") != manifest["events_hash"]
                    or checkpoint_metadata.get("mapping_hash") != manifest["mapping_hash"]):
                    raise RuntimeError(f"Checkpoint provenance mismatch for seed {seed}")
            return rows
        import json
        score_relative = Path("outputs/metrics") / score_name
        rows = kt_wandb_validate_scores(model, dataset, results_root / score_relative, seeds, modes)
        config_path = results_root / "config.json"
        if not config_path.is_file() or config_path.is_symlink():
            raise RuntimeError("Artifact is missing config.json")
        experiment_config = json.loads(config_path.read_text(encoding="utf-8"))
        for seed in seeds:
            checkpoint = results_root / "outputs" / "checkpoints" / f"grkt_seed_{seed}_best.ckpt"
            if not checkpoint.is_file() or checkpoint.is_symlink() or checkpoint.stat().st_size == 0:
                raise RuntimeError(f"Missing expected best checkpoint: {checkpoint}")
            metadata_path = checkpoint.with_suffix(".json")
            if not metadata_path.is_file() or metadata_path.is_symlink():
                raise RuntimeError(f"Missing native checkpoint provenance: {metadata_path}")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if (metadata.get("model") != "GRKT" or metadata.get("dataset") != dataset
                or metadata.get("implementation") != "grkt-upstream"
                or metadata.get("upstream_revision") != GRKT_UPSTREAM_REVISION
                or metadata.get("seed") != int(seed) or metadata.get("config") != experiment_config):
                raise RuntimeError("GRKT checkpoint provenance is incompatible")
        return rows


    def kt_wandb_read_config(root, model, dataset, seeds, modes):
        import json
        from pathlib import Path
        root = Path(root)
        config_path = root / "config.json"
        if config_path.is_file():
            config = json.loads(config_path.read_text(encoding="utf-8"))
        else:
            raise RuntimeError("Saved pyKT configuration is missing; refusing legacy restore")
        if not isinstance(config, dict):
            raise RuntimeError("A saved training configuration is missing or invalid")
        if config.get("dataset", dataset) != dataset:
            raise RuntimeError("Saved configuration belongs to a different dataset")
        expected_revision = (
            GRKT_UPSTREAM_REVISION if model == "GRKT" else PYKT_UPSTREAM_REVISION
        )
        if config.get("implementation") not in {"pykt", "grkt-upstream"} or config.get("upstream_revision") != expected_revision:
            raise RuntimeError("Saved config belongs to legacy or incompatible model implementation")
        def reject_secrets(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    normalized = str(key).lower().replace("-", "_")
                    if any(token in normalized for token in ("api_key", "password", "secret", "credential", "token")):
                        raise RuntimeError("Saved configuration contains a credential field; refusing upload")
                    reject_secrets(child)
            elif isinstance(value, (list, tuple)):
                for child in value:
                    reject_secrets(child)
        reject_secrets(config)
        safe_config = dict(config)
        safe_config["dataset"] = dataset
        safe_config["model"] = model
        return safe_config

    def kt_wandb_manifest_paths(artifact, model="GRKT"):
        entries = getattr(getattr(artifact, "manifest", None), "entries", None)
        if not isinstance(entries, dict) or not entries:
            raise RuntimeError("Artifact manifest is missing; refusing to download")
        names = []
        for key, entry in entries.items():
            entry_path = getattr(entry, "path", None)
            if not isinstance(key, str) or not isinstance(entry_path, str) or key != entry_path:
                raise ValueError("Artifact manifest key does not match its entry path")
            if getattr(entry, "ref", None):
                raise ValueError(f"External artifact references are not allowed: {key!r}")
            relative = kt_wandb_safe_relative(key)
            if len(relative.parts) < 2 or relative.parts[0] not in {"results", "source"}:
                raise ValueError(f"Unexpected artifact entry: {key!r}")
            if relative.parts[0] == "results":
                result_relative = kt_wandb_safe_relative(relative.relative_to("results").as_posix())
                if not kt_wandb_allowed_result_file(result_relative, model):
                    raise ValueError(f"Disallowed result artifact file: {key!r}")
            elif relative.as_posix() not in {"source/notebook.py", "source/pyproject.toml"}:
                raise ValueError(f"Unexpected source artifact file: {key!r}")
            extra = getattr(entry, "extra", None)
            if isinstance(extra, dict) and (extra.get("is_symlink") or extra.get("symlink")):
                raise ValueError(f"Symlink artifact entries are not allowed: {key!r}")
            names.append(relative.as_posix())
        if "source/notebook.py" not in names or "source/pyproject.toml" not in names:
            raise RuntimeError("Artifact is missing notebook or environment source")
        return sorted(names)

    def kt_wandb_preflight_restore(staged_root, manifest_names, results_target, source_target):
        import filecmp
        import os
        from pathlib import Path
        staged_root = Path(staged_root)
        results_target = Path(results_target)
        source_target = Path(source_target)
        restore_base = Path(os.path.commonpath((results_target, source_target)))
        plan = []
        actual = []
        for current, directories, filenames in os.walk(staged_root, followlinks=False):
            current_path = Path(current)
            for name in list(directories):
                path = current_path / name
                if path.is_symlink():
                    raise ValueError(f"Symlink directory in downloaded artifact: {path}")
            for name in filenames:
                path = current_path / name
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"Non-regular artifact file: {path}")
                relative = path.relative_to(staged_root).as_posix()
                kt_wandb_safe_relative(relative)
                actual.append(relative)
        if sorted(actual) != sorted(manifest_names):
            raise RuntimeError("Downloaded files do not match the validated artifact manifest")
        for name in manifest_names:
            relative = kt_wandb_safe_relative(name)
            if relative.parts[0] == "results":
                destination_root = results_target
                destination_relative = relative.relative_to("results")
            else:
                destination_root = source_target
                destination_relative = relative.relative_to("source")
            destination_root = Path(destination_root)
            destination = destination_root.joinpath(*destination_relative.parts)
            resolved_root = destination_root.resolve()
            if not destination.resolve().is_relative_to(resolved_root):
                raise ValueError(f"Restore path escapes destination root: {destination}")
            if not resolved_root.is_relative_to(restore_base.resolve()):
                raise ValueError(f"Restore root escapes the shared directory: {destination_root}")
            ancestor = destination.parent
            while ancestor != restore_base.parent and ancestor != ancestor.parent:
                if ancestor.is_symlink():
                    raise ValueError(f"Symlink in restore destination: {ancestor}")
                if ancestor.exists() and not ancestor.is_dir():
                    raise RuntimeError(f"Restore parent is not a directory: {ancestor}")
                ancestor = ancestor.parent
            source = staged_root.joinpath(*relative.parts)
            if destination.is_symlink():
                raise RuntimeError(f"Restore conflict at symlink path: {destination}")
            if destination.exists():
                if not destination.is_file():
                    raise RuntimeError(f"Restore conflict at non-regular path: {destination}")
                if not filecmp.cmp(destination, source, shallow=False):
                    raise FileExistsError(f"Restore conflict; existing file differs: {destination}")
            plan.append((source, destination, destination.exists()))
        return plan

    def kt_wandb_restore_plan(plan):
        import shutil
        for source, destination, identical in plan:
            if identical:
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)

    def kt_wandb_resolve_api_key(value):
        api_key = (value or os.environ.get("WANDB_API_KEY", "")).strip()
        if api_key or grkt_platform != "colab":
            return api_key
        try:
            from google.colab import userdata
            return (userdata.get("WANDB_API_KEY") or "").strip()
        except (ImportError, KeyError, RuntimeError):
            return ""

    def kt_wandb_wandb(api_key):
        import importlib.util
        import subprocess
        import sys
        if not api_key:
            raise ValueError("Enter a W&B API key or set WANDB_API_KEY in the environment")
        if importlib.util.find_spec("wandb") is None:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "wandb"])
        import wandb
        if not wandb.login(key=api_key, relogin=True, verify=True):
            raise RuntimeError("W&B API-key verification failed")
        return wandb

    def kt_wandb_save(model, dataset, entity, project, api_key, seeds, modes, score_name):
        import json
        import tempfile
        from pathlib import Path
        if not entity.strip() or not project.strip():
            raise ValueError("W&B entity and project are required")
        if not api_key:
            raise ValueError("Enter a W&B API key or set WANDB_API_KEY in the environment")
        if model not in {"DKT", "GRKT"} or dataset not in {"assist2009", "assist2017"}:
            raise ValueError("Unsupported model or dataset")
        root = (
            grkt_workspace / "kt_grkt" / dataset
            if model == "GRKT" else grkt_workspace / f"kt_pykt_{model.lower()}" / dataset
        )
        rows = kt_wandb_validate_results(model, dataset, root, seeds, modes, score_name)
        config = kt_wandb_read_config(root, model, dataset, seeds, modes)
        files = kt_wandb_result_files(root, model)
        marimo_source = Path.cwd() / "notebook" / "level2" / "GRKT.ipynb"
        environment_source = Path.cwd() / "src" / "pyproject.toml"
        for path in (marimo_source, environment_source):
            if not path.is_file() or path.is_symlink():
                raise FileNotFoundError(f"Required source/environment file is missing: {path}")
            if api_key.encode("utf-8") in path.read_bytes():
                raise RuntimeError("W&B API key appears in notebook/environment source; refusing upload")
        config_path = root / "config.json"
        config_bytes = (
            config_path.read_bytes() if config_path.is_file()
            else json.dumps(config, ensure_ascii=False).encode("utf-8")
        )
        if api_key.encode("utf-8") in config_bytes:
            raise RuntimeError("W&B API key appears in config; refusing upload")
        with tempfile.TemporaryDirectory(prefix="kt-wandb-save-") as temporary:
            if not any(name == "config.json" for _, name in files):
                config_path = Path(temporary) / "config.json"
                config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
                files.append((config_path, "config.json"))
            wandb = kt_wandb_wandb(api_key)
            import pandas
            score_path = root / (Path("outputs/metrics") / score_name if model == "GRKT" else Path("outputs") / score_name)
            score_frame = pandas.read_csv(score_path)
            artifact_name = (
                f"kt-grkt-{dataset}-level2" if model == "GRKT"
                else f"kt-pykt-dkt-{dataset}-level2"
            )
            metadata = {
                "model": model, "dataset": dataset,
                "implementation": "grkt-upstream" if model == "GRKT" else "pykt",
                "upstream_revision": GRKT_UPSTREAM_REVISION if model == "GRKT" else PYKT_UPSTREAM_REVISION,
                "sample_fraction": 1.0,
                "format_version": 1, "result_file_count": len(files),
            }
            with wandb.init(
                entity=entity.strip(), project=project.strip(),
                name=f"backup-{model.lower()}-{dataset}", job_type="artifact-backup",
                mode="online", config=config,
            ) as run:
                run.log({"test_results": wandb.Table(dataframe=score_frame)})
                artifact = wandb.Artifact(
                    name=artifact_name, type="kt-model-bundle",
                    description=f"{model} Level 2 results for {dataset}", metadata=metadata,
                )
                for path, relative in files:
                    artifact.add_file(str(path), name=f"results/{relative}")
                artifact.add_file(str(marimo_source), name="source/notebook.py")
                artifact.add_file(str(environment_source), name="source/pyproject.toml")
                uploaded = run.log_artifact(artifact, aliases=["latest"])
                uploaded.wait()
                reference = getattr(uploaded, "url", None) or getattr(uploaded, "qualified_name", None)
                if not reference:
                    raise RuntimeError("W&B accepted the artifact but returned no URL/reference")
                print("Actual test results:")
                print(score_frame.to_string(index=False))
                print("Uploaded artifact:", reference)
                return reference

    def kt_wandb_load_bundle(bundle_name, model, dataset, entity, project, api_key, version,
                             seeds, modes, score_name, results_target):
        import tempfile
        from pathlib import Path
        if not entity.strip() or not project.strip():
            raise ValueError("W&B entity and project are required")
        if model not in {"DKT", "GRKT"} or dataset not in {"assist2009", "assist2017"}:
            raise ValueError("Unsupported model or dataset")
        bundle_path = kt_wandb_safe_relative(bundle_name)
        if len(bundle_path.parts) != 1:
            raise ValueError("Bundle name must be a single artifact name")
        version = version.strip() or "latest"
        if any(char in version for char in ("/", "\\", "..", ":")):
            raise ValueError("Artifact version must be an alias or version such as latest or v3")
        wandb = kt_wandb_wandb(api_key)
        artifact = wandb.Api().artifact(
            f"{entity.strip()}/{project.strip()}/{bundle_path.as_posix()}:{version}"
        )
        if getattr(artifact, "type", None) != "kt-model-bundle":
            raise RuntimeError("Artifact has an unexpected type")
        metadata = getattr(artifact, "metadata", {}) or {}
        expected_implementation = "grkt-upstream" if model == "GRKT" else "pykt"
        expected_revision = GRKT_UPSTREAM_REVISION if model == "GRKT" else PYKT_UPSTREAM_REVISION
        if (metadata.get("model") != model or metadata.get("dataset") != dataset
            or metadata.get("implementation") != expected_implementation
            or metadata.get("upstream_revision") != expected_revision):
            raise ValueError("Artifact model/dataset/implementation provenance does not match the selection")
        manifest_names = kt_wandb_manifest_paths(artifact, model)
        with tempfile.TemporaryDirectory(prefix="kt-wandb-load-") as temporary:
            download_root = Path(artifact.download(root=temporary))
            if download_root.is_symlink() or not download_root.is_dir():
                raise RuntimeError("W&B download did not produce a safe directory")
            artifact.verify(root=download_root)
            results_root = download_root / "results"
            kt_wandb_validate_results(model, dataset, results_root, seeds, modes, score_name)
            kt_wandb_read_config(results_root, model, dataset, seeds, modes)
            results_target = Path(results_target)
            source_root = grkt_workspace / "kt_wandb_restore" / model.lower() / dataset
            plan = kt_wandb_preflight_restore(download_root, manifest_names, results_target, source_root)
            kt_wandb_restore_plan(plan)
            import pandas
            score_relative = Path("outputs/metrics") / score_name if model == "GRKT" else Path("outputs") / score_name
            scores = pandas.read_csv(results_root / score_relative)
            reference = getattr(artifact, "url", None) or getattr(artifact, "qualified_name", None)
            if not reference:
                reference = f"{entity.strip()}/{project.strip()}/{bundle_path.as_posix()}:{version}"
            print("Loaded actual test results:")
            print(scores.to_string(index=False))
            print("Restored model/results to:", results_target)
            print("Restored notebook/environment to:", source_root)
            print("Artifact:", reference)
            return scores, results_target, source_root, reference

    def kt_wandb_load(model, dataset, entity, project, api_key, version, seeds, modes, score_name):
        from pathlib import Path
        if model not in {"DKT", "GRKT"}:
            raise ValueError("Unsupported model")
        bundle_name = (
            f"kt-grkt-{dataset}-level2" if model == "GRKT"
            else f"kt-pykt-dkt-{dataset}-level2"
        )
        results_target = (
            grkt_workspace / "kt_grkt" / dataset
            if model == "GRKT" else grkt_workspace / f"kt_pykt_{model.lower()}" / dataset
        )
        return kt_wandb_load_bundle(
            bundle_name, model, dataset, entity, project, api_key, version, seeds, modes,
            score_name, results_target,
        )

    return kt_wandb_load, kt_wandb_resolve_api_key, kt_wandb_save


@app.cell
def _(
    grkt_cfg,
    grkt_events,
    grkt_metrics_dir,
    grkt_run_evaluation,
    grkt_test_predictions,
    grkt_test_scores,
    grkt_wandb_entity,
    grkt_wandb_project,
    json,
    kt_wandb_load,
    kt_wandb_resolve_api_key,
    pandas,
):
    import hashlib
    def grkt_restore_level2_dkt():
        return kt_wandb_load(
            "DKT", grkt_cfg["dataset"], grkt_wandb_entity,
            grkt_wandb_project, kt_wandb_resolve_api_key(None),
            "v0", grkt_cfg["seeds"], [], "dkt_test_scores.csv",
        )
    grkt_dkt_scores = None
    grkt_dkt_results_root = None
    if grkt_run_evaluation:
        grkt_dkt_scores, grkt_dkt_results_root, _, _ = grkt_restore_level2_dkt()

    def grkt_check_test_coverage(events, test_scores, predictions):
        test_events = events[events["split"] == "test"]
        expected_targets = len(test_events) - test_events["user_id"].nunique()
        assert (test_scores["n_targets"] == expected_targets).all(), "Test target count mismatch"
        target_columns = ["user_id", "event_pos", "skill_idx", "correct"]
        for seed in grkt_cfg["seeds"]:
            frame = predictions[predictions["seed"] == seed]
            assert len(frame) == expected_targets, f"Seed {seed}: missing predictions"
            assert frame[target_columns].duplicated().sum() == 0, f"Seed {seed}: duplicate predictions"

    def grkt_compare_with_dkt_level2(grkt_scores, metrics_dir):
        dkt_scores = grkt_dkt_scores
        dkt_root = grkt_dkt_results_root
        target_columns = ["user_id", "event_pos", "skill_idx", "correct"]

        def _read_prediction(root, name):
            path = root / "outputs" / name
            if not path.is_file():
                raise FileNotFoundError(f"Missing Level 2 predictions: {path}")
            frame = pandas.read_csv(path)
            if not set(target_columns).issubset(frame.columns):
                raise ValueError(f"Prediction file is missing target columns: {path}")
            return frame

        def _targets(frame):
            result = frame[target_columns].copy()
            result["user_id"] = result["user_id"].astype("string").str.strip()
            for column in target_columns[1:]:
                result[column] = result[column].astype("int64")
            return result.sort_values(target_columns, kind="stable").reset_index(drop=True)

        dkt_predictions = _read_prediction(dkt_root, "dkt_test_predictions.csv")
        _dkt_seed_values = set(dkt_predictions["seed"].astype(int))
        assert len(_dkt_seed_values) == 1, (
            "DKT predictions must come from exactly one seed"
        )
        _dkt_seed = next(iter(_dkt_seed_values))
        dkt_targets = _targets(dkt_predictions)
        assert not dkt_targets.duplicated().any(), (
            "DKT predictions must not contain duplicate target keys"
        )
        for seed in grkt_cfg["seeds"]:
            assert _targets(grkt_test_predictions[grkt_test_predictions["seed"] == seed]).equals(dkt_targets), (
                f"seed {seed} target alignment with DKT (best seed {_dkt_seed})"
            )
        dkt_manifest_path = dkt_root / "outputs" / "dkt_dataset_manifest.json"
        if not dkt_manifest_path.is_file():
            raise FileNotFoundError(f"Missing Level 2 dataset manifest: {dkt_manifest_path}")
        dkt_manifest = json.loads(dkt_manifest_path.read_text(encoding="utf-8"))
        _canonical = grkt_events[["user_id", "event_pos", "skill_idx", "correct", "split"]].copy()
        _canonical["user_id"] = _canonical["user_id"].astype("string").str.strip()
        for _column in ["event_pos", "skill_idx", "correct"]:
            _canonical[_column] = _canonical[_column].astype("int64")
        _canonical = _canonical.sort_values(["user_id", "event_pos"], kind="stable").reset_index(drop=True)
        _grkt_events_hash = hashlib.sha256(_canonical.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()
        assert dkt_manifest["events_hash"] == _grkt_events_hash, "Events hash differs from DKT"

        rows = []
        for model, frame in (("DKT", dkt_scores), ("GRKT", grkt_scores)):
            for metric in ["auc", "accuracy", "bce", "brier"]:
                mean = float(frame[metric].mean())
                std = float(frame[metric].std(ddof=1))
                rows.append({"model": model, "metric": metric, "mean": mean, "std": std,
                             "mean_std": f"{mean:.5f} ± {std:.5f}"})
        comparison = pandas.DataFrame(rows)
        comparison.to_csv(metrics_dir / "grkt_vs_dkt.csv", index=False)
        return comparison

    if grkt_run_evaluation:
        grkt_check_test_coverage(grkt_events, grkt_test_scores, grkt_test_predictions)

    grkt_level2_comparison = None
    if grkt_run_evaluation:
        grkt_level2_comparison = grkt_compare_with_dkt_level2(grkt_test_scores, grkt_metrics_dir)
    return (grkt_dkt_results_root,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Phân tích quỹ đạo tri thức, hiệu chỉnh và ca điển hình

    Với trạng thái nắm vững $m_t$, đặt $\Delta_t=m_{t+1}-m_t$. Tập liên quan $R(c)$ là các concept kề với $c$ trong đồ thị GRKT **chỉ từ TRAIN** (`rel_map` hoặc `pre_map`), bỏ chính nó và padding; $U(c)$ là các concept còn lại. Với $\epsilon=0.01$, tiêu chí hướng là: trả lời đúng ⇒ $\Delta_t[c]\ge-\epsilon$ và trung bình trên $R(c)\ge-\epsilon$; trả lời sai ⇒ $\Delta_t[c]\le\epsilon$. Báo cáo cả bản target-only và bản related. Tiêu chí cục bộ là $\mathrm{mean}|\Delta_t[c]|/\mathrm{mean}_{k\in U(c)}|\Delta_t[k]|$ và tỷ lệ concept không liên quan có $|\Delta_t[k]|>0.05$. Đây là proxy của model, không phải ground truth.
    Với GRKT, $m_t=\sigma(master_t)$ (đầu ra `know_master_proj` là logit; $p=\sigma(master-\text{độ khó câu hỏi})$); với DKT, $m_t$ là xác suất dự đoán đúng của từng concept.
    Bật `grkt_run_analysis` để chạy các phép tính nặng, lưu CSV/PNG và mở dashboard.
    """)
    return


@app.cell
def _(
    grkt_device,
    grkt_dkt_results_root,
    grkt_feed_dict,
    grkt_fixed_noise,
    grkt_n_skills,
    json,
    torch,
):
    def grkt_trajectory_metrics(delta, concepts, answers, related, epsilon=0.01):
        _concepts = concepts.long().clamp_min(0).clamp_max(delta.shape[-1] - 1)
        _answers = answers.bool()
        _target = delta.gather(-1, _concepts.unsqueeze(-1)).squeeze(-1)
        _rel = related[_concepts]
        _rel_count = _rel.sum(-1).clamp_min(1)
        _rel_signed = (delta * _rel).sum(-1) / _rel_count
        _unrel = (~_rel).clone()
        _unrel.scatter_(-1, _concepts.unsqueeze(-1), False)
        _unrel_count = _unrel.sum(-1).clamp_min(1)
        _unrel_abs = (delta.abs() * _unrel).sum(-1) / _unrel_count
        _ratio = _target.abs()
        _large = ((delta.abs() > 0.05) * _unrel).sum(-1) / _unrel_count
        _valid = torch.isfinite(_target)
        _correct, _incorrect = _answers & _valid, (~_answers) & _valid
        _direction_target = ((_target[_correct] >= -epsilon).float().mean() if _correct.any() else torch.tensor(float("nan")))
        _direction_related = ((_rel_signed[_correct] >= -epsilon).float().mean() if _correct.any() else torch.tensor(float("nan")))
        _direction_incorrect = ((_target[_incorrect] <= epsilon).float().mean() if _incorrect.any() else torch.tensor(float("nan")))
        return {"direction_target": float(_direction_target.item()), "direction_related": float(_direction_related.item()), "direction_incorrect_target": float(_direction_incorrect.item()), "locality_ratio": float(_ratio[_valid].mean().item() / _unrel_abs[_valid].mean().clamp_min(1e-8).item()), "locality_unrelated_large_rate": float(_large[_valid].mean().item()), "n": int(_valid.sum().item())}


    def grkt_ece_mce(probabilities, labels, bins=15):
        _p, _y = torch.as_tensor(probabilities, dtype=torch.float32).flatten(), torch.as_tensor(labels, dtype=torch.float32).flatten()
        _edges = torch.linspace(0, 1, bins + 1, device=_p.device); _ids = torch.bucketize(_p, _edges[1:-1]).clamp_max(bins - 1); _ece = torch.zeros((), device=_p.device); _mce = torch.zeros((), device=_p.device); _rows = []
        for _bin in range(bins):
            _mask = _ids == _bin; _count = int(_mask.sum().item())
            if _count:
                _confidence, _accuracy = _p[_mask].mean(), _y[_mask].mean(); _gap = (_confidence - _accuracy).abs(); _ece += _gap * (_count / max(len(_p), 1)); _mce = torch.maximum(_mce, _gap); _rows.append(((_edges[_bin] + _edges[_bin + 1]) / 2, _confidence, _accuracy, _count))
        return float(_ece.item()), float(_mce.item()), _rows


    def grkt_analysis_states(model, loader):
        _states, _concepts, _answers, _masks, _probs = [], [], [], [], []
        model.eval()
        with torch.inference_mode(), grkt_fixed_noise(0):
            for _batch in loader:
                _values = []
                _hook = model.know_master_proj.register_forward_hook(lambda _, __, _output: _values.append(_output.detach()))
                try:
                    _feed = grkt_feed_dict(_batch); model(_feed)
                finally:
                    _hook.remove()
                _timeline = torch.sigmoid(torch.stack(_values, dim=1).squeeze(-1)[:, 1:, 1:])
                _dense = torch.full(_feed["filt"].shape, float("nan"), device=grkt_device); _dense[_feed["filt"]] = _feed["scores"].detach()
                _states.append(_timeline); _concepts.append(_batch["shft_cseqs"].to(grkt_device).long()); _answers.append(_batch["shft_rseqs"].to(grkt_device).long()); _masks.append(_batch["smasks"].to(grkt_device).bool()); _probs.append(_dense)
        return torch.cat(_states), torch.cat(_concepts), torch.cat(_answers), torch.cat(_masks), torch.cat(_probs)


    def grkt_dkt_analysis_states(model, loader):
        _states, _concepts, _answers, _masks, _probs = [], [], [], [], []
        model.eval()
        with torch.inference_mode():
            for _batch in loader:
                _c, _a = _batch["cseqs"].to(grkt_device).long(), _batch["rseqs"].to(grkt_device).long(); _output = model(_c, _a); _output = _output[0] if isinstance(_output, (tuple, list)) else _output.float()
                _states.append(_output); _concepts.append(_batch["shft_cseqs"].to(grkt_device).long()); _answers.append(_batch["shft_rseqs"].to(grkt_device).long()); _masks.append(_batch["smasks"].to(grkt_device).bool()); _probs.append(_output.gather(-1, _batch["shft_cseqs"].to(grkt_device).long().unsqueeze(-1)).squeeze(-1))
        return torch.cat(_states), torch.cat(_concepts), torch.cat(_answers), torch.cat(_masks), torch.cat(_probs)








    def grkt_load_dkt_analysis_model(seed):
        from pykt.models.dkt import DKT
        _root = grkt_dkt_results_root / "outputs"
        _seed_dir = _root / "checkpoints" / f"dkt_seed_{seed}"
        _metadata = json.loads((_seed_dir / "metadata.json").read_text(encoding="utf-8"))
        _model = DKT(num_c=grkt_n_skills, emb_size=_metadata["emb_size"], dropout=_metadata["dropout"], emb_type=_metadata["emb_type"]).to(grkt_device)
        assert int(_metadata["num_c"]) == int(grkt_n_skills)
        _model.load_state_dict(torch.load(_seed_dir / "qid_model.ckpt", map_location=grkt_device, weights_only=True))
        _model.eval()
        return _model

    return (
        grkt_analysis_states,
        grkt_dkt_analysis_states,
        grkt_ece_mce,
        grkt_load_dkt_analysis_model,
        grkt_trajectory_metrics,
    )


@app.cell
def _(
    grkt_analysis_states,
    grkt_cfg,
    grkt_checkpoint_dir,
    grkt_device,
    grkt_dkt_analysis_states,
    grkt_dkt_results_root,
    grkt_ece_mce,
    grkt_figures_dir,
    grkt_load_checkpoint,
    grkt_load_dkt_analysis_model,
    grkt_metrics_dir,
    grkt_n_problems,
    grkt_n_skills,
    grkt_pre_map,
    grkt_rel_map,
    grkt_run_analysis,
    grkt_test_loader,
    grkt_test_predictions,
    grkt_trajectory_metrics,
    json,
    numpy,
    pandas,
    torch,
):
    grkt_analysis_ready = False
    if grkt_run_analysis:
        grkt_metrics_dir.mkdir(parents=True, exist_ok=True)
        grkt_figures_dir.mkdir(parents=True, exist_ok=True)
        _related = torch.as_tensor((numpy.abs(grkt_rel_map) + numpy.abs(grkt_pre_map)) > 0, device=grkt_device, dtype=torch.bool)[1:, 1:]; _related.fill_diagonal_(False)
        _criteria_rows, _calibration_rows, _state_cache = [], [], {}
        _grkt_auc_by_seed = {int(_seed): float(json.loads((grkt_metrics_dir / f"grkt_seed_{_seed}_summary.json").read_text()).get("best_valid_auc", float("-inf"))) for _seed in grkt_cfg["seeds"] if (grkt_metrics_dir / f"grkt_seed_{_seed}_summary.json").is_file()}
        _dkt_file = pandas.read_csv(grkt_dkt_results_root / "outputs" / "dkt_test_predictions.csv")
        _dkt_file_seed = int(_dkt_file["seed"].iloc[0])
        for _seed in grkt_cfg["seeds"]:
            _grkt_model, _ = grkt_load_checkpoint(grkt_checkpoint_dir / f"grkt_seed_{_seed}_best.ckpt", grkt_cfg, grkt_n_skills, grkt_n_problems)
            _gs, _gc, _ga, _gm, _gp = grkt_analysis_states(_grkt_model, grkt_test_loader)
            _expected = grkt_test_predictions[grkt_test_predictions["seed"] == int(_seed)]["prob_correct"].to_numpy()
            assert numpy.max(numpy.abs(numpy.sort(_gp[_gm].detach().cpu().numpy()) - numpy.sort(_expected))) < 1e-5
            _gd = _gs[:, 1:] - _gs[:, :-1]; _valid = _gm[:, :-1] & _gm[:, 1:]
            _criteria = grkt_trajectory_metrics(_gd[_valid], _gc[:, :-1][_valid], _ga[:, :-1][_valid], _related)
            _criteria_rows.append({"model": "GRKT", "seed": int(_seed), **_criteria})
            _grkt_ece, _grkt_mce, _ = grkt_ece_mce(_gp[_gm], _ga[_gm])
            _calibration_rows.append({"model": "GRKT", "seed": int(_seed), "ece": _grkt_ece, "mce": _grkt_mce})
            _state_cache["GRKT", int(_seed)] = (_gs, _gc, _ga, _gm, _gp)
            _dkt_model = grkt_load_dkt_analysis_model(_seed)
            _ds, _dc, _da, _dm, _dp = grkt_dkt_analysis_states(_dkt_model, grkt_test_loader)
            if int(_seed) == _dkt_file_seed:
                assert numpy.max(numpy.abs(numpy.sort(_dp[_dm].detach().cpu().numpy()) - numpy.sort(_dkt_file["prob_correct"].to_numpy()))) < 1e-4
            _dd = _ds[:, 1:] - _ds[:, :-1]; _valid_d = _dm[:, :-1] & _dm[:, 1:]
            _criteria = grkt_trajectory_metrics(_dd[_valid_d], _dc[:, :-1][_valid_d], _da[:, :-1][_valid_d], _related)
            _criteria_rows.append({"model": "DKT", "seed": int(_seed), **_criteria})
            _ece, _mce, _ = grkt_ece_mce(_dp[_dm], _da[_dm])
            _calibration_rows.append({"model": "DKT", "seed": int(_seed), "ece": _ece, "mce": _mce})
            _state_cache["DKT", int(_seed)] = (_ds, _dc, _da, _dm, _dp)
        grkt_trajectory_criteria = pandas.DataFrame(_criteria_rows)
        grkt_trajectory_criteria.to_csv(grkt_metrics_dir / "grkt_trajectory_criteria.csv", index=False)
        grkt_calibration = pandas.DataFrame(_calibration_rows)
        grkt_calibration.to_csv(grkt_metrics_dir / "grkt_calibration.csv", index=False)
        print(grkt_trajectory_criteria.to_string(index=False))
        print(grkt_calibration.to_string(index=False))
        grkt_analysis_seed = int(max(_grkt_auc_by_seed, key=_grkt_auc_by_seed.get)) if _grkt_auc_by_seed else 42
        grkt_analysis_cache = _state_cache
        grkt_analysis_ready = True
    else:
        grkt_trajectory_criteria = pandas.DataFrame()
        grkt_calibration = pandas.DataFrame()
        grkt_analysis_seed = 42
        grkt_analysis_cache = {}
    return grkt_analysis_cache, grkt_analysis_ready, grkt_analysis_seed


@app.cell
def _(
    grkt_analysis_cache,
    grkt_analysis_ready,
    grkt_analysis_seed,
    grkt_ece_mce,
    grkt_figures_dir,
    grkt_n_skills,
    grkt_pykt_sequences,
    grkt_run_analysis,
    matplotlib,
    numpy,
):
    if grkt_run_analysis and grkt_analysis_ready:
        _best_seed = grkt_analysis_seed
        _gcache = grkt_analysis_cache["GRKT", _best_seed]
        _dcache = grkt_analysis_cache["DKT", _best_seed]
        _gprob, _glabel = _gcache[4][_gcache[3]], _gcache[2][_gcache[3]]
        _dprob, _dlabel = _dcache[4][_dcache[3]], _dcache[2][_dcache[3]]
        _fig, _ax = matplotlib.pyplot.subplots(figsize=(6, 4))
        for _prob, _labels, _name, _color in ((_gprob, _glabel, "GRKT", "tab:blue"), (_dprob, _dlabel, "DKT", "tab:orange")):
            _, _, _bins = grkt_ece_mce(_prob, _labels, 15)
            if _bins:
                _x = [float(_v[0].item()) for _v in _bins]
                _y = [float(_v[2].item()) for _v in _bins]
                _ax.plot(_x, _y, "o-", label=_name, color=_color)
        _ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
        _ax.set(xlabel="Xác suất dự đoán", ylabel="Tần suất đúng", title=f"Reliability diagram (seed {_best_seed})")
        _ax.legend(); _fig.tight_layout(); _fig.savefig(grkt_figures_dir / "grkt_reliability_diagram.png", dpi=160, bbox_inches="tight"); matplotlib.pyplot.show(); matplotlib.pyplot.close(_fig)
        _metadata = grkt_pykt_sequences[grkt_pykt_sequences["split"] == "test"].reset_index(drop=True)
        _groups = {}
        for _row_index, _row in _metadata.iterrows():
            _groups.setdefault(str(_row["student_id"]), []).append(int(_row_index))
        _eligible = []
        for _student, _indices in _groups.items():
            _valid_count = sum(int(_gcache[3][_i].sum().item()) for _i in _indices)
            if _valid_count >= 50:
                _accuracy = float(sum(int(_gcache[2][_i][_gcache[3][_i]].sum().item()) for _i in _indices) / _valid_count)
                _eligible.append((_student, _accuracy, _indices))
        if _eligible:
            _eligible.sort(key=lambda _v: (_v[1], _v[0]))
            _chosen = [_eligible[0], _eligible[len(_eligible) // 2], _eligible[-1]]
            grkt_typical_learners = []
            for _rank, (_student, _accuracy, _indices) in zip(("thấp", "trung vị", "cao"), _chosen):
                _row_index = _indices[0]
                _gs = numpy.concatenate([_gcache[0][_i][_gcache[3][_i]].detach().cpu().numpy() for _i in _indices])
                _ds = numpy.concatenate([_dcache[0][_i][_dcache[3][_i]].detach().cpu().numpy() for _i in _indices])
                _concepts = numpy.concatenate([_gcache[1][_i][_gcache[3][_i]].detach().cpu().numpy() for _i in _indices])
                _answers = numpy.concatenate([_gcache[2][_i][_gcache[3][_i]].detach().cpu().numpy() for _i in _indices])
                _practice = numpy.unique(_concepts)
                _fig, _axes = matplotlib.pyplot.subplots(1, 3, figsize=(15, 4))
                for _axis, _state, _title in ((_axes[0], _gs, "GRKT"), (_axes[1], _ds, "DKT")):
                    _axis.imshow(_state[:, _practice].T, aspect="auto", vmin=0, vmax=1, cmap="viridis")
                    _axis.set(title=_title, xlabel="Thời điểm", ylabel="Concept đã luyện")
                _counts = numpy.bincount(_concepts, minlength=grkt_n_skills)
                _top = numpy.argsort(_counts)[-4:][::-1]
                for _concept in _top:
                    _axes[2].plot(_gs[:, _concept], marker=".", label=f"c{_concept}")
                _axes[2].set(title="GRKT: 4 concept luyện nhiều nhất", ylim=(0, 1)); _axes[2].legend(fontsize=7)
                for _time, _answer in enumerate(_answers):
                    _answered_concept = int(_concepts[_time]); _axes[2].scatter(_time, _gs[_time, _answered_concept], marker="o" if _answer else "x", color="black", s=12)
                _fig.suptitle(f"Learner {_student} — tỉ lệ trả lời đúng {_accuracy:.3f} ({_rank})"); _fig.tight_layout(); _fig.savefig(grkt_figures_dir / f"grkt_typical_{_rank}.png", dpi=160, bbox_inches="tight"); matplotlib.pyplot.show(); matplotlib.pyplot.close(_fig)
                grkt_typical_learners.append({"student_id": _student, "accuracy": _accuracy, "group": _rank})
        else:
            grkt_typical_learners = []
    else:
        print("Bật grkt_run_analysis để chạy phân tích quỹ đạo và biểu đồ.")
        grkt_typical_learners = []
    return


@app.cell
def _(
    grkt_analysis_cache,
    grkt_analysis_ready,
    grkt_analysis_seed,
    grkt_dkt_results_root,
    grkt_events,
    grkt_metrics_dir,
    grkt_n_skills,
    grkt_pre_map,
    grkt_pykt_sequences,
    grkt_rel_map,
    grkt_run_analysis,
    grkt_test_predictions,
    json,
    numpy,
    pandas,
):
    if grkt_run_analysis and grkt_analysis_ready:
        _seed = grkt_analysis_seed
        _pred = grkt_test_predictions[grkt_test_predictions["seed"] == _seed].copy()
        _dpath = grkt_dkt_results_root / "outputs" / "dkt_test_predictions.csv"
        _dframe = pandas.read_csv(_dpath)
        _dkt_seed = int(_dframe["seed"].iloc[0])
        _dframe["user_id"] = _dframe["user_id"].astype(str)
        _dframe["event_pos"] = _dframe["event_pos"].astype("int64")
        _dframe["skill_idx"] = _dframe["skill_idx"].astype("int64")
        _dframe = _dframe[["user_id", "event_pos", "skill_idx", "prob_correct"]].rename(columns={"prob_correct": "p_dkt"})
        _pred = _pred.merge(_dframe, on=["user_id", "event_pos", "skill_idx"], how="inner")
        _gcache = grkt_analysis_cache["GRKT", _seed]
        _metadata = grkt_pykt_sequences[grkt_pykt_sequences["split"] == "test"].reset_index(drop=True)
        _lookup = {(str(_metadata.iloc[_i]["student_id"]), int(_p)): (_i, _t) for _i in range(len(_metadata)) for _t, _p in enumerate(json.loads(_metadata.iloc[_i]["event_positions"])[1:])}
        _pred["confidence"] = (_pred["prob_correct"] - 0.5).abs()
        _pred["_ok"] = _pred["prediction_correct"].astype(bool)
        _pred = _pred[_pred["event_pos"] >= 10].sort_values(["confidence", "user_id", "event_pos"], ascending=[False, True, True])
        _test_events = grkt_events[grkt_events["split"] == "test"].assign(user_id=lambda _d: _d["user_id"].astype(str))
        _by_user = {str(_u): _g.sort_values("event_pos") for _u, _g in _test_events.groupby("user_id")}
        _top_related = {}
        for _c in range(grkt_n_skills):
            _w = numpy.abs(grkt_rel_map[_c + 1, 1:]) + numpy.abs(grkt_pre_map[_c + 1, 1:])
            _top_related[_c] = [int(_x) for _x in numpy.argsort(_w)[::-1] if _w[_x] > 0][:3]
        _chosen_cases, _used_students, _used_concepts = [], set(), set()
        for _want in (True, False):
            _qualified, _fallback, _scan_students, _scan_concepts = [], [], set(_used_students), set(_used_concepts)
            for _, _row in _pred[_pred["_ok"] == _want].iterrows():
                _student, _concept, _pos = str(_row["user_id"]), int(_row["skill_idx"]), int(_row["event_pos"])
                if _student in _scan_students or _concept in _scan_concepts or (_student, _pos) not in _lookup: continue
                _history = _by_user.get(_student, _test_events.iloc[0:0]); _history = _history[_history["event_pos"] < _pos]
                _has_related = any((_history["skill_idx"] == _x).any() for _x in _top_related[_concept])
                if _has_related and len(_qualified) < 5: _qualified.append(_row); _scan_students.add(_student); _scan_concepts.add(_concept)
                elif len(_fallback) < 5: _fallback.append(_row); _scan_students.add(_student); _scan_concepts.add(_concept)
                if len(_qualified) >= 5: break
            for _row in _qualified + _fallback:
                _student, _concept = str(_row["user_id"]), int(_row["skill_idx"])
                if _student in _used_students or _concept in _used_concepts: continue
                _used_students.add(_student); _used_concepts.add(_concept); _chosen_cases.append(_row)
                if len([_x for _x in _chosen_cases if bool(_x["_ok"]) == _want]) >= 5: break
        _case_rows = []
        for _row in _chosen_cases:
            _student, _pos, _concept = str(_row["user_id"]), int(_row["event_pos"]), int(_row["skill_idx"])
            _row_index, _time = _lookup[(_student, _pos)]
            _full_history = _by_user.get(_student, _test_events.iloc[0:0]); _full_history = _full_history[_full_history["event_pos"] < _pos]
            _history = _full_history.tail(10)
            _top = _top_related[_concept]
            _related_text = []
            for _related_concept in _top:
                _related_history = _full_history[_full_history["skill_idx"] == _related_concept]
                _related_text.append(f"c{_related_concept}: {int(_related_history['correct'].sum())}/{len(_related_history)} đúng")
            _mastery = float(_gcache[0][_row_index, _time, _concept].detach().cpu().item())
            _last = "; ".join(f"c{int(_x.skill_idx)}={int(_x.correct)}" for _x in _history.itertuples())
            _evidence = f"Concept c{_concept} có mastery trước trả lời {_mastery:.2f}, p_GRKT={float(_row['prob_correct']):.2f}; lịch sử liên quan: {', '.join(_related_text) or 'không có dữ liệu'}."
            _case_rows.append({"dkt_seed": _dkt_seed, "correct_prediction": bool(_row["_ok"]), "user_id": _student, "event_pos": _pos, "skill_idx": _concept, "p_grkt": float(_row["prob_correct"]), "p_dkt": float(_row["p_dkt"]), "mastery_before": _mastery, "last_10": _last, "top_related": " | ".join(_related_text), "evidence": _evidence})
        grkt_case_studies = pandas.DataFrame(_case_rows)
        grkt_case_studies.to_csv(grkt_metrics_dir / "grkt_case_studies.csv", index=False)
        print(grkt_case_studies.to_string(index=False))
    else:
        grkt_case_studies = pandas.DataFrame()
    return (grkt_case_studies,)


@app.cell
def _(grkt_analysis_ready, grkt_events, grkt_run_analysis):
    if grkt_run_analysis and grkt_analysis_ready:
        grkt_dashboard_ids = sorted({str(_x) for _x in grkt_events.loc[grkt_events["split"] == "test", "user_id"]})[:200]
    else:
        grkt_dashboard_ids = []
    return (grkt_dashboard_ids,)


@app.cell
def _(
    display,
    grkt_analysis_cache,
    grkt_analysis_ready,
    grkt_analysis_seed,
    grkt_case_studies,
    grkt_dashboard_ids,
    grkt_platform,
    grkt_pykt_sequences,
    grkt_run_analysis,
    ipywidgets,
    marimo,
    matplotlib,
    pandas,
):
    if grkt_platform == "molab" and marimo is not None:
        grkt_dashboard_dropdown = marimo.ui.dropdown(options=grkt_dashboard_ids or {"Phân tích chưa bật": ""}, label="Chọn learner test")
    else:
        grkt_dashboard_dropdown = ipywidgets.Dropdown(options=grkt_dashboard_ids, description="Learner:") if ipywidgets is not None else None
    if grkt_dashboard_dropdown is not None:
        display(grkt_dashboard_dropdown)
    def grkt_render_dashboard(_student):
        if not grkt_run_analysis or not grkt_analysis_ready:
            return "Bật `grkt_run_analysis` để xem dashboard learner."
        _metadata = grkt_pykt_sequences[grkt_pykt_sequences["split"] == "test"].reset_index(drop=True)
        _indices = [_i for _i in range(len(_metadata)) if str(_metadata.iloc[_i]["student_id"]) == str(_student)]
        if not _indices:
            return "Chọn một learner test."
        _gcache = grkt_analysis_cache["GRKT", grkt_analysis_seed]; _dcache = grkt_analysis_cache["DKT", grkt_analysis_seed]
        _table_parts = []
        for _i in _indices:
            _valid = _gcache[3][_i].detach().cpu().numpy().astype(bool)
            _table_parts.append(pandas.DataFrame({"concept": _gcache[1][_i].detach().cpu().numpy()[_valid], "correct": _gcache[2][_i].detach().cpu().numpy()[_valid], "p_GRKT": _gcache[4][_i].detach().cpu().numpy()[_valid], "p_DKT": _dcache[4][_i].detach().cpu().numpy()[_valid]}))
        _table_valid = pandas.concat(_table_parts, ignore_index=True)
        _fig, _axes = matplotlib.pyplot.subplots(1, 2, figsize=(12, 4))
        _axes[0].imshow(_gcache[0][_indices[0]].detach().cpu().numpy().T, aspect="auto", vmin=0, vmax=1, cmap="viridis"); _axes[0].set_title("GRKT mastery")
        _axes[1].imshow(_dcache[0][_indices[0]].detach().cpu().numpy().T, aspect="auto", vmin=0, vmax=1, cmap="viridis"); _axes[1].set_title("DKT proxy")
        _last = _table_valid.iloc[-1]; _evidence = grkt_case_studies[grkt_case_studies["user_id"].astype(str) == str(_student)]
        _header = f"Learner {_student}; cuối c{int(_last['concept'])}, p_GRKT={_last['p_GRKT']:.3f}, p_DKT={_last['p_DKT']:.3f}."
        if len(_evidence): _header += " " + str(_evidence.iloc[-1]["evidence"])
        return _header, _table_valid, _fig

    return grkt_dashboard_dropdown, grkt_render_dashboard


@app.cell
def _(
    display,
    grkt_dashboard_dropdown,
    grkt_platform,
    grkt_render_dashboard,
    marimo,
):
    if grkt_platform == "molab" and marimo is not None:
        _view = grkt_render_dashboard(grkt_dashboard_dropdown.value)
        _view = marimo.vstack([marimo.md(_view[0]), marimo.ui.table(_view[1], selection=None), _view[2]]) if isinstance(_view, tuple) else marimo.md(_view)
        _view
    elif grkt_dashboard_dropdown is not None:
        def _grkt_widget_output(change=None):
            from IPython.display import clear_output
            clear_output(wait=True)
            _view = grkt_render_dashboard(grkt_dashboard_dropdown.value)
            display(*_view) if isinstance(_view, tuple) else display(_view)
        grkt_dashboard_dropdown.observe(_grkt_widget_output, names="value")
        _grkt_widget_output()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Kiểm toán cuối

    Kiểm tra tính toàn vẹn dữ liệu, đồ thị GRKT chỉ từ train, căn chỉnh mục tiêu test với DKT Level 2 và đủ ba seed; kết quả được tổng hợp thành bảng PASS/FAIL.
    """)
    return


@app.cell
def _(grkt_events, grkt_run_evaluation, grkt_skill_map, grkt_split_map, json):
    def grkt_audit_dataset(events, skill_map, split_map):
        import hashlib

        df = events.copy()
        df["user_id"] = df["user_id"].astype("string").str.strip()
        df["split"] = df["split"].astype("string")

        for col in ["event_pos", "skill_idx", "correct"]:
            df[col] = df[col].astype("int64")

        df = df.sort_values(
            ["user_id", "event_pos"],
            kind="stable"
        ).reset_index(drop=True)

        users = {
            name: set(df.loc[df["split"] == name, "user_id"])
            for name in ["train", "valid", "test"]
        }

        checks = {
            "Student splits disjoint": (
                users["train"].isdisjoint(users["valid"])
                and users["train"].isdisjoint(users["test"])
                and users["valid"].isdisjoint(users["test"])
            ),
            "Student split mapping": bool(
                (df["user_id"].map(split_map) == df["split"]).all()
            ),
            "Unique student-event positions": bool(
                ~df.duplicated(["user_id", "event_pos"]).any()
            ),
            "Chronological positions": bool(
                df["event_pos"].eq(
                    df.groupby("user_id").cumcount()
                ).all()
            ),
            "Valid concept indices": bool(
                df["skill_idx"].between(
                    0, len(skill_map) - 1
                ).all()
            ),
            "Binary correctness": bool(
                df["correct"].isin([0, 1]).all()
            ),
        }

        canonical = df[
            ["user_id", "event_pos", "skill_idx", "correct", "split"]
        ].to_csv(index=False, lineterminator="\n")

        events_hash = hashlib.sha256(
            canonical.encode("utf-8")
        ).hexdigest()

        mapping_text = json.dumps(
            {str(k): int(v) for k, v in skill_map.items()},
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":")
        )

        mapping_hash = hashlib.sha256(
            mapping_text.encode("utf-8")
        ).hexdigest()

        print("===== DATASET INTEGRITY =====")

        for name, passed in checks.items():
            print(f"[{'PASS' if passed else 'FAIL'}] {name}")

        print("\nSplit statistics:")
        print(
            df.groupby("split").agg(
                students=("user_id", "nunique"),
                interactions=("correct", "size")
            ).to_string()
        )

        print("\nEVENTS_SHA256:", events_hash)
        print("MAPPING_SHA256:", mapping_hash)

        return {
            "checks": checks,
            "events_hash": events_hash,
            "mapping_hash": mapping_hash
        }

    if grkt_run_evaluation:

        grkt_audit_dataset_result = grkt_audit_dataset(
            grkt_events,
            grkt_skill_map,
            grkt_split_map
        )
    return (grkt_audit_dataset_result,)


@app.cell
def _(
    grkt_build_rel_pre_maps,
    grkt_cfg,
    grkt_events,
    grkt_n_skills,
    grkt_pre_map,
    grkt_processed_dir,
    grkt_rel_map,
    grkt_run_evaluation,
    numpy,
):
    def grkt_audit_graph(events, n_skills, cfg):
        _train_events = events[events["split"] == "train"].copy()
        _rebuilt_rel, _rebuilt_pre, _rebuilt_stats = grkt_build_rel_pre_maps(
            _train_events, n_skills, cfg["rel_pre_cold_thresh"]
        )
        _rebuilt_all_rel, _rebuilt_all_pre, _ = grkt_build_rel_pre_maps(
            events, n_skills, cfg["rel_pre_cold_thresh"]
        )
        _saved_rel = numpy.load(
            grkt_processed_dir / "grkt_rel_map.npy", allow_pickle=False
        )
        _saved_pre = numpy.load(
            grkt_processed_dir / "grkt_pre_map.npy", allow_pickle=False
        )
        _checks = {
            "Similarity map matches train-only reconstruction": bool(
                numpy.array_equal(_rebuilt_rel, _saved_rel)
                and numpy.array_equal(_rebuilt_rel, grkt_rel_map)
            ),
            "Prerequisite map matches train-only reconstruction": bool(
                numpy.array_equal(_rebuilt_pre, _saved_pre)
                and numpy.array_equal(_rebuilt_pre, grkt_pre_map)
            ),
            "Validation and test events do not change maps": bool(
                numpy.array_equal(_rebuilt_rel, _rebuilt_all_rel)
                and numpy.array_equal(_rebuilt_pre, _rebuilt_all_pre)
            ),
            "Map shapes include padding": (
                _saved_rel.shape == (n_skills + 1, n_skills + 1)
                and _saved_pre.shape == _saved_rel.shape
            ),
            "Padding row and column are zero": bool(
                numpy.allclose(_saved_rel[0], 0)
                and numpy.allclose(_saved_rel[:, 0], 0)
                and numpy.allclose(_saved_pre[0], 0)
                and numpy.allclose(_saved_pre[:, 0], 0)
            ),
            "Diagonal is zero": bool(
                numpy.allclose(numpy.diag(_saved_rel), 0)
                and numpy.allclose(numpy.diag(_saved_pre), 0)
            ),
            "Graph weights finite": bool(
                numpy.isfinite(_saved_rel).all()
                and numpy.isfinite(_saved_pre).all()
            ),
        }
        print("===== GRKT GRAPH INTEGRITY =====")
        for _name, _passed in _checks.items():
            print(f"[{'PASS' if _passed else 'FAIL'}] {_name}")
        print("Train graph statistics:", _rebuilt_stats)
        return {"checks": _checks}

    if grkt_run_evaluation:
        grkt_audit_graph_result = grkt_audit_graph(
            grkt_events, grkt_n_skills, grkt_cfg
        )
    return (grkt_audit_graph_result,)


@app.cell
def _(
    grkt_cfg,
    grkt_dkt_results_root,
    grkt_events,
    grkt_run_evaluation,
    grkt_test_predictions,
    grkt_test_scores,
    numpy,
    pandas,
):
    def grkt_audit_test(events, scores, predictions, cfg, dkt_predictions=None):
        _reference = events[
            (events["split"] == "test") & (events["event_pos"] > 0)
        ][["user_id", "event_pos", "skill_idx", "correct"]].copy()
        _key = ["user_id", "event_pos", "skill_idx", "correct"]
        _reference["user_id"] = _reference["user_id"].astype(str)
        for _col in _key[1:]:
            _reference[_col] = _reference[_col].astype("int64")
        _expected_seeds = {int(_seed) for _seed in cfg["seeds"]}
        _actual_seeds = set(scores["seed"].astype(int))
        _checks = {
            "Three seed experiments": (
                _actual_seeds == _expected_seeds
                and len(scores) == len(_expected_seeds)
            ),
            "Same target count across runs": bool(
                scores["n_targets"].eq(len(_reference)).all()
            ),
            "Valid test metrics": bool(
                numpy.isfinite(
                    scores[["auc", "accuracy", "bce", "brier"]].to_numpy(dtype=float)
                ).all()
            ),
        }
        _target_sets = {}
        for _seed, _pred in predictions.groupby("seed"):
            _current = _pred[_key].copy()
            _current["user_id"] = _current["user_id"].astype(str)
            for _col in _key[1:]:
                _current[_col] = _current[_col].astype("int64")
            _target_sets[int(_seed)] = set(map(tuple, _current[_key].to_numpy()))
            _checks[f"seed {int(_seed)} target alignment"] = bool(
                len(_current) == len(_reference)
                and _target_sets[int(_seed)] == set(
                    map(tuple, _reference[_key].to_numpy())
                )
            )
        if dkt_predictions is not None:
            _dkt_seed_values = set(dkt_predictions["seed"].astype(int))
            assert len(_dkt_seed_values) == 1, (
                "DKT predictions must come from exactly one seed"
            )
            _dkt_seed = next(iter(_dkt_seed_values))
            _dkt = dkt_predictions.copy()
            _dkt["user_id"] = _dkt["user_id"].astype(str)
            for _col in _key[1:]:
                _dkt[_col] = _dkt[_col].astype("int64")
            assert not _dkt[_key].duplicated().any(), (
                "DKT predictions must not contain duplicate target keys"
            )
            _dkt_target_set = set(map(tuple, _dkt[_key].to_numpy()))
            for _seed in _expected_seeds:
                _checks[
                    f"seed {_seed} target alignment with DKT (best seed {_dkt_seed})"
                ] = (
                    len(_dkt) == len(_reference)
                    and _dkt_target_set == _target_sets.get(_seed, set())
                )
        else:
            _checks["Target alignment with DKT"] = False
        print("===== TEST AUDIT =====")
        for _name, _passed in _checks.items():
            print(f"[{'PASS' if _passed else 'FAIL'}] {_name}")
        print("\nTest targets:", len(_reference))
        print("\nMean ± Std:")
        print(scores[["auc", "accuracy", "bce", "brier"]].agg(["mean", "std"]).round(5))
        return {"checks": _checks}

    if grkt_run_evaluation:
        _dkt_predictions = pandas.read_csv(
            grkt_dkt_results_root / "outputs" / "dkt_test_predictions.csv"
        )
        grkt_audit_test_result = grkt_audit_test(
            grkt_events, grkt_test_scores, grkt_test_predictions, grkt_cfg, _dkt_predictions
        )
    return (grkt_audit_test_result,)


@app.cell
def _(
    PYKT_UPSTREAM_REVISION,
    grkt_audit_dataset_result,
    grkt_audit_graph_result,
    grkt_audit_test_result,
    grkt_cfg,
    grkt_dkt_results_root,
    grkt_metrics_dir,
    grkt_run_evaluation,
    json,
    pandas,
):
    def grkt_audit_finalize(
        dataset_result, graph_result, test_result,
        dkt_events_hash=None, dkt_mapping_hash=None
    ):
        _groups = {
            "Dataset": dataset_result["checks"],
            "Graph": graph_result["checks"],
            "Test": test_result["checks"],
        }
        _records = [
            {"group": _group, "criterion": _name,
             "status": "PASS" if _passed else "FAIL"}
            for _group, _checks in _groups.items()
            for _name, _passed in _checks.items()
        ]
        _manifest_available = (
            dkt_events_hash is not None and dkt_mapping_hash is not None
        )
        _dataset_match = (
            _manifest_available
            and dkt_events_hash == dataset_result["events_hash"]
            and dkt_mapping_hash == dataset_result["mapping_hash"]
        )
        _records.append({
            "group": "DKT Level 2 comparison",
            "criterion": "Same events and concept mapping",
            "status": (
                "PASS" if _dataset_match
                else "FAIL" if _manifest_available else "PENDING"
            ),
        })
        _report = pandas.DataFrame(_records)
        _report.to_csv(grkt_metrics_dir / "grkt_level2_audit.csv", index=False)
        print("===== LEVEL 2 FINAL AUDIT =====")
        print(_report.to_string(index=False))
        print("\nStatus counts:")
        print(_report["status"].value_counts().to_string())
        if _report["status"].eq("PASS").all():
            print("LEVEL 2 TECHNICAL AUDIT: PASS")
        elif _report["status"].eq("FAIL").any():
            print("LEVEL 2 TECHNICAL AUDIT: REVIEW REQUIRED")
        else:
            print("DKT Level 2 comparison pending")
        return _report

    grkt_level2_audit = None
    if grkt_run_evaluation:
        _manifest_path = (
            grkt_dkt_results_root / "outputs" / "dkt_dataset_manifest.json"
        )
        _manifest = None
        if _manifest_path.exists():
            _manifest = json.loads(_manifest_path.read_text(encoding="utf-8"))
            if not isinstance(_manifest, dict):
                raise ValueError("DKT manifest must be a JSON object")
            _required = {
                "dataset", "events_hash", "mapping_hash",
                "implementation", "upstream_revision",
            }
            if not _required.issubset(_manifest):
                raise ValueError("DKT manifest is missing required provenance fields")
            if _manifest["dataset"] != grkt_cfg["dataset"]:
                raise ValueError("DKT manifest dataset does not match selected dataset")
            if (
                _manifest["implementation"] != "pykt"
                or _manifest["upstream_revision"] != PYKT_UPSTREAM_REVISION
            ):
                raise ValueError("DKT manifest does not match the Level 2 pyKT revision")
            for _name in ("events_hash", "mapping_hash"):
                _value = _manifest[_name]
                if (
                    not isinstance(_value, str) or len(_value) != 64
                    or any(_char not in "0123456789abcdef" for _char in _value)
                ):
                    raise ValueError(f"DKT manifest {_name} must be lowercase SHA-256")
        grkt_level2_audit = grkt_audit_finalize(
            grkt_audit_dataset_result, grkt_audit_graph_result,
            grkt_audit_test_result,
            _manifest.get("events_hash") if _manifest else None,
            _manifest.get("mapping_hash") if _manifest else None,
        )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## W&B: lưu và khôi phục bundle GRKT

    Chức năng độc lập với tiền xử lý và huấn luyện. Chọn `Save` hoặc `Load`, đặt
    `kt_wandb_submit = True`; khóa API chỉ đọc từ `WANDB_API_KEY` hoặc hỏi tương tác.
    Bundle `kt-grkt-<dataset>-level2` chỉ chứa kết quả GRKT, checkpoint và provenance
    được kiểm tra; DKT dùng bundle `kt-pykt-dkt-<dataset>-level2`; không tải dữ liệu
    thô, cache, thư mục W&B hay thông tin bí mật.

    Khôi phục kiểm tra manifest, provenance, schema điểm số và xung đột tệp trước khi
    ghi. Notebook/môi trường được lưu riêng dưới `KT_WORKSPACE/kt_wandb_restore/`, không ghi đè notebook đang chạy.
    có thể khôi phục một bundle bất kỳ vào thư mục đích; `kt_wandb_load` là wrapper
    cho bundle DKT hoặc GRKT Level 2.
    """)
    return


@app.cell
def _(grkt_dataset):
    kt_wandb_model = "GRKT"
    kt_wandb_seeds = [42, 123, 2026]
    kt_wandb_modes = []
    kt_wandb_score_name = "grkt_test_scores.csv"
    kt_wandb_dataset = grkt_dataset
    kt_wandb_action = "Load"
    kt_wandb_entity = "25c1101716-i-h-c-qu-c-gia-tp-hcm"
    kt_wandb_project = "kt-level2"
    kt_wandb_version = "v2"
    kt_wandb_submit = False
    return (
        kt_wandb_action,
        kt_wandb_dataset,
        kt_wandb_entity,
        kt_wandb_model,
        kt_wandb_modes,
        kt_wandb_project,
        kt_wandb_score_name,
        kt_wandb_seeds,
        kt_wandb_submit,
        kt_wandb_version,
    )


@app.cell
def _(
    kt_wandb_action,
    kt_wandb_dataset,
    kt_wandb_entity,
    kt_wandb_load,
    kt_wandb_model,
    kt_wandb_modes,
    kt_wandb_project,
    kt_wandb_resolve_api_key,
    kt_wandb_save,
    kt_wandb_score_name,
    kt_wandb_seeds,
    kt_wandb_submit,
    kt_wandb_version,
):
    if kt_wandb_submit:
        _kt_wandb_api_key = kt_wandb_resolve_api_key(None)
        if not _kt_wandb_api_key:
            from getpass import getpass
            _kt_wandb_api_key = getpass("W&B API key: ")
        if kt_wandb_action == "Save":
            kt_wandb_save(
                model=kt_wandb_model,
                dataset=kt_wandb_dataset,
                entity=kt_wandb_entity,
                project=kt_wandb_project,
                api_key=_kt_wandb_api_key,
                seeds=kt_wandb_seeds,
                modes=kt_wandb_modes,
                score_name=kt_wandb_score_name,
            )
        elif kt_wandb_action == "Load":
            kt_wandb_load(
                model=kt_wandb_model,
                dataset=kt_wandb_dataset,
                entity=kt_wandb_entity,
                project=kt_wandb_project,
                api_key=_kt_wandb_api_key,
                version=kt_wandb_version,
                seeds=kt_wandb_seeds,
                modes=kt_wandb_modes,
                score_name=kt_wandb_score_name,
            )
        else:
            raise ValueError("W&B action must be Save or Load")
    else:
        print("W&B idle: set kt_wandb_submit = True to run the selected action.")
    return


if __name__ == "__main__":
    app.run()
