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
    # DKT — Knowledge Tracing

    Notebook DKT cho ASSISTments 2009 và ASSISTments 2017, dùng toàn bộ sinh viên, chia theo sinh viên không chồng lấn 70/15/15 và chạy ba seed 42, 123, 2026. Phần làm sạch, lấy mẫu/chia sinh viên, xuất chuỗi và báo cáo là glue tùy chỉnh cho bài tập; kiến trúc DKT, huấn luyện, đánh giá và dataset loader được gọi trực tiếp từ pyKT upstream (MIT), commit `ccbaf37b07e3e7ff7b2415475b2faacb967d54ea`.

    Dữ liệu ASSISTments 2017 lấy từ [ASSISTments 2017 Data Mining Competition](https://sites.google.com/site/assistmentsdata/datasets/2017-assistments-data-mining-competition) và W&B artifact là bản sao gzip byte-for-byte của tệp gốc.

    Tài liệu: [bài báo DKT](https://arxiv.org/abs/1506.05908) · [pyKT repository](https://github.com/pykt-team/pykt-toolkit/tree/ccbaf37b07e3e7ff7b2415475b2faacb967d54ea) · [upstream DKT source](https://github.com/pykt-team/pykt-toolkit/blob/ccbaf37b07e3e7ff7b2415475b2faacb967d54ea/pykt/models/dkt.py). pyKT `DKT` dùng LSTM; notebook không tái định nghĩa model.

    ## 1. Môi trường và cấu hình

    Thiết lập pyKT đã pin, xác nhận commit nguồn, cấu hình mô hình và dùng thư mục workspace chung theo môi trường (`KT_WORKSPACE`, `/content` trên Colab, `/marimo` trên Molab, hoặc `~/kt-workspace`); thiết bị CUDA chỉ cần khi bật chạy GPU.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Điều khiển chạy notebook

    Chọn `dkt_dataset` (`assist2009` hoặc `assist2017`). Fresh full run: bật `dkt_run_data_pipeline`, `dkt_run_training`, `dkt_run_evaluation`, `dkt_run_analysis` và `dkt_run_report`; `dkt_run_smoke_test` là tùy chọn. Sau W&B Load, trước tiên gửi thao tác Load riêng với các cờ chạy tắt; sau khi tải xong, bật `dkt_run_data_pipeline`, `dkt_run_evaluation`, `dkt_run_analysis`, `dkt_run_report` (giữ `dkt_run_training=False`) rồi chạy lại theo thứ tự. Data pipeline cần thiết vì artifact không chứa dữ liệu thô.
    """)
    return


@app.cell
def _():
    dkt_dataset = "assist2009"
    dkt_run_data_pipeline = False
    dkt_run_smoke_test = False
    dkt_run_training = False
    dkt_run_evaluation = False
    dkt_run_analysis = False
    dkt_run_report = False
    return (
        dkt_dataset,
        dkt_run_analysis,
        dkt_run_data_pipeline,
        dkt_run_evaluation,
        dkt_run_report,
        dkt_run_smoke_test,
        dkt_run_training,
    )


@app.cell
def _(
    dkt_dataset,
    dkt_run_analysis,
    dkt_run_evaluation,
    dkt_run_report,
    dkt_run_smoke_test,
    dkt_run_training,
):
    import sys
    import json
    import random
    import subprocess
    import importlib
    import shutil
    import time
    import hashlib
    from importlib.metadata import PackageNotFoundError, distribution, distributions
    from pathlib import Path

    # Molab Secrets are written to .env but not exported to the kernel.
    _os = __import__("os")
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
                    if not _os.environ.get(_env_key) or _os.environ[_env_key].strip() == _env_value:
                        _os.environ[_env_key] = _env_value
                    else:
                        _os.environ.setdefault(_env_key, _env_value)
    import numpy
    import pandas
    import torch
    import matplotlib.pyplot
    from torch.utils.data import DataLoader
    from sklearn.metrics import log_loss, brier_score_loss

    DKT_PYKT_REVISION = "ccbaf37b07e3e7ff7b2415475b2faacb967d54ea"
    DKT_ASSIST2017_GZ_SHA256 = "c6e21e4d65c036a08aeec11ef72eb689b0d8609cd5719052d1ea946055107a6b"
    DKT_ASSIST2017_CSV_SHA256 = "b5b366b11d9250af319f3117c5ccb39544fd72379026bfd33514e4bbd047bf73"
    def _dkt_pykt_is_pinned():
        try:
            _dist = distribution("pykt-toolkit")
            _direct = json.loads(_dist.read_text("direct_url.json") or "{}")
            return (
                _direct.get("vcs_info", {}).get("commit_id") == DKT_PYKT_REVISION
                and "github.com/pykt-team/pykt-toolkit"
                in _direct.get("url", "").rstrip("/").lower()
            )
        except (PackageNotFoundError, TypeError, json.JSONDecodeError):
            return False

    _dkt_use_checkout = not _dkt_pykt_is_pinned()
    _dkt_workspace = Path(_os.environ.get("KT_WORKSPACE", "/marimo")).expanduser()
    _dkt_checkout = _dkt_workspace / f"pykt-toolkit-{DKT_PYKT_REVISION[:12]}"
    _dkt_use_checkout = not _dkt_pykt_is_pinned()
    if _dkt_use_checkout:
        _dkt_workspace.mkdir(parents=True, exist_ok=True)
        _dkt_valid_checkout = False
        if (_dkt_checkout / ".git").is_dir():
            _dkt_head = subprocess.run(
                ["git", "-C", str(_dkt_checkout), "rev-parse", "HEAD"],
                check=False, capture_output=True, text=True,
            ).stdout.strip()
            _dkt_valid_checkout = _dkt_head == DKT_PYKT_REVISION
        if _dkt_checkout.exists() and not _dkt_valid_checkout:
            raise RuntimeError(
                f"Existing checkout { _dkt_checkout } is not the pinned revision; "
                "remove or rename it manually, then rerun the notebook."
            )
        if "pykt" in sys.modules:
            _dkt_loaded_path = Path(sys.modules["pykt"].__file__).resolve()
            if not _dkt_valid_checkout or not _dkt_loaded_path.is_relative_to(_dkt_checkout.resolve()):
                raise RuntimeError(
                    "A foreign pykt-toolkit is already loaded. Restart Molab "
                    "before installing the pinned checkout."
                )
        if not _dkt_valid_checkout:
            _dkt_tmp_checkout = _dkt_workspace / f".{_dkt_checkout.name}.tmp-{_os.getpid()}"
            if _dkt_tmp_checkout.exists():
                shutil.rmtree(_dkt_tmp_checkout)
            subprocess.run(
                ["git", "clone", "--quiet", "https://github.com/pykt-team/pykt-toolkit.git", str(_dkt_tmp_checkout)],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(_dkt_tmp_checkout), "checkout", "--quiet", DKT_PYKT_REVISION],
                check=True,
            )
            _dkt_head = subprocess.run(
                ["git", "-C", str(_dkt_tmp_checkout), "rev-parse", "HEAD"],
                check=True, capture_output=True, text=True,
            ).stdout.strip()
            if _dkt_head != DKT_PYKT_REVISION:
                raise RuntimeError("Fetched pykt-toolkit checkout has the wrong revision.")
            _dkt_tmp_checkout.replace(_dkt_checkout)
        sys.path.insert(0, str(_dkt_checkout))
        _dkt_missing = [
            _name for _name in ("entmax", "einops")
            if importlib.util.find_spec(_name) is None
        ]
        if _dkt_missing:
            _dkt_pip = shutil.which("uv")
            _dkt_install = (
                [_dkt_pip, "pip", "install", "--python", sys.executable, "--no-deps"]
                if _dkt_pip else [sys.executable, "-m", "pip", "install", "--no-deps"]
            )
            _dkt_specs = [
                "entmax==1.3" if _name == "entmax" else "einops"
                for _name in _dkt_missing
            ]
            subprocess.run(_dkt_install + _dkt_specs, check=True)
            importlib.invalidate_caches()

    try:
        _dkt_pykt_dist = None if _dkt_use_checkout else distribution("pykt-toolkit")
        import pykt
    except (ImportError, PackageNotFoundError, TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            "Pinned pykt-toolkit is unavailable after setup "
            f"(missing dependency or import error: {exc})."
        ) from exc
    _dkt_pykt_path = Path(pykt.__file__).resolve()
    if _dkt_use_checkout:
        if not _dkt_pykt_path.is_relative_to(_dkt_checkout.resolve()):
            raise RuntimeError("Imported pykt is outside the verified pinned checkout.")
    else:
        _dkt_direct = json.loads(_dkt_pykt_dist.read_text("direct_url.json") or "{}")
        if (
            _dkt_direct.get("vcs_info", {}).get("commit_id") != DKT_PYKT_REVISION
            or "github.com/pykt-team/pykt-toolkit"
            not in _dkt_direct.get("url", "").rstrip("/").lower()
        ):
            raise RuntimeError("Installed pykt-toolkit is not the pinned VCS revision.")
    _dkt_pykt_commit = DKT_PYKT_REVISION
    from pykt.datasets.data_loader import KTDataset
    from pykt.models.dkt import DKT
    from pykt.models.evaluate_model import evaluate
    from pykt.models.train_model import model_forward, train_model

    dkt_cfg = {
        "implementation": "pykt",
        "upstream_revision": DKT_PYKT_REVISION,
        "dataset": dkt_dataset,
        "sample_fraction": 1.0,
        "split_seed": 42,
        "split_ratios": [0.70, 0.15, 0.15],
        "min_interactions": 3,
        "seq_len": 100,
        "batch_size": 128,
        "emb_size": 64,
        "dropout": 0.2,
        "emb_type": "qid",
        "learning_rate": 0.001,
        "weight_decay": 1e-5,
        "max_epochs": 25,
        "patience": 10,
        "seeds": [42, 123, 2026],
    }

    dkt_workspace_base = Path(_os.environ.get("KT_WORKSPACE", "")).expanduser() if _os.environ.get("KT_WORKSPACE") else (
        Path("/content") if Path("/content").is_dir() and not Path("/marimo").is_dir()
        else Path("/marimo") if Path("/marimo").is_dir()
        else Path.home() / "kt-workspace"
    )
    dkt_root = dkt_workspace_base / f"kt_pykt_dkt/{dkt_cfg['dataset']}"
    dkt_data_dir = dkt_root / "data"
    dkt_output_dir = dkt_root / "outputs"
    dkt_checkpoint_dir = dkt_output_dir / "checkpoints"

    for _dkt_dir in [dkt_data_dir, dkt_output_dir, dkt_checkpoint_dir]:
        _dkt_dir.mkdir(parents=True, exist_ok=True)

    dkt_requires_gpu = any((dkt_run_training, dkt_run_evaluation, dkt_run_analysis, dkt_run_report, dkt_run_smoke_test))
    if dkt_requires_gpu and not torch.cuda.is_available():
        raise RuntimeError("DKT execution flags require a CUDA GPU; leave them False to inspect the notebook without one")
    dkt_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(dkt_cfg["split_seed"])
    numpy.random.seed(dkt_cfg["split_seed"])
    random.seed(dkt_cfg["split_seed"])
    torch.cuda.manual_seed_all(dkt_cfg["split_seed"])

    print("===== DKT ENVIRONMENT =====")
    print(
        "pykt-toolkit:",
        _dkt_pykt_dist.version if _dkt_pykt_dist is not None else "verified checkout",
        "revision:",
        _dkt_pykt_commit,
    )
    print("PyTorch:", torch.__version__)
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "not selected")
    print("Dataset:", dkt_cfg["dataset"], "Seeds:", dkt_cfg["seeds"])
    print("Output:", dkt_output_dir)
    print("Native early stopping patience:", dkt_cfg["patience"], "epochs:", dkt_cfg["max_epochs"])
    print("Setup completed!")
    return (
        DKT,
        DKT_ASSIST2017_CSV_SHA256,
        DKT_ASSIST2017_GZ_SHA256,
        DKT_PYKT_REVISION,
        DataLoader,
        KTDataset,
        Path,
        brier_score_loss,
        dkt_cfg,
        dkt_checkpoint_dir,
        dkt_data_dir,
        dkt_device,
        dkt_output_dir,
        dkt_root,
        dkt_workspace_base,
        evaluate,
        hashlib,
        json,
        log_loss,
        matplotlib,
        model_forward,
        numpy,
        pandas,
        random,
        sys,
        time,
        torch,
        train_model,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Tải dữ liệu

    Tải ASSISTments 2009 và ASSISTments 2017 từ nguồn tương ứng, dùng lại tệp hợp lệ khi có sẵn và hiển thị thông tin dữ liệu mà không huấn luyện. ASSISTments 2017 là bản sao gzip byte-for-byte của CSV từ [ASSISTments 2017 Data Mining Competition](https://sites.google.com/site/assistmentsdata/datasets/2017-assistments-data-mining-competition), được lưu trong W&B dataset artifact.
    """)
    return


@app.cell
def _(
    DKT_ASSIST2017_CSV_SHA256,
    DKT_ASSIST2017_GZ_SHA256,
    Path,
    dkt_cfg,
    dkt_data_dir,
    dkt_run_data_pipeline,
    pandas,
    sys,
):
    def dkt_download_dataset(data_dir):
        import gzip
        import os
        import shutil

        if dkt_cfg["dataset"] == "assist2009":
            dataset_path = data_dir / "skill_builder_data_corrected_collapsed.csv"
            if dataset_path.exists() and dataset_path.stat().st_size > 1_000_000:
                print("Using existing ASSISTments dataset")
                return dataset_path
            if dataset_path.exists():
                dataset_path.unlink()
            import importlib.util
            import subprocess
            if importlib.util.find_spec("gdown") is None:
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gdown"])
            import gdown
            result = gdown.download(id="1NNXHFRxcArrU0ZJSb9BIL56vmUt5FhlE", output=str(dataset_path), quiet=False)
            if result is None or not dataset_path.exists() or dataset_path.stat().st_size < 1_000_000:
                raise RuntimeError("ASSISTments download failed")
            return dataset_path

        if dkt_cfg["dataset"] != "assist2017":
            raise ValueError(f"Unsupported dataset: {dkt_cfg['dataset']}")
        import hashlib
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
        digest = hashlib.sha256(gz_path.read_bytes()).hexdigest()
        if digest != DKT_ASSIST2017_GZ_SHA256:
            raise RuntimeError(f"ASSISTments 2017 gzip SHA256 mismatch: {digest}")
        csv_digest = hashlib.sha256()
        with gzip.open(gz_path, "rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                csv_digest.update(chunk)
        if csv_digest.hexdigest() != DKT_ASSIST2017_CSV_SHA256:
            raise RuntimeError(f"ASSISTments 2017 CSV SHA256 mismatch: {csv_digest.hexdigest()}")
        return gz_path

    if dkt_run_data_pipeline:
        dkt_raw_path = dkt_download_dataset(dkt_data_dir)
        dkt_raw_preview = pandas.read_csv(
            dkt_raw_path,
            nrows=10,
            low_memory=False,
            compression="gzip" if dkt_cfg["dataset"] == "assist2017" else None,
        )
        print("\n===== DATASET INFORMATION =====")
        print("Path:", dkt_raw_path)
        print("File size (MB):", round(dkt_raw_path.stat().st_size / 1024**2, 2))
        print("\nColumns:")
        print(dkt_raw_preview.columns.tolist())
        print("\nDataset download completed!")
    return (dkt_raw_path,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Tiền xử lý và chia dữ liệu

    Làm sạch tương tác, khử bản ghi trùng, mã hóa khái niệm, lọc và lấy mẫu sinh viên, sau đó tạo các tập train/validation/test theo sinh viên; ASSISTments 2009 và ASSISTments 2017 đều xuất Q-matrix và đồ thị khái niệm chỉ từ train.
    """)
    return


@app.cell
def _(
    DKT_PYKT_REVISION,
    dkt_cfg,
    dkt_data_dir,
    dkt_output_dir,
    dkt_raw_path,
    dkt_root,
    dkt_run_data_pipeline,
    hashlib,
    json,
    numpy,
    pandas,
):
    def dkt_prepare_assist2009(raw_path, cfg, data_dir):
        from collections import Counter
        from itertools import combinations

        # 1. LOAD RAW DATA

        columns = [
            "user_id",
            "problem_id",
            "skill_id",
            "correct",
            "order_id",
        ]

        df = pandas.read_csv(
            raw_path,
            usecols=columns,
            dtype={
                "user_id": "string",
                "problem_id": "string",
                "skill_id": "string",
            },
            encoding="cp1252",
            low_memory=False,
        )

        original_count = len(df)

        df["raw_position"] = numpy.arange(len(df))

        # 2. CLEAN DATA

        df = df.dropna(subset=columns).copy()

        df["correct"] = pandas.to_numeric(
            df["correct"], errors="coerce"
        )

        df["order_id"] = pandas.to_numeric(
            df["order_id"], errors="coerce"
        )

        df = df[
            df["correct"].isin([0, 1])
            & df["order_id"].notna()
        ].copy()

        for col in ["user_id", "problem_id", "skill_id"]:
            df[col] = df[col].str.strip()

        df = df[
            ~df["skill_id"].str.lower().isin(
                ["", "nan", "none", "null", "na"]
            )
        ].copy()

        df = df[
            (df["user_id"].str.len() > 0)
            & (df["problem_id"].str.len() > 0)
        ].copy()

        # Remove duplicate interaction records
        df = df.drop_duplicates(
            subset=["user_id", "order_id", "problem_id"],
            keep="first",
        )

        # Stable chronological ordering
        df = df.sort_values(
            ["user_id", "order_id", "raw_position"],
            kind="stable",
        ).reset_index(drop=True)

        # 3. FILTER STUDENTS

        counts = df.groupby("user_id").size()

        eligible_users = counts[
            counts >= cfg["min_interactions"]
        ].index

        df = df[
            df["user_id"].isin(eligible_users)
        ].copy()

        # 4. SAMPLE STUDENTS

        rng = numpy.random.default_rng(
            cfg["split_seed"]
        )

        users = numpy.asarray(
            sorted(df["user_id"].unique())
        )

        n_sample = max(
            3,
            round(len(users) * cfg["sample_fraction"])
        )
        n_sample = min(n_sample, len(users))

        selected_users = rng.permutation(users)[:n_sample]

        # 5. STUDENT-LEVEL SPLIT

        train_ratio, valid_ratio, _ = cfg["split_ratios"]

        n_train = int(n_sample * train_ratio)
        n_valid = int(n_sample * valid_ratio)

        split_map = {}

        for user in selected_users[:n_train]:
            split_map[str(user)] = "train"

        for user in selected_users[n_train:n_train + n_valid]:
            split_map[str(user)] = "valid"

        for user in selected_users[n_train + n_valid:]:
            split_map[str(user)] = "test"

        df = df[
            df["user_id"].isin(selected_users)
        ].copy()

        df["split"] = df["user_id"].map(split_map)

        # 6. PROCESS MULTI-SKILL

        def parse_skills(value):
            return list(dict.fromkeys(
                token.strip()
                for token in str(value).split("_")
                if token.strip()
            ))

        df["skill_tokens"] = df["skill_id"].map(parse_skills)
        df = df[df["skill_tokens"].str.len() > 0].copy()

        # DKT baseline: use first concept
        df["concept_id"] = df["skill_tokens"].map(
            lambda tokens: tokens[0]
        )

        # Full vocabulary, using concept IDs only,
        # not correctness labels.
        all_skills = sorted({
            skill
            for tokens in df["skill_tokens"]
            for skill in tokens
        })

        skill_map = {
            skill: index
            for index, skill in enumerate(all_skills)
        }

        df["skill_idx"] = df["concept_id"].map(
            skill_map
        ).astype("int64")

        df["correct"] = df["correct"].astype("int64")
        df["order_id"] = df["order_id"].astype("int64")

        df["event_pos"] = df.groupby(
            "user_id", sort=False
        ).cumcount()

        # 7. SAVE PROCESSED EVENTS

        output_columns = [
            "user_id",
            "problem_id",
            "order_id",
            "event_pos",
            "skill_id",
            "concept_id",
            "skill_idx",
            "correct",
            "split",
        ]

        events = df[output_columns].copy()

        events.to_csv(
            data_dir / "events_with_split.csv",
            index=False,
        )

        # 8. SAVE SPLIT & VOCABULARY

        (data_dir / "student_split.json").write_text(
            json.dumps(split_map, indent=2),
            encoding="utf-8",
        )

        (data_dir / "concept_to_idx.json").write_text(
            json.dumps(skill_map, indent=2),
            encoding="utf-8",
        )

        # 9. TRAIN-ONLY QUESTION-CONCEPT MATRIX

        train_df = df[df["split"] == "train"]

        q_records = []

        for row in train_df[
            ["problem_id", "skill_tokens"]
        ].itertuples(index=False):

            for skill in row.skill_tokens:
                q_records.append({
                    "problem_id": row.problem_id,
                    "concept_id": skill,
                    "skill_idx": skill_map[skill],
                })

        q_matrix = pandas.DataFrame(
            q_records,
            columns=["problem_id", "concept_id", "skill_idx"],
        ).drop_duplicates()

        q_matrix.to_csv(
            data_dir / "train_q_edges.csv",
            index=False,
        )

        # 10. TRAIN-ONLY CONCEPT GRAPH

        edge_counts = Counter()

        for _, group in q_matrix.groupby("problem_id"):
            concepts = sorted(
                group["skill_idx"].unique().tolist()
            )

            for src, dst in combinations(concepts, 2):
                edge_counts[(src, dst)] += 1

        graph_records = []

        for (src, dst), weight in edge_counts.items():
            graph_records.extend([
                {
                    "src_skill_idx": src,
                    "dst_skill_idx": dst,
                    "weight": weight,
                },
                {
                    "src_skill_idx": dst,
                    "dst_skill_idx": src,
                    "weight": weight,
                },
            ])

        graph_edges = pandas.DataFrame(
            graph_records,
            columns=[
                "src_skill_idx",
                "dst_skill_idx",
                "weight",
            ],
        )

        graph_edges.to_csv(
            data_dir / "train_concept_edges.csv",
            index=False,
        )

        # 11. REPORT

        print("\n===== PREPROCESSING RESULTS =====")
        print("Original interactions:", original_count)
        print("Cleaned/sample interactions:", len(events))
        print("Students:", events["user_id"].nunique())
        print("Concepts:", len(skill_map))
        print("Questions:", events["problem_id"].nunique())

        print("\n===== SPLIT STATISTICS =====")
        print(
            events.groupby("split").agg(
                students=("user_id", "nunique"),
                interactions=("correct", "size"),
                correct_rate=("correct", "mean"),
            ).to_string()
        )

        print("\n===== GRAPH PREPARATION =====")
        print("Train Q-matrix edges:", len(q_matrix))
        print("Train concept edges:", len(graph_edges))

        print("\nSaved to:", data_dir)
        print("Preprocessing completed!")

        return events, skill_map
    def dkt_prepare_assist2017(raw_path, cfg, data_dir):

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
        for col in ["studentId", "skill", "problemId"]:
            raw[col] = raw[col].str.strip()
        raw = raw[
            (raw["studentId"].str.len() > 0)
            & (raw["skill"].str.len() > 0)
            & (raw["problemId"].str.len() > 0)
        ].copy()
        raw = raw.sort_values(["studentId", "startTime", "raw_position"], kind="stable")
        canonical = pandas.DataFrame({
            "user_id": raw["studentId"],
            "problem_id": raw["problemId"],
            "skill_id": raw["skill"],
            "correct": raw["correct"],
            "order_id": raw["startTime"].astype("int64"),
        })
        canonical_path = data_dir / "_assist2017_canonical.csv"
        canonical.to_csv(canonical_path, index=False)
        try:
            return dkt_prepare_assist2009(canonical_path, cfg, data_dir)
        finally:
            canonical_path.unlink(missing_ok=True)



    if dkt_run_data_pipeline:

        if dkt_cfg["dataset"] == "assist2009":
            dkt_events, dkt_skill_map = dkt_prepare_assist2009(dkt_raw_path, dkt_cfg, dkt_data_dir)
        elif dkt_cfg["dataset"] == "assist2017":
            dkt_events, dkt_skill_map = dkt_prepare_assist2017(dkt_raw_path, dkt_cfg, dkt_data_dir)
        else:
            raise ValueError(f"Unsupported dataset: {dkt_cfg['dataset']}")
        dkt_split_users = sorted(dkt_events["user_id"].astype(str).unique())
        dkt_split_map = {user: str(dkt_events.loc[dkt_events["user_id"].astype(str) == user, "split"].iloc[0]) for user in dkt_split_users}
        dkt_split_digest = hashlib.sha256("\n".join(f"{u}:{dkt_split_map[u]}" for u in dkt_split_users).encode()).hexdigest()
        (dkt_data_dir / "split_hash.txt").write_text(dkt_split_digest + "\n", encoding="utf-8")
        print("ASSIST split hash:", dkt_split_digest)


        dkt_n_skills = len(dkt_skill_map)


        # Manifest shared with GKT using the exact cEAS canonicalization contract.
        _dkt_manifest_events = dkt_events[
            ["user_id", "event_pos", "skill_idx", "correct", "split"]
        ].copy()

        _dkt_manifest_events["user_id"] = _dkt_manifest_events["user_id"].astype("string").str.strip()

        _dkt_manifest_events["split"] = _dkt_manifest_events["split"].astype("string")

        for _dkt_manifest_column in ["event_pos", "skill_idx", "correct"]:
            _dkt_manifest_events[_dkt_manifest_column] = _dkt_manifest_events[_dkt_manifest_column].astype("int64")

        _dkt_manifest_events = _dkt_manifest_events.sort_values(
            ["user_id", "event_pos"],
            kind="stable"
        ).reset_index(drop=True)

        _dkt_manifest_csv = _dkt_manifest_events.to_csv(
            index=False, lineterminator="\n"
        )

        _dkt_manifest_events_hash = hashlib.sha256(
            _dkt_manifest_csv.encode("utf-8")
        ).hexdigest()

        _dkt_manifest_mapping = json.dumps(
            {str(k): int(v) for k, v in dkt_skill_map.items()},
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":")
        )

        _dkt_manifest_mapping_hash = hashlib.sha256(
            _dkt_manifest_mapping.encode("utf-8")
        ).hexdigest()

        _dkt_manifest = {
            "dataset": dkt_cfg["dataset"],
            "implementation": "pykt",
            "upstream_revision": DKT_PYKT_REVISION,
            "events_hash": _dkt_manifest_events_hash,
            "mapping_hash": _dkt_manifest_mapping_hash,
        }

        (dkt_output_dir / "dkt_dataset_manifest.json").write_text(
            json.dumps(_dkt_manifest, sort_keys=True, indent=2),
            encoding="utf-8"
        )
        (dkt_root / "config.json").write_text(
            json.dumps({**dkt_cfg, "model": "DKT", "dataset_manifest": _dkt_manifest}, indent=2),
            encoding="utf-8"
        )

        print("DKT manifest:", dkt_output_dir / "dkt_dataset_manifest.json")

        print("\nNumber of DKT skills:", dkt_n_skills)
    return dkt_events, dkt_n_skills, dkt_skill_map


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Tạo chuỗi và DataLoader

    Export các sự kiện đã chia theo sinh viên thành CSV chuẩn pyKT (`fold, questions, concepts, responses, selectmasks`) và giữ provenance trong cùng file; `KTDataset` tạo masking/shifting native, còn `DataLoader` dùng `num_workers=0` cho CUDA.
    """)
    return


@app.cell
def _(
    DataLoader,
    KTDataset,
    Path,
    dkt_cfg,
    dkt_data_dir,
    dkt_events,
    dkt_run_data_pipeline,
    json,
    pandas,
):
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
        rows = []
        expected_target_count = 0
        target_count = 0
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

    if dkt_run_data_pipeline:
        dkt_pykt_sequence_path = dkt_data_dir / "pykt_sequences.csv"
        dkt_sequence_manifest = export_pykt_sequences(
            dkt_events, dkt_cfg["seq_len"], dkt_pykt_sequence_path
        )
        _dkt_cache_paths = list(dkt_data_dir.glob(f"{dkt_pykt_sequence_path.name}*.pkl"))
        for _dkt_cache_path in _dkt_cache_paths:
            _dkt_cache_path.unlink()
        print("Removed pyKT cache pickles:", len(_dkt_cache_paths))
        dkt_train_dataset = KTDataset(str(dkt_pykt_sequence_path), ["questions", "concepts"], {0})
        dkt_valid_dataset = KTDataset(str(dkt_pykt_sequence_path), ["questions", "concepts"], {1})
        dkt_test_dataset = KTDataset(str(dkt_pykt_sequence_path), ["questions", "concepts"], {2})
        dkt_train_loader = DataLoader(dkt_train_dataset, batch_size=dkt_cfg["batch_size"], shuffle=True, num_workers=0)
        dkt_valid_loader = DataLoader(dkt_valid_dataset, batch_size=dkt_cfg["batch_size"], shuffle=False, num_workers=0)
        dkt_test_loader = DataLoader(dkt_test_dataset, batch_size=dkt_cfg["batch_size"], shuffle=False, num_workers=0)
        print("pyKT CSV:", dkt_pykt_sequence_path)
        print("Native KTDataset sequence rows:", len(dkt_sequence_manifest))
        print("Train/valid/test sequence rows:", len(dkt_train_dataset), len(dkt_valid_dataset), len(dkt_test_dataset))
        print("Chunk width:", dkt_cfg["seq_len"] + 1, "events; each chunk predicts up to", dkt_cfg["seq_len"], "next events")
    return (
        dkt_pykt_sequence_path,
        dkt_test_loader,
        dkt_train_loader,
        dkt_valid_loader,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Mô hình DKT và kiểm tra GPU

    Gọi trực tiếp pyKT `DKT` (LSTM) và `model_forward`; smoke test trên một batch dữ liệu thật xác nhận loss cùng gradient hữu hạn khi bật cờ riêng.
    """)
    return


@app.cell
def _(
    DKT,
    brier_score_loss,
    dkt_cfg,
    dkt_device,
    dkt_n_skills,
    dkt_pykt_sequence_path,
    dkt_run_data_pipeline,
    dkt_run_smoke_test,
    dkt_train_loader,
    evaluate,
    json,
    log_loss,
    model_forward,
    numpy,
    pandas,
    torch,
):
    def dkt_collect_metrics(model, loader, fold, collect_predictions=False):
        auc, accuracy = evaluate(model, loader, "dkt")
        sequence_rows = pandas.read_csv(dkt_pykt_sequence_path)
        sequence_rows = sequence_rows.loc[sequence_rows["fold"] == fold].reset_index(drop=True)
        labels, probabilities, prediction_records = [], [], []
        row_offset = 0
        model.eval()
        with torch.inference_mode():
            for data in loader:
                c = data["cseqs"].to(dkt_device).long()
                r = data["rseqs"].to(dkt_device).long()
                cshft = data["shft_cseqs"].to(dkt_device).long()
                rshft = data["shft_rseqs"].to(dkt_device)
                sm = data["smasks"].to(dkt_device)
                y = model(c, r)
                selected = (y * torch.nn.functional.one_hot(cshft, model.num_c)).sum(-1)
                batch_labels = torch.masked_select(rshft, sm).cpu().numpy().astype(int)
                batch_probabilities = torch.masked_select(selected, sm).cpu().numpy()
                labels.extend(batch_labels.tolist())
                probabilities.extend(batch_probabilities.tolist())
                if collect_predictions:
                    for row_index in range(len(c)):
                        meta = sequence_rows.iloc[row_offset + row_index]
                        positions = json.loads(meta["event_positions"])[1:]
                        problem_ids = json.loads(meta["problem_ids"])[1:]
                        concept_ids = json.loads(meta["concept_ids"])[1:]
                        selected_positions = sm[row_index].cpu().numpy()
                        count = int(selected_positions.sum())
                        if not (len(positions) == len(problem_ids) == len(concept_ids) == count):
                            raise RuntimeError("pyKT predictions no longer align with exported event metadata")
                        row_concepts = cshft[row_index].cpu().numpy()[selected_positions]
                        row_labels = rshft[row_index].cpu().numpy()[selected_positions].astype(int)
                        row_probabilities = selected[row_index].cpu().numpy()[selected_positions]
                        prediction_records.extend({
                            "user_id": str(meta["student_id"]),
                            "event_pos": int(positions[index]),
                            "problem_id": problem_ids[index],
                            "concept_id": concept_ids[index],
                            "skill_idx": int(row_concepts[index]),
                            "correct": int(row_labels[index]),
                            "prob_correct": float(row_probabilities[index]),
                        } for index in range(count))
                row_offset += len(c)
        if row_offset != len(sequence_rows) or not labels:
            raise RuntimeError("pyKT evaluation rows do not match the canonical sequence CSV")
        y_true = numpy.asarray(labels, dtype=numpy.int64)
        y_prob = numpy.clip(numpy.asarray(probabilities, dtype=numpy.float64), 1e-7, 1 - 1e-7)
        metrics = {
            "auc": float(auc),
            "accuracy": float(accuracy),
            "bce": float(log_loss(y_true, y_prob, labels=[0, 1])),
            "brier": float(brier_score_loss(y_true, y_prob)),
            "n_targets": len(y_true),
        }
        predictions = None
        if collect_predictions:
            predictions = pandas.DataFrame(prediction_records)
            predictions["predicted"] = (predictions["prob_correct"] >= 0.5).astype(int)
            predictions["prediction_correct"] = predictions["predicted"] == predictions["correct"]
        return metrics, predictions

    def dkt_test_model():
        model = DKT(num_c=dkt_n_skills, emb_size=dkt_cfg["emb_size"], dropout=dkt_cfg["dropout"], emb_type=dkt_cfg["emb_type"]).to(dkt_device)
        data = next(iter(dkt_train_loader))
        model.train()
        loss = model_forward(model, data)
        loss.backward()
        gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        assert torch.isfinite(loss).item()
        assert gradients and all(torch.isfinite(gradient).all().item() for gradient in gradients)
        print("Native pyKT DKT smoke test:", tuple(data["cseqs"].shape), "loss:", float(loss.detach()))
        print("Finite gradient tensors:", len(gradients), "LSTM:", isinstance(model.lstm_layer, torch.nn.LSTM))

    if dkt_run_smoke_test:
        if not dkt_run_data_pipeline:
            raise RuntimeError("Real-data DKT smoke test requires dkt_run_data_pipeline=True")
        dkt_test_model()
    return (dkt_collect_metrics,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Huấn luyện

    Khi `dkt_run_training` được bật, pyKT `train_model` huấn luyện tối đa 25 epoch cho ba seed 42, 123 và 2026, lưu checkpoint `qid_model.ckpt`; early stopping upstream được giữ nguyên ở patience 10.
    """)
    return


@app.cell
def _(
    DKT,
    DKT_PYKT_REVISION,
    dkt_cfg,
    dkt_checkpoint_dir,
    dkt_device,
    dkt_n_skills,
    dkt_output_dir,
    dkt_root,
    dkt_run_data_pipeline,
    dkt_run_training,
    dkt_train_loader,
    dkt_valid_loader,
    json,
    numpy,
    pandas,
    random,
    time,
    torch,
    train_model,
):
    def dkt_set_training_seed(seed):
        random.seed(seed)
        numpy.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    def dkt_train_one_seed(seed):
        dkt_set_training_seed(seed)
        model = DKT(num_c=dkt_n_skills, emb_size=dkt_cfg["emb_size"], dropout=dkt_cfg["dropout"], emb_type=dkt_cfg["emb_type"]).to(dkt_device)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=dkt_cfg["learning_rate"],
            weight_decay=dkt_cfg["weight_decay"],
        )
        seed_checkpoint_dir = dkt_checkpoint_dir / f"dkt_seed_{seed}"
        seed_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = seed_checkpoint_dir / "qid_model.ckpt"
        start_time = time.time()
        result = train_model(
            model,
            dkt_train_loader,
            dkt_valid_loader,
            dkt_cfg["max_epochs"],
            optimizer,
            str(seed_checkpoint_dir),
            save_model=True,
        )
        valid_auc, valid_accuracy, best_epoch = float(result[4]), float(result[5]), int(result[6])
        if best_epoch < 1 or not checkpoint_path.is_file():
            raise RuntimeError("Upstream train_model did not save a best DKT checkpoint")
        dataset_manifest = json.loads((dkt_output_dir / "dkt_dataset_manifest.json").read_text(encoding="utf-8"))
        saved_config = {**dkt_cfg, "seed": seed, "num_c": dkt_n_skills}
        checkpoint_metadata = {
            **saved_config,
            "model": "DKT",
            "events_hash": dataset_manifest["events_hash"],
            "mapping_hash": dataset_manifest["mapping_hash"],
            "best_epoch": best_epoch,
            "best_valid_auc": valid_auc,
            "best_valid_accuracy": valid_accuracy,
        }
        (seed_checkpoint_dir / "metadata.json").write_text(
            json.dumps(checkpoint_metadata, indent=2), encoding="utf-8"
        )
        summary = {
            "model": "DKT",
            "implementation": "pykt",
            "upstream_revision": DKT_PYKT_REVISION,
            "dataset": dkt_cfg["dataset"],
            "events_hash": dataset_manifest["events_hash"],
            "mapping_hash": dataset_manifest["mapping_hash"],
            "seed": seed,
            "best_epoch": best_epoch,
            "best_valid_auc": valid_auc,
            "best_valid_accuracy": valid_accuracy,
            "training_seconds": time.time() - start_time,
            "checkpoint": str(checkpoint_path),
        }
        return summary

    def dkt_train_all_seeds():
        summaries = []
        for seed in dkt_cfg["seeds"]:
            summary = dkt_train_one_seed(seed)
            summaries.append(summary)
            pandas.DataFrame(summaries).to_csv(
                dkt_output_dir / "dkt_train_summary.csv", index=False
            )
            dataset_manifest = json.loads((dkt_output_dir / "dkt_dataset_manifest.json").read_text(encoding="utf-8"))
            (dkt_root / "config.json").write_text(
                json.dumps({**dkt_cfg, "model": "DKT", "dataset_manifest": dataset_manifest}, indent=2), encoding="utf-8"
            )
        return pandas.DataFrame(summaries)

    if dkt_run_training:
        if not dkt_run_data_pipeline:
            raise RuntimeError("Training requires dkt_run_data_pipeline=True to create the canonical pyKT dataset")
        dkt_training_summary = dkt_train_all_seeds()
        print("===== NATIVE pyKT TRAINING SUMMARY =====")
        print(dkt_training_summary.to_string(index=False))
        print("Native early stopping patience: 10")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Đánh giá trên tập test

    Đánh giá test bằng checkpoint đã huấn luyện, xuất AUC, accuracy, BCE, Brier và dự đoán khi `dkt_run_evaluation` được bật.
    """)
    return


@app.cell
def _(
    DKT,
    DKT_PYKT_REVISION,
    dkt_cfg,
    dkt_checkpoint_dir,
    dkt_collect_metrics,
    dkt_device,
    dkt_n_skills,
    dkt_output_dir,
    dkt_run_data_pipeline,
    dkt_run_evaluation,
    dkt_test_loader,
    json,
    matplotlib,
    pandas,
    torch,
):
    def dkt_seed_checkpoint_path(seed):
        return dkt_checkpoint_dir / f"dkt_seed_{seed}" / "qid_model.ckpt"

    def dkt_load_seed_model(seed):
        seed_dir = dkt_checkpoint_dir / f"dkt_seed_{seed}"
        checkpoint_path = dkt_seed_checkpoint_path(seed)
        metadata_path = seed_dir / "metadata.json"
        if not checkpoint_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(f"Missing pyKT best checkpoint or provenance metadata for seed {seed}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        dataset_manifest = json.loads((dkt_output_dir / "dkt_dataset_manifest.json").read_text(encoding="utf-8"))
        if (
            metadata.get("implementation") != "pykt"
            or metadata.get("upstream_revision") != DKT_PYKT_REVISION
            or metadata.get("model") != "DKT"
            or metadata.get("dataset") != dkt_cfg["dataset"]
            or int(metadata.get("seed", -1)) != int(seed)
            or int(metadata.get("num_c", -1)) != dkt_n_skills
            or metadata.get("events_hash") != dataset_manifest.get("events_hash")
            or metadata.get("mapping_hash") != dataset_manifest.get("mapping_hash")
        ):
            raise RuntimeError(f"Checkpoint provenance mismatch; refusing legacy/incompatible seed {seed}")
        model = DKT(num_c=dkt_n_skills, emb_size=dkt_cfg["emb_size"], dropout=dkt_cfg["dropout"], emb_type=dkt_cfg["emb_type"]).to(dkt_device)
        model.load_state_dict(torch.load(checkpoint_path, map_location=dkt_device, weights_only=True))
        model.eval()
        return model, metadata

    def dkt_run_final_evaluation():
        summary_path = dkt_output_dir / "dkt_train_summary.csv"
        if not summary_path.is_file():
            raise FileNotFoundError("Train all three seeds first or load a compatible pyKT artifact")
        train_summary = pandas.read_csv(summary_path)
        available_seeds = set(train_summary["seed"].astype(int))
        expected_seeds = [int(seed) for seed in dkt_cfg["seeds"]]
        missing_seeds = set(expected_seeds) - available_seeds
        if missing_seeds:
            raise RuntimeError(f"Missing trained seeds: {sorted(missing_seeds)}")
        best_seed = int(train_summary.sort_values("best_valid_auc", ascending=False).iloc[0]["seed"])
        test_results, best_predictions = [], None
        for seed in expected_seeds:
            model, metadata = dkt_load_seed_model(seed)
            metrics, predictions = dkt_collect_metrics(
                model, dkt_test_loader, fold=2, collect_predictions=(seed == best_seed)
            )
            test_results.append({
                "model": "DKT",
                "implementation": "pykt",
                "upstream_revision": DKT_PYKT_REVISION,
                "dataset": dkt_cfg["dataset"],
                "events_hash": metadata["events_hash"],
                "mapping_hash": metadata["mapping_hash"],
                "seed": seed,
                "best_epoch": metadata["best_epoch"],
                **metrics,
            })
            if seed == best_seed:
                best_predictions = predictions
            print(f"Seed {seed}: AUC={metrics['auc']:.5f} | ACC={metrics['accuracy']:.5f} | BCE={metrics['bce']:.5f} | Brier={metrics['brier']:.5f}")

        results_df = pandas.DataFrame(test_results)
        metric_names = ["auc", "accuracy", "bce", "brier"]
        summary_df = pandas.DataFrame({
            "metric": metric_names,
            "mean": [results_df[name].mean() for name in metric_names],
            "std": [results_df[name].std(ddof=1) for name in metric_names],
        })
        summary_df["mean_std"] = summary_df.apply(lambda row: f"{row['mean']:.5f} ± {row['std']:.5f}", axis=1)
        results_df.to_csv(dkt_output_dir / "dkt_test_scores.csv", index=False)
        summary_df.to_csv(dkt_output_dir / "dkt_test_mean_std.csv", index=False)
        best_predictions["seed"] = best_seed
        best_predictions.to_csv(dkt_output_dir / "dkt_test_predictions.csv", index=False)
        fig, ax = matplotlib.pyplot.subplots(figsize=(8, 4))
        ax.plot(results_df["seed"].astype(str), results_df["auc"], marker="o", label="Test AUC")
        ax.plot(results_df["seed"].astype(str), results_df["accuracy"], marker="o", label="Test accuracy")
        ax.set_title("pyKT DKT — test metrics by seed")
        ax.set_xlabel("Seed")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(dkt_output_dir / "dkt_test_metrics_by_seed.png", dpi=160, bbox_inches="tight")
        matplotlib.pyplot.show()
        matplotlib.pyplot.close(fig)
        print("Best validation seed:", best_seed, "| predictions:", len(best_predictions), "| output:", dkt_output_dir)
        return results_df, summary_df, best_predictions, best_seed

    if dkt_run_evaluation:
        if not dkt_run_data_pipeline:
            raise RuntimeError("Evaluation requires rebuilding the canonical pyKT dataset from public data")
        dkt_eval_scores, dkt_eval_summary, dkt_eval_predictions, dkt_eval_best_seed = dkt_run_final_evaluation()
    return dkt_eval_best_seed, dkt_eval_predictions, dkt_load_seed_model


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Giải thích dự đoán

    Khi `dkt_run_analysis` được bật, chọn các trường hợp đúng/sai để phân tích độ nhạy bằng cách lật đáp án lịch sử; kết quả mô tả ảnh hưởng dự đoán, không khẳng định quan hệ nhân quả.
    """)
    return


@app.cell
def _(
    dkt_cfg,
    dkt_device,
    dkt_eval_best_seed,
    dkt_eval_predictions,
    dkt_events,
    dkt_load_seed_model,
    dkt_output_dir,
    dkt_run_analysis,
    matplotlib,
    numpy,
    pandas,
    torch,
):
    def dkt_case_load_model(seed):
        return dkt_load_seed_model(seed)[0]


    # 2. SELECT 5 CORRECT + 5 WRONG CASES

    def dkt_case_select(predictions, n_per_group=5):

        df = predictions.copy()

        df["prediction_correct"] = (
            df["predicted"].astype(int)
            == df["correct"].astype(int)
        )

        df["confidence"] = (
            df["prob_correct"] - 0.5
        ).abs()

        selected = []

        for outcome in [True, False]:

            candidates = df[
                df["prediction_correct"] == outcome
            ].sort_values(
                "confidence", ascending=False
            )

            if len(candidates) < n_per_group:
                raise ValueError(
                    f"Not enough cases: outcome={outcome}"
                )

            # Prefer different students
            unique_students = candidates.drop_duplicates(
                subset=["user_id"]
            ).head(n_per_group)

            if len(unique_students) < n_per_group:

                remaining = candidates.loc[
                    ~candidates.index.isin(
                        unique_students.index
                    )
                ].head(
                    n_per_group - len(unique_students)
                )

                unique_students = pandas.concat([
                    unique_students, remaining
                ])

            selected.append(unique_students)

        return pandas.concat(
            selected,
            ignore_index=True
        )


    # 3. PREDICT FROM HISTORICAL INTERACTIONS

    def dkt_case_predict(model, skills, answers, target_skill):
        if len(skills) == 0 or len(skills) != len(answers):
            raise ValueError("A nonempty aligned history is required")
        q = torch.as_tensor(skills, dtype=torch.long, device=dkt_device).unsqueeze(0)
        r = torch.as_tensor(answers, dtype=torch.long, device=dkt_device).unsqueeze(0)
        with torch.inference_mode():
            probabilities = model(q, r)
            probability = probabilities[0, -1, int(target_skill)].item()
        return float(probability)


    # 4. EXPLAIN CASES VIA ANSWER FLIPPING

    def dkt_case_analyze(model, selected_cases, events, seq_len):

        test_events = events[
            events["split"] == "test"
        ].sort_values(
            ["user_id", "event_pos"]
        )

        user_sequences = {
            str(uid): group.reset_index(drop=True)
            for uid, group in test_events.groupby(
                "user_id", sort=False
            )
        }

        case_records = []
        influence_records = []

        for case_id, row in enumerate(
            selected_cases.itertuples(index=False),
            start=1
        ):

            uid = str(row.user_id)
            target_pos = int(row.event_pos)
            target_skill = int(row.skill_idx)

            user_history = user_sequences[uid]

            if target_pos < 1:
                raise ValueError(
                    f"Invalid target position: {target_pos}"
                )

            # The native LSTM state resets at the start of each exported chunk.

            chunk_start = (
                (target_pos - 1) // seq_len
            ) * seq_len

            history = user_history.iloc[
                chunk_start:target_pos
            ].copy()

            target_event = user_history.iloc[target_pos]

            if int(target_event["skill_idx"]) != target_skill:
                raise ValueError(
                    f"Target mismatch: user={uid}, pos={target_pos}"
                )

            history_skills = history[
                "skill_idx"
            ].to_numpy(dtype=numpy.int64)

            history_answers = history[
                "correct"
            ].to_numpy(dtype=numpy.int64)

            # Original prediction
            original_prob = dkt_case_predict(
                model, history_skills, history_answers, target_skill
            )

            # Verify reconstructed prediction
            if abs(original_prob - float(row.prob_correct)) > 1e-3:
                raise RuntimeError(
                    f"Prediction mismatch at case {case_id}: "
                    f"reconstructed={original_prob:.6f}, "
                    f"saved={float(row.prob_correct):.6f}"
                )

            local_influences = []

            # Analyze 5 most recent interactions
            recent_history = history.tail(5)

            for interaction in recent_history.itertuples(
                index=False
            ):

                history_pos = int(interaction.event_pos)

                local_idx = history_pos - chunk_start

                modified_answers = history_answers.copy()

                # Counterfactual: flip historical answer
                modified_answers[local_idx] = (
                    1 - modified_answers[local_idx]
                )

                flipped_prob = dkt_case_predict(
                    model, history_skills, modified_answers, target_skill
                )

                # Positive delta means the actual history
                # raises P(correct) relative to the flip.
                delta = original_prob - flipped_prob

                record = {
                    "case_id": case_id,
                    "user_id": uid,
                    "target_event_pos": target_pos,
                    "history_event_pos": history_pos,
                    "history_problem_id": interaction.problem_id,
                    "history_concept_id": interaction.concept_id,
                    "history_correct": int(interaction.correct),
                    "distance_to_target": (
                        target_pos - history_pos
                    ),
                    "original_probability": original_prob,
                    "flipped_probability": flipped_prob,
                    "delta_probability": delta,
                    "absolute_influence": abs(delta)
                }

                influence_records.append(record)
                local_influences.append(record)

            local_influences.sort(
                key=lambda item: item["absolute_influence"],
                reverse=True
            )

            top_evidence = local_influences[:2]

            evidence_text = " | ".join(
                (
                    f"pos={item['history_event_pos']}, "
                    f"concept={item['history_concept_id']}, "
                    f"answer={item['history_correct']}, "
                    f"delta={item['delta_probability']:+.4f}"
                )
                for item in top_evidence
            )

            case_records.append({
                "case_id": case_id,
                "user_id": uid,
                "target_event_pos": target_pos,
                "target_problem_id": target_event["problem_id"],
                "target_concept_id": target_event["concept_id"],
                "actual_answer": int(row.correct),
                "predicted_answer": int(row.predicted),
                "prob_correct": original_prob,
                "prediction_correct": bool(
                    row.prediction_correct
                ),
                "history_length_in_chunk": len(history),
                "top_evidence": evidence_text
            })

            print(
                f"Case {case_id:02d} | "
                f"{'CORRECT' if row.prediction_correct else 'WRONG':7s} | "
                f"Actual={int(row.correct)} | "
                f"Pred={int(row.predicted)} | "
                f"P={original_prob:.4f}"
            )

        return (
            pandas.DataFrame(case_records),
            pandas.DataFrame(influence_records)
        )

    if dkt_run_analysis:

        # 5. EXECUTE

        dkt_case_model = dkt_case_load_model(
            dkt_eval_best_seed
        )


        dkt_case_selected = dkt_case_select(
            dkt_eval_predictions,
            n_per_group=5
        )


        dkt_case_studies, dkt_case_influences = (
            dkt_case_analyze(
                model=dkt_case_model,
                selected_cases=dkt_case_selected,
                events=dkt_events,
                seq_len=dkt_cfg["seq_len"]
            )
        )


        # 6. EXPORT

        dkt_case_studies.to_csv(
            dkt_output_dir / "dkt_case_studies_10.csv",
            index=False
        )


        dkt_case_influences.to_csv(
            dkt_output_dir / "dkt_case_history_influence.csv",
            index=False
        )


    # 7. VISUALIZE MOST INFLUENTIAL HISTORY

    def dkt_case_plot_influences(
        influence_df,
        case_id=1
    ):

        subset = influence_df[
            influence_df["case_id"] == case_id
        ].sort_values("history_event_pos")

        labels = [
            f"{row.history_concept_id} (t={row.history_event_pos})"
            for row in subset.itertuples()
        ]

        fig, ax = matplotlib.pyplot.subplots(figsize=(9, 4))

        ax.barh(
            labels,
            subset["delta_probability"]
        )

        ax.axvline(0, linewidth=1)

        ax.set_xlabel(
            "Δ P(correct): actual history − flipped answer"
        )
        ax.set_ylabel("Historical interaction")
        ax.set_title(
            f"DKT — Historical Answer Sensitivity (Case {case_id})"
        )

        fig.tight_layout()

        fig.savefig(
            dkt_output_dir / f"dkt_case_{case_id}_influence.png",
            dpi=160,
            bbox_inches="tight"
        )

        matplotlib.pyplot.show()
        matplotlib.pyplot.close(fig)

    if dkt_run_analysis:

        dkt_case_plot_influences(
            dkt_case_influences,
            case_id=1
        )


        # 8. SUMMARY

        print("\n===== DKT EXPLAINABILITY SUMMARY =====")


        print(
            dkt_case_studies[
                [
                    "case_id",
                    "target_concept_id",
                    "actual_answer",
                    "predicted_answer",
                    "prob_correct",
                    "prediction_correct"
                ]
            ].to_string(index=False)
        )


        print("\nCorrect predictions:",
              int(dkt_case_studies["prediction_correct"].sum()))


        print("Wrong predictions:",
              int((~dkt_case_studies["prediction_correct"]).sum()))


        print("Historical interactions analyzed:",
              len(dkt_case_influences))


        print("\nSection 8 completed!")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Phân tích mức độ nắm vững kiến thức

    Tạo biểu đồ và chẩn đoán quỹ đạo xác suất theo khái niệm cho một sinh viên từ mô hình đã huấn luyện; đây là proxy mô tả, không phải ground truth nhân quả.
    """)
    return


@app.cell
def _(
    dkt_cfg,
    dkt_device,
    dkt_eval_best_seed,
    dkt_events,
    dkt_load_seed_model,
    dkt_n_skills,
    dkt_output_dir,
    dkt_run_analysis,
    dkt_skill_map,
    matplotlib,
    numpy,
    pandas,
    torch,
):
    def dkt_mastery_load_model(seed):
        return dkt_load_seed_model(seed)[0]


    # 2. SELECT TEST STUDENT

    def dkt_mastery_select_student(events):

        test_events = events[
            events["split"] == "test"
        ]

        student_counts = (
            test_events.groupby("user_id")
            .size()
            .sort_values(ascending=False)
        )

        if student_counts.empty:
            raise ValueError("Test set is empty")

        student_id = str(student_counts.index[0])

        student_events = test_events[
            test_events["user_id"] == student_id
        ].sort_values("event_pos").copy()

        return student_id, student_events


    # 3. EXTRACT MASTERY TRAJECTORY

    def dkt_mastery_extract(model, student_events, seq_len):

        # Use one exported chunk; the native LSTM starts from zero state.
        history = student_events.iloc[:seq_len].copy().reset_index(drop=True)
        skills = torch.as_tensor(history["skill_idx"].to_numpy(dtype=numpy.int64), dtype=torch.long, device=dkt_device).unsqueeze(0)
        answers = torch.as_tensor(history["correct"].to_numpy(dtype=numpy.int64), dtype=torch.long, device=dkt_device).unsqueeze(0)
        with torch.inference_mode():
            probabilities = model(skills, answers)[0].cpu().numpy()
        return history, probabilities


    # 4. COMPUTE TRAJECTORY DIAGNOSTICS

    def dkt_mastery_diagnostics(
        history,
        probabilities
    ):

        if len(history) < 2:
            raise ValueError(
                "At least 2 interactions required"
            )

        skills = history["skill_idx"].to_numpy(
            dtype=numpy.int64
        )

        answers = history["correct"].to_numpy(
            dtype=numpy.int64
        )

        # Difference between consecutive states
        delta = probabilities[1:] - probabilities[:-1]

        current_skills = skills[1:]
        current_answers = answers[1:]

        indices = numpy.arange(len(current_skills))

        target_delta = delta[
            indices,
            current_skills
        ]

        tolerance = 0.01

        # Correct response: target mastery should
        # not decrease substantially.
        correct_mask = current_answers == 1

        # Incorrect response: target mastery should
        # not increase substantially.
        incorrect_mask = current_answers == 0

        correct_consistency = (
            float(numpy.mean(
                target_delta[correct_mask] >= -tolerance
            ))
            if correct_mask.any() else float("nan")
        )

        incorrect_consistency = (
            float(numpy.mean(
                target_delta[incorrect_mask] <= tolerance
            ))
            if incorrect_mask.any() else float("nan")
        )

        direction_valid = numpy.where(
            current_answers == 1,
            target_delta >= -tolerance,
            target_delta <= tolerance
        )

        directional_consistency = float(
            numpy.mean(direction_valid)
        )

        # Locality: compare changes in target
        # and non-target concepts.

        absolute_delta = numpy.abs(delta)

        target_change = absolute_delta[
            indices,
            current_skills
        ]

        n_skills = probabilities.shape[1]

        if n_skills > 1:

            other_change = (
                absolute_delta.sum(axis=1)
                - target_change
            ) / (n_skills - 1)

            mean_other_change = float(
                other_change.mean()
            )

            mean_target_change = float(
                target_change.mean()
            )

            locality_ratio = (
                mean_target_change
                / (mean_other_change + 1e-8)
            )

        else:
            mean_other_change = float("nan")
            mean_target_change = float(
                target_change.mean()
            )
            locality_ratio = float("nan")

        return {
            "directional_consistency": directional_consistency,
            "correct_direction_consistency": correct_consistency,
            "incorrect_direction_consistency": incorrect_consistency,
            "mean_target_change": mean_target_change,
            "mean_other_change": mean_other_change,
            "locality_ratio": float(locality_ratio),
            "n_transitions": len(delta)
        }


    # 5. VISUALIZATION

    def dkt_mastery_visualize(
        history,
        probabilities,
        skill_map,
        output_dir,
        student_id,
        top_k=8
    ):

        inverse_map = {
            index: concept
            for concept, index in skill_map.items()
        }

        # Display most frequently practiced concepts
        top_skills = (
            history["skill_idx"]
            .value_counts()
            .head(top_k)
            .index.tolist()
        )

        time_steps = numpy.arange(
            1, len(history) + 1
        )

        concept_labels = [
            str(inverse_map[index])
            for index in top_skills
        ]

        selected_mastery = probabilities[
            :, top_skills
        ]

        # HEATMAP

        fig_heatmap, ax_heatmap = matplotlib.pyplot.subplots(
            figsize=(12, 5)
        )

        image = ax_heatmap.imshow(
            selected_mastery.T,
            aspect="auto",
            origin="lower",
            cmap="viridis",
            vmin=0,
            vmax=1,
            interpolation="nearest"
        )

        ax_heatmap.set_yticks(
            range(len(concept_labels))
        )
        ax_heatmap.set_yticklabels(
            concept_labels
        )

        ax_heatmap.set_xlabel(
            "Interaction step (after observing answer)"
        )
        ax_heatmap.set_ylabel("Knowledge concept")

        ax_heatmap.set_title(
            f"DKT — Knowledge Mastery Heatmap\n"
            f"Student {student_id}"
        )

        fig_heatmap.colorbar(
            image,
            ax=ax_heatmap,
            label="P(correct | observed history)"
        )

        fig_heatmap.tight_layout()

        fig_heatmap.savefig(
            output_dir / "dkt_mastery_heatmap.png",
            dpi=160,
            bbox_inches="tight"
        )

        matplotlib.pyplot.show()
        matplotlib.pyplot.close(fig_heatmap)

        # TRAJECTORY PLOT

        fig_curve, ax_curve = matplotlib.pyplot.subplots(
            figsize=(12, 5)
        )

        for col_idx, concept_name in enumerate(
            concept_labels
        ):

            ax_curve.plot(
                time_steps,
                selected_mastery[:, col_idx],
                label=f"Concept {concept_name}",
                linewidth=1.7
            )

        ax_curve.set_xlabel(
            "Interaction step (after observing answer)"
        )
        ax_curve.set_ylabel(
            "Predicted probability of correct response"
        )

        ax_curve.set_ylim(0, 1)

        ax_curve.set_title(
            f"DKT — Knowledge Mastery Trajectory\n"
            f"Student {student_id}"
        )

        ax_curve.grid(alpha=0.25)
        ax_curve.legend(
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            fontsize=8
        )

        fig_curve.tight_layout()

        fig_curve.savefig(
            output_dir / "dkt_mastery_trajectory.png",
            dpi=160,
            bbox_inches="tight"
        )

        matplotlib.pyplot.show()
        matplotlib.pyplot.close(fig_curve)

        # EXPORT MASTERY TABLE

        mastery_df = history[
            [
                "event_pos",
                "problem_id",
                "concept_id",
                "correct"
            ]
        ].copy()

        for col_idx, concept_name in enumerate(
            concept_labels
        ):
            mastery_df[
                f"mastery_{concept_name}"
            ] = selected_mastery[:, col_idx]

        mastery_df.to_csv(
            output_dir / "dkt_mastery_trajectory.csv",
            index=False
        )

        return mastery_df

    if dkt_run_analysis:

        # 6. EXECUTE

        dkt_mastery_model = dkt_mastery_load_model(
            dkt_eval_best_seed
        )


        (
            dkt_mastery_student_id,
            dkt_mastery_student_events
        ) = dkt_mastery_select_student(
            dkt_events
        )


        (
            dkt_mastery_history,
            dkt_mastery_probabilities
        ) = dkt_mastery_extract(
            model=dkt_mastery_model,
            student_events=dkt_mastery_student_events,
            seq_len=dkt_cfg["seq_len"]
        )

        dkt_mastery_metrics = dkt_mastery_diagnostics(
            history=dkt_mastery_history,
            probabilities=dkt_mastery_probabilities
        )


        dkt_mastery_table = dkt_mastery_visualize(
            history=dkt_mastery_history,
            probabilities=dkt_mastery_probabilities,
            skill_map=dkt_skill_map,
            output_dir=dkt_output_dir,
            student_id=dkt_mastery_student_id,
            top_k=8
        )


        # 7. SAVE DIAGNOSTICS

        dkt_mastery_metrics_df = pandas.DataFrame([
            {
                "student_id": dkt_mastery_student_id,
                "seed": dkt_eval_best_seed,
                **dkt_mastery_metrics
            }
        ])


        dkt_mastery_metrics_df.to_csv(
            dkt_output_dir / "dkt_mastery_diagnostics.csv",
            index=False
        )


        # 8. SUMMARY

        print("\n===== DKT MASTERY ANALYSIS =====")


        print("Student:", dkt_mastery_student_id)

        print("Best seed:", dkt_eval_best_seed)

        print("Interactions:", len(dkt_mastery_history))

        print("Total concepts:", dkt_n_skills)


        print("\n===== TRAJECTORY DIAGNOSTICS =====")


        for metric, value in dkt_mastery_metrics.items():
            print(f"{metric}: {value:.5f}")


        print("\n===== OUTPUTS =====")

        print("dkt_mastery_heatmap.png")

        print("dkt_mastery_trajectory.png")

        print("dkt_mastery_trajectory.csv")

        print("dkt_mastery_diagnostics.csv")


        print("\nSection 9 completed!")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Báo cáo tổng hợp

    Tổng hợp thống kê dữ liệu, kết quả test, kiểm tra tách sinh viên, rubric và bảng so sánh; chỉ tạo báo cáo khi `dkt_run_report` được bật và có kết quả thực tương ứng.
    """)
    return


@app.cell
def _(
    dkt_cfg,
    dkt_checkpoint_dir,
    dkt_data_dir,
    dkt_output_dir,
    dkt_root,
    dkt_run_report,
    pandas,
):
    def dkt_section10_generate_report():

        # 1. LOAD EXPERIMENT RESULTS

        scores = pandas.read_csv(
            dkt_output_dir / "dkt_test_scores.csv"
        )

        train_summary = pandas.read_csv(
            dkt_output_dir / "dkt_train_summary.csv"
        )

        events = pandas.read_csv(
            dkt_data_dir / "events_with_split.csv",
            dtype={"user_id": "string"}
        )

        predictions = pandas.read_csv(
            dkt_output_dir / "dkt_test_predictions.csv",
            dtype={"user_id": "string"}
        )

        cases = pandas.read_csv(
            dkt_output_dir / "dkt_case_studies_10.csv"
        )

        # Check both dataset-specific experiment outputs without assuming the
        # currently selected dataset is the only completed experiment.
        dkt_expected_datasets = {"assist2009", "assist2017"}
        dkt_completed_datasets = set()
        for dkt_candidate in sorted(dkt_expected_datasets):
            dkt_candidate_scores = (
                dkt_root.parent
                / dkt_candidate
                / "outputs"
                / "dkt_test_scores.csv"
            )
            if not dkt_candidate_scores.exists():
                continue
            dkt_candidate_frame = pandas.read_csv(dkt_candidate_scores)
            if (
                "dataset" in dkt_candidate_frame.columns
                and dkt_candidate in set(
                    dkt_candidate_frame["dataset"].astype(str)
                )
            ):
                dkt_completed_datasets.add(dkt_candidate)
        dkt_missing_datasets = sorted(
            dkt_expected_datasets - dkt_completed_datasets
        )

        metrics = ["auc", "accuracy", "bce", "brier"]

        # 2. COMPUTE MEAN ± STD

        summary_records = []

        for metric in metrics:

            mean = float(scores[metric].mean())
            std = float(scores[metric].std(ddof=1))

            summary_records.append({
                "model": "DKT",
                "dataset": dkt_cfg["dataset"],
                "metric": metric,
                "mean": mean,
                "std": std,
                "mean_std": f"{mean:.5f} ± {std:.5f}",
                "n_seeds": scores["seed"].nunique()
            })

        summary_df = pandas.DataFrame(summary_records)

        summary_df.to_csv(
            dkt_output_dir / "dkt_final_summary.csv",
            index=False
        )

        # 3. DATASET STATISTICS

        dataset_stats = (
            events.groupby("split")
            .agg(
                students=("user_id", "nunique"),
                interactions=("correct", "size"),
                correct_rate=("correct", "mean"),
                concepts=("skill_idx", "nunique")
            )
            .reset_index()
        )

        dataset_stats.to_csv(
            dkt_output_dir / "dkt_dataset_statistics.csv",
            index=False
        )

        # 4. CHECK DATA LEAKAGE

        train_users = set(
            events.loc[
                events["split"] == "train", "user_id"
            ]
        )

        valid_users = set(
            events.loc[
                events["split"] == "valid", "user_id"
            ]
        )

        test_users = set(
            events.loc[
                events["split"] == "test", "user_id"
            ]
        )

        split_disjoint = (
            train_users.isdisjoint(valid_users)
            and train_users.isdisjoint(test_users)
            and valid_users.isdisjoint(test_users)
        )

        # Every student contributes N-1 next-step targets.
        expected_test_targets = (
            len(events[events["split"] == "test"])
            - len(test_users)
        )

        targets_match = (
            len(predictions) == expected_test_targets
        )

        expected_seeds = set(
            int(seed) for seed in dkt_cfg["seeds"]
        )

        completed_seeds = set(
            scores["seed"].astype(int)
        )

        seeds_complete = (
            len(completed_seeds) >= 3
            and expected_seeds == completed_seeds
        )

        checkpoints_complete = all(
            (dkt_checkpoint_dir / f"dkt_seed_{seed}" / "qid_model.ckpt").is_file()
            and (dkt_checkpoint_dir / f"dkt_seed_{seed}" / "metadata.json").is_file()
            for seed in expected_seeds
        )

        # 5. EXPLAINABILITY CHECK

        case_flags = (
            cases["prediction_correct"]
            .astype(str)
            .str.lower()
        )

        n_correct_cases = int(
            (case_flags == "true").sum()
        )

        n_wrong_cases = int(
            (case_flags == "false").sum()
        )

        cases_complete = (
            n_correct_cases >= 5
            and n_wrong_cases >= 5
        )

        mastery_files = [
            "dkt_mastery_heatmap.png",
            "dkt_mastery_trajectory.png",
            "dkt_mastery_trajectory.csv",
            "dkt_mastery_diagnostics.csv"
        ]

        mastery_available = all(
            (dkt_output_dir / name).exists()
            for name in mastery_files
        )

        # 6. RUBRIC AUDIT

        audit_records = [
            {
                "criterion": "Public dataset",
                "status": "PASS",
                "detail": f"{dkt_cfg['dataset']}"
            },
            {
                "criterion": "Non-graph baseline",
                "status": "PASS",
                "detail": "pyKT upstream DKT (LSTM)"
            },
            {
                "criterion": "Student-level split",
                "status": "PASS" if split_disjoint else "FAIL",
                "detail": "No student overlap"
            },
            {
                "criterion": "Next-step target coverage",
                "status": "PASS" if targets_match else "FAIL",
                "detail": (
                    f"{len(predictions)}/"
                    f"{expected_test_targets} targets"
                )
            },
            {
                "criterion": "Three random seeds",
                "status": "PASS" if seeds_complete else "FAIL",
                "detail": str(sorted(completed_seeds))
            },
            {
                "criterion": "Model checkpoints",
                "status": "PASS" if checkpoints_complete else "FAIL",
                "detail": "Best checkpoint per seed"
            },
            {
                "criterion": "AUC / Accuracy / BCE",
                "status": "PASS",
                "detail": "Test evaluation exported"
            },
            {
                "criterion": "5 correct + 5 wrong cases",
                "status": "PASS" if cases_complete else "FAIL",
                "detail": (
                    f"Correct={n_correct_cases}, "
                    f"Wrong={n_wrong_cases}"
                )
            },
            {
                "criterion": "Mastery visualization",
                "status": "PASS" if mastery_available else "PENDING",
                "detail": "DKT mastery proxy"
            },
            {
                "criterion": "Graph-based model",
                "status": "PENDING",
                "detail": "Requires GKT/GCN/GAT"
            },
            {
                "criterion": "Graph ablation",
                "status": "PENDING",
                "detail": "Requires graph model"
            },
            {
                "criterion": "Graph-aware model >= 2024",
                "status": "PENDING",
                "detail": "Requires GRKT/PSI-KT or equivalent"
            },
            {
                "criterion": "Two public datasets",
                "status": "PASS" if not dkt_missing_datasets else "PENDING",
                "detail": (
                    f"Completed: {sorted(dkt_completed_datasets)}; "
                    f"not yet completed: {dkt_missing_datasets}"
                )
            },
            {
                "criterion": "Two trajectory criteria",
                "status": "PENDING",
                "detail": "Aggregate evaluation still required"
            }
        ]

        audit_df = pandas.DataFrame(audit_records)

        audit_df.to_csv(
            dkt_output_dir / "dkt_rubric_audit.csv",
            index=False
        )

        # 7. DKT / GKT / GRKT COMPARISON TEMPLATE

        dkt_row = {
            "model": "DKT",
            "dataset": dkt_cfg["dataset"],
            "type": "Non-graph",
            "n_seeds": len(completed_seeds),
            "auc_mean": float(scores["auc"].mean()),
            "auc_std": float(scores["auc"].std(ddof=1)),
            "accuracy_mean": float(scores["accuracy"].mean()),
            "accuracy_std": float(scores["accuracy"].std(ddof=1)),
            "bce_mean": float(scores["bce"].mean()),
            "bce_std": float(scores["bce"].std(ddof=1)),
            "status": "Evaluated"
        }

        pending_rows = [
            {
                "model": model,
                "dataset": dkt_cfg["dataset"],
                "type": model_type,
                "n_seeds": None,
                "auc_mean": None,
                "auc_std": None,
                "accuracy_mean": None,
                "accuracy_std": None,
                "bce_mean": None,
                "bce_std": None,
                "status": "Not evaluated"
            }
            for model, model_type in [
                ("GKT", "Graph"),
                ("GRKT", "Graph-aware 2024")
            ]
        ]

        comparison_df = pandas.DataFrame(
            [dkt_row] + pending_rows
        )

        comparison_df.to_csv(
            dkt_output_dir / "kt_model_comparison.csv",
            index=False
        )

        # 8. PRINT FINAL REPORT

        print("=" * 65)
        print("DKT — FINAL EXPERIMENT REPORT")
        print("=" * 65)

        print("\nDATASET STATISTICS")
        print(dataset_stats.to_string(index=False))

        print("\nTEST RESULTS BY SEED")
        print(
            scores[
                ["seed", "best_epoch"] + metrics
            ].to_string(index=False)
        )

        print("\nMEAN ± STD")
        print(
            summary_df[
                ["metric", "mean_std"]
            ].to_string(index=False)
        )

        print("\nRUBRIC AUDIT")
        print(
            audit_df.to_string(index=False)
        )

        print("\nMODEL COMPARISON")
        print(
            comparison_df.to_string(index=False)
        )

        print("\nOutputs:", dkt_output_dir)
        print("Section 10 completed!")

        return {
            "summary": summary_df,
            "dataset_stats": dataset_stats,
            "audit": audit_df,
            "comparison": comparison_df
        }

    if dkt_run_report:

        dkt_section10_report = (
            dkt_section10_generate_report()
        )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Sao lưu và tải kết quả W&B

    W&B Save/Load chỉ dùng artifact `kt-pykt-dkt-<dataset>-level2` trong project `kt-level2`; không chạy tiền xử lý hay huấn luyện lại. Thiết lập `kt_wandb_entity`, `kt_wandb_project`, `kt_wandb_action`, `kt_wandb_version`, rồi bật `kt_wandb_submit`. `WANDB_API_KEY` chỉ đọc từ môi trường, Colab Secret `WANDB_API_KEY`, hoặc hỏi bằng `getpass` khi thao tác được bật; không ghi/in key. Save chỉ đóng gói source khi `KT_WORKSPACE/notebook.py` và `KT_WORKSPACE/pyproject.toml` thực sự tồn tại; Colab cần clone repo hoặc chép hai snapshot này vào workspace trước khi Save.

    Save yêu cầu ba seed thực và gói checkpoint native `outputs/checkpoints/dkt_seed_<seed>/qid_model.ckpt` cùng sidecar provenance, scores, báo cáo, mapping/split nhỏ và config có upstream revision cùng manifest. Không tải dữ liệu thô, **events_with_split.csv**, **pykt_sequences.csv**, cache native `KTDataset` (`*.pkl`), thư mục W&B hay secret. Các checkpoint `.ckpt` là best-only, không lưu optimizer để resume.

    Load chỉ chấp nhận artifact pyKT đúng commit, kiểm tra model/dataset, revision, hashes, manifest và mọi đường dẫn trước khi khôi phục vào `KT_WORKSPACE/kt_pykt_dkt/<dataset>` (hoặc thư mục workspace mặc định); không tải artifact DKT cũ/custom. Xung đột file khác nội dung làm dừng trước khi ghi, file giống nhau được giữ nguyên. Sau Load, để training tắt và chạy data pipeline (artifact không chứa dữ liệu hay sequence CSV), rồi bật evaluation/analysis/report. `KTDataset` tạo lại cache cục bộ; Load không deserialize checkpoint, đánh giá hay huấn luyện.
    """)
    return


@app.cell
def _(DKT_PYKT_REVISION, dkt_workspace_base, json):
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

    def kt_wandb_allowed_result_file(relative):
        parts = relative.parts
        lower = tuple(part.lower() for part in parts)
        name = lower[-1]
        if any(part in {"cache", ".cache", "wandb", ".wandb"} for part in lower):
            return False
        if any(token in name for token in ("credential", "secret", "token", ".env", ".netrc")):
            return False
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

    def kt_wandb_result_files(root):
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
            if kt_wandb_allowed_result_file(relative):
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
            required = {"model", "dataset", "seed", "auc", "accuracy", "bce", "brier", "n_targets", "implementation", "upstream_revision"}
            if model == "DKT":
                required.update({"events_hash", "mapping_hash"})
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise RuntimeError(f"Test score CSV has an invalid schema: {score_path}")
            if model == "GKT" and "graph_mode" not in reader.fieldnames:
                raise RuntimeError("GKT score CSV is missing graph_mode")
            rows = list(reader)
        expected = {(seed, mode) for seed in seeds for mode in (modes or [""])}
        found = set()
        for row in rows:
            if row["model"] != model or row["dataset"] != dataset:
                raise RuntimeError("Test score CSV contains a different model or dataset")
            if row["implementation"] != "pykt" or row["upstream_revision"] != DKT_PYKT_REVISION:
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
            mode = row.get("graph_mode", "") if model == "GKT" else ""
            key = (seed, mode)
            if key in found:
                raise RuntimeError("Test score CSV contains duplicate seed results")
            found.add(key)
        if found != expected or len(rows) != len(expected):
            raise RuntimeError(f"Incomplete test scores: expected {sorted(expected)}, found {sorted(found)}")
        return rows

    def kt_wandb_validate_results(model, dataset, results_root, seeds, modes, score_name):
        from pathlib import Path
        results_root = Path(results_root)
        score_path = results_root / "outputs" / score_name
        rows = kt_wandb_validate_scores(model, dataset, score_path, seeds, modes)
        if model == "DKT":
            import json
            manifest_path = results_root / "outputs" / "dkt_dataset_manifest.json"
            if not manifest_path.is_file():
                raise RuntimeError("DKT dataset manifest is missing")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("implementation") != "pykt" or manifest.get("upstream_revision") != DKT_PYKT_REVISION or manifest.get("dataset") != dataset:
                raise RuntimeError("DKT manifest provenance is incompatible")
            for row in rows:
                if row["events_hash"] != manifest.get("events_hash") or row["mapping_hash"] != manifest.get("mapping_hash"):
                    raise RuntimeError("DKT score data hashes do not match the dataset manifest")
            for seed in seeds:
                seed_dir = results_root / "outputs" / "checkpoints" / f"dkt_seed_{seed}"
                checkpoint = seed_dir / "qid_model.ckpt"
                metadata_path = seed_dir / "metadata.json"
                if not checkpoint.is_file() or checkpoint.is_symlink() or checkpoint.stat().st_size == 0 or not metadata_path.is_file() or metadata_path.is_symlink():
                    raise RuntimeError(f"Missing expected native pyKT checkpoint/provenance: {seed_dir}")
                checkpoint_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if checkpoint_metadata.get("model") != "DKT" or checkpoint_metadata.get("implementation") != "pykt" or checkpoint_metadata.get("upstream_revision") != DKT_PYKT_REVISION or checkpoint_metadata.get("dataset") != dataset or int(checkpoint_metadata.get("seed", -1)) != int(seed) or checkpoint_metadata.get("events_hash") != manifest["events_hash"] or checkpoint_metadata.get("mapping_hash") != manifest["mapping_hash"]:
                    raise RuntimeError(f"Checkpoint provenance mismatch for seed {seed}")
        else:
            for seed in seeds:
                for mode in modes:
                    checkpoint = results_root / "outputs" / "checkpoints" / f"gkt_{mode}_seed_{seed}_best.pt"
                    if not checkpoint.is_file() or checkpoint.is_symlink() or checkpoint.stat().st_size == 0:
                        raise RuntimeError(f"Missing expected best checkpoint: {checkpoint}")
        return rows

    def kt_wandb_read_config(root, model, dataset, seeds, modes):
        import json
        from pathlib import Path
        root = Path(root)
        config_path = root / "config.json"
        if not config_path.is_file() or config_path.is_symlink():
            raise RuntimeError("A provenance-complete training configuration is required; checkpoint deserialization is not used")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise RuntimeError("A saved training configuration is missing or invalid")
        if config.get("dataset") != dataset or config.get("model") != model:
            raise RuntimeError("Saved configuration belongs to a different model or dataset")
        if config.get("implementation") != "pykt" or config.get("upstream_revision") != DKT_PYKT_REVISION:
            raise RuntimeError("Saved configuration is not from the pinned pyKT implementation")
        if model == "DKT":
            try:
                sample_fraction = float(config.get("sample_fraction"))
            except (TypeError, ValueError) as exc:
                raise ValueError("Saved DKT configuration is missing sample_fraction") from exc
            if sample_fraction != 1.0:
                raise ValueError("Saved DKT configuration is not a Level 2 full-data run")
        if model == "DKT":
            manifest_path = root / "outputs" / "dkt_dataset_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if config.get("dataset_manifest") != manifest:
                raise RuntimeError("Saved DKT config does not match the event/concept manifest")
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

    def kt_wandb_manifest_paths(artifact):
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
                if not kt_wandb_allowed_result_file(result_relative):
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
        import os
        if value:
            return str(value).strip()
        from_environment = os.environ.get("WANDB_API_KEY", "").strip()
        if from_environment:
            return from_environment
        try:
            from google.colab import userdata
            from_secret = userdata.get("WANDB_API_KEY")
        except Exception:
            from_secret = None
        return str(from_secret or "").strip()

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
        if model not in {"DKT", "GKT"} or dataset not in {"assist2009", "assist2017"}:
            raise ValueError("Unsupported model or dataset")
        root = dkt_workspace_base / f"kt_pykt_{model.lower()}" / dataset
        rows = kt_wandb_validate_results(model, dataset, root, seeds, modes, score_name)
        config = kt_wandb_read_config(root, model, dataset, seeds, modes)
        files = kt_wandb_result_files(root)
        notebook_source = dkt_workspace_base / "notebook.py"
        environment_source = dkt_workspace_base / "pyproject.toml"
        for path in (notebook_source, environment_source):
            if not path.is_file() or path.is_symlink():
                raise FileNotFoundError(
                    f"W&B Save requires packaged source metadata; missing {path}. "
                    "In Colab, clone the repository or copy notebook.py and "
                    "pyproject.toml into KT_WORKSPACE before saving."
                )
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
            score_frame = pandas.read_csv(root / "outputs" / score_name)
            artifact_name = f"kt-pykt-{model.lower()}-{dataset}-level2"
            metadata = {
                "model": model,
                "dataset": dataset,
                "implementation": "pykt",
                "upstream_revision": DKT_PYKT_REVISION,
                "sample_fraction": config.get("sample_fraction") if model == "DKT" else None,
                "format_version": 2,
                "result_file_count": len(files),
            }
            if model == "DKT":
                metadata["events_hash"] = config["dataset_manifest"]["events_hash"]
                metadata["mapping_hash"] = config["dataset_manifest"]["mapping_hash"]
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
                artifact.add_file(str(notebook_source), name="source/notebook.py")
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

    def kt_wandb_load(model, dataset, entity, project, api_key, version, seeds, modes, score_name):
        import tempfile
        from pathlib import Path
        if not entity.strip() or not project.strip():
            raise ValueError("W&B entity and project are required")
        if model not in {"DKT", "GKT"} or dataset not in {"assist2009", "assist2017"}:
            raise ValueError("Unsupported model or dataset")
        version = version.strip() or "latest"
        if any(char in version for char in ("/", "\\", "..", ":")):
            raise ValueError("Artifact version must be an alias or version such as latest or v3")
        wandb = kt_wandb_wandb(api_key)
        api = wandb.Api()
        artifact_name = f"kt-pykt-{model.lower()}-{dataset}-level2"
        artifact = api.artifact(f"{entity.strip()}/{project.strip()}/{artifact_name}:{version}")
        if getattr(artifact, "type", None) != "kt-model-bundle":
            raise RuntimeError("W&B artifact has an unexpected type")
        metadata = getattr(artifact, "metadata", {}) or {}
        if metadata.get("model") != model or metadata.get("dataset") != dataset:
            raise ValueError("Artifact model/dataset metadata does not match the submitted selection")
        if model == "DKT":
            try:
                sample_fraction = float(metadata.get("sample_fraction"))
            except (TypeError, ValueError) as exc:
                raise ValueError("Artifact metadata is missing sample_fraction") from exc
            if sample_fraction != 1.0:
                raise ValueError("Artifact is not a Level 2 full-data DKT bundle")
        if metadata.get("implementation") != "pykt" or metadata.get("upstream_revision") != DKT_PYKT_REVISION:
            raise ValueError("Artifact provenance is not from the pinned pyKT implementation")
        manifest_names = kt_wandb_manifest_paths(artifact)
        with tempfile.TemporaryDirectory(prefix="kt-wandb-load-") as temporary:
            download_root = Path(artifact.download(root=temporary))
            if download_root.is_symlink() or not download_root.is_dir():
                raise RuntimeError("W&B download did not produce a safe directory")
            artifact.verify(root=download_root)
            results_root = download_root / "results"
            kt_wandb_validate_results(model, dataset, results_root, seeds, modes, score_name)
            if model == "DKT":
                dataset_manifest = json.loads((results_root / "outputs" / "dkt_dataset_manifest.json").read_text(encoding="utf-8"))
                if metadata.get("events_hash") != dataset_manifest.get("events_hash") or metadata.get("mapping_hash") != dataset_manifest.get("mapping_hash"):
                    raise RuntimeError("Artifact metadata does not match its DKT event/concept manifest")
            kt_wandb_read_config(results_root, model, dataset, seeds, modes)
            root = dkt_workspace_base / f"kt_pykt_{model.lower()}" / dataset
            source_root = dkt_workspace_base / "kt_wandb_restore" / model.lower() / dataset
            plan = kt_wandb_preflight_restore(download_root, manifest_names, root, source_root)
            kt_wandb_restore_plan(plan)
            import pandas
            scores = pandas.read_csv(results_root / "outputs" / score_name)
            reference = getattr(artifact, "url", None) or getattr(artifact, "qualified_name", None)
            if not reference:
                reference = f"{entity.strip()}/{project.strip()}/{artifact_name}:{version}"
            print("Loaded actual test results:")
            print(scores.to_string(index=False))
            print("Restored model/results to:", root)
            print("Restored notebook/environment to:", source_root)
            print("Artifact:", reference)
            return scores, root, source_root, reference

    return kt_wandb_load, kt_wandb_resolve_api_key, kt_wandb_save


@app.cell
def _(dkt_dataset):
    kt_wandb_model = "DKT"
    kt_wandb_seeds = [42, 123, 2026]
    kt_wandb_modes = []
    kt_wandb_score_name = "dkt_test_scores.csv"
    kt_wandb_dataset = dkt_dataset
    kt_wandb_action = "Load"
    kt_wandb_entity = "25c1101716-i-h-c-qu-c-gia-tp-hcm"
    kt_wandb_project = "kt-level2"
    kt_wandb_version = "v0"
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
