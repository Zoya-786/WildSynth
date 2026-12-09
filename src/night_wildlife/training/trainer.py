"""Baseline YOLOv8n training, GPU checks, smoke testing, checkpointing, and resume."""

from __future__ import annotations

import logging
import math
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from night_wildlife.common.config import ProjectConfig, load_yaml
from night_wildlife.common.io_utils import ensure_dir, read_json, write_json, write_yaml

logger = logging.getLogger(__name__)


def collect_environment_info() -> dict[str, Any]:
    """Collect Python, PyTorch, CUDA, GPU memory, and Ultralytics version info."""
    info: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cuda_available": False,
        "gpu_count": 0,
        "gpus": [],
        "torch_version": None,
        "torchvision_version": None,
        "ultralytics_version": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu_count"] = torch.cuda.device_count()
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                free_b, total_b = torch.cuda.mem_get_info(idx)
                info["gpus"].append(
                    {
                        "index": idx,
                        "name": props.name,
                        "compute_capability": f"{props.major}.{props.minor}",
                        "total_memory_mib": round(total_b / (1024 * 1024), 1),
                        "free_memory_mib": round(free_b / (1024 * 1024), 1),
                    }
                )
    except ImportError:
        pass

    try:
        import torchvision

        info["torchvision_version"] = torchvision.__version__
    except ImportError:
        pass

    try:
        import ultralytics

        info["ultralytics_version"] = ultralytics.__version__
    except ImportError:
        pass

    return info


def load_experiment_config(cfg: ProjectConfig, experiment_name: str) -> dict[str, Any]:
    """Load experiment YAML (e.g. baseline_A or baseline_B) from configs/experiments/."""
    exp_path = cfg.config_dir / "experiments" / f"{experiment_name}.yaml"
    if not exp_path.exists():
        raise FileNotFoundError(f"Experiment config not found: {exp_path}")
    return load_yaml(exp_path)


def _count_manifest_images(dataset_yaml_path: Path) -> int:
    data = yaml.safe_load(dataset_yaml_path.read_text(encoding="utf-8"))
    base = Path(data["path"])
    train_ref = Path(data["train"])
    train_manifest = train_ref if train_ref.is_absolute() else (base / train_ref)
    if not train_manifest.exists():
        return 0
    lines = [ln.strip() for ln in train_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return len(lines)


def build_training_plan(
    cfg: ProjectConfig,
    experiment_name: str,
    smoke_test: bool = False,
    resume: bool = False,
    epochs_override: int | None = None,
    batch_override: int | None = None,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Construct an explicit, reproducible training plan and Ultralytics argument dict."""
    exp_cfg = load_experiment_config(cfg, experiment_name)
    base_train = dict(cfg.training.get("training", {}))
    augs = dict(base_train.pop("augmentations", {}))

    dataset_yaml = cfg.project_root / exp_cfg["dataset_yaml"]
    if not dataset_yaml.exists():
        # Also allow outputs_root override path resolution under cfg.yolo_dir
        alt_yaml = cfg.yolo_dir / Path(exp_cfg["dataset_yaml"]).name
        if alt_yaml.exists():
            dataset_yaml = alt_yaml
        else:
            raise FileNotFoundError(
                f"Dataset YAML not found at {dataset_yaml} or {alt_yaml}. Run 'prepare-yolo' first."
            )

    out_dir = cfg.project_root / exp_cfg["output_dir"]
    if str(cfg.experiments_dir) != str(cfg.project_root / "experiments"):
        out_dir = cfg.experiments_dir / experiment_name

    ckpt_dir = cfg.project_root / exp_cfg["checkpoint_dir"]
    if str(cfg.checkpoints_dir) != str(cfg.project_root / "checkpoints"):
        ckpt_dir = cfg.checkpoints_dir / experiment_name

    ensure_dir(out_dir)
    ensure_dir(ckpt_dir)

    epochs = int(epochs_override if epochs_override is not None else base_train.get("epochs", 50))
    batch = int(batch_override if batch_override is not None else base_train.get("batch", 16))
    device = device_override if device_override is not None else base_train.get("device", 0)

    if smoke_test:
        st_cfg = cfg.training.get("smoke_test", {})
        epochs = int(st_cfg.get("epochs", 1))
        batch = int(batch_override if batch_override is not None else st_cfg.get("batch", 8))

    n_train_images = _count_manifest_images(dataset_yaml)
    steps_per_epoch = math.ceil(n_train_images / max(1, batch)) if n_train_images > 0 else 0
    total_steps = steps_per_epoch * epochs

    model_source = str(base_train.get("model", "yolov8n.pt"))
    last_ckpt = out_dir / "train" / "weights" / "last.pt"
    if resume:
        if not last_ckpt.exists():
            alt_last = ckpt_dir / "last.pt"
            if alt_last.exists():
                last_ckpt = alt_last
            else:
                raise FileNotFoundError(
                    f"Cannot resume {experiment_name}: checkpoint not found at {last_ckpt}"
                )
        model_source = str(last_ckpt)

    train_kwargs: dict[str, Any] = {
        "data": str(dataset_yaml.resolve()),
        "epochs": epochs,
        "imgsz": int(base_train.get("imgsz", 640)),
        "batch": batch,
        "workers": int(base_train.get("workers", 2)),
        "device": device,
        "amp": bool(base_train.get("amp", True)),
        "seed": int(base_train.get("seed", 42)),
        "deterministic": bool(base_train.get("deterministic", True)),
        "cache": bool(base_train.get("cache", False)),
        "optimizer": str(base_train.get("optimizer", "AdamW")),
        "lr0": float(base_train.get("lr0", 0.001)),
        "momentum": float(base_train.get("momentum", 0.9)),
        "weight_decay": float(base_train.get("weight_decay", 0.0005)),
        "patience": int(base_train.get("patience", 15)),
        "save_period": int(base_train.get("save_period", 5)),
        "project": str(out_dir.resolve()),
        "name": "smoke_test" if smoke_test else "train",
        "exist_ok": True if resume else bool(base_train.get("exist_ok", False)),
        "resume": bool(resume),
        # Explicit controlled baseline augmentation flags
        **{k: v for k, v in augs.items() if v is not None},
    }

    build_fp_path = cfg.yolo_dir / "build_fingerprint.json"
    dataset_fp = read_json(build_fp_path) if build_fp_path.exists() else {}

    plan = {
        "experiment_name": experiment_name,
        "experiment_id": exp_cfg.get("experiment_name", experiment_name),
        "description": exp_cfg.get("description", ""),
        "smoke_test": smoke_test,
        "model_source": model_source,
        "dataset_yaml": str(dataset_yaml),
        "output_dir": str(out_dir),
        "checkpoint_dir": str(ckpt_dir),
        "training_budget": {
            "num_train_images": n_train_images,
            "batch_size": batch,
            "epochs": epochs,
            "steps_per_epoch": steps_per_epoch,
            "total_optimization_steps": total_steps,
        },
        "ultralytics_args": train_kwargs,
        "dataset_fingerprint": dataset_fp.get("build_fingerprint"),
        "split_fingerprint": dataset_fp.get("split_fingerprint"),
        "environment": collect_environment_info(),
    }
    return plan


def _create_smoke_dataset_yaml(cfg: ProjectConfig, source_yaml: Path) -> Path:
    """Create a small subset YAML strictly for 1-epoch smoke testing."""
    st_cfg = cfg.training.get("smoke_test", {})
    max_tr = int(st_cfg.get("max_train_images", 128))
    max_va = int(st_cfg.get("max_val_images", 64))

    src = yaml.safe_load(source_yaml.read_text(encoding="utf-8"))
    base = Path(src["path"])

    def _subset_manifest(rel_ref: str, max_items: int, out_name: str) -> str:
        p = Path(rel_ref) if Path(rel_ref).is_absolute() else (base / rel_ref)
        lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        out_p = base / "manifests" / out_name
        out_p.write_text("\n".join(lines[:max_items]), encoding="utf-8")
        return f"manifests/{out_name}"

    smoke_yaml = base / "dataset_smoke_test.yaml"
    write_yaml(
        smoke_yaml,
        {
            "path": str(base),
            "train": _subset_manifest(src["train"], max_tr, "smoke_train.txt"),
            "val": _subset_manifest(src["val"], max_va, "smoke_val.txt"),
            "test": _subset_manifest(src["val"], max_va, "smoke_val.txt"),
            "nc": src["nc"],
            "names": src["names"],
        },
    )
    return smoke_yaml


def train_baseline(
    cfg: ProjectConfig,
    experiment_name: str,
    smoke_test: bool = False,
    resume: bool = False,
    dry_run: bool = False,
    epochs_override: int | None = None,
    batch_override: int | None = None,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Execute or dry-run baseline YOLOv8n training and archive checkpoints & snapshots."""
    plan = build_training_plan(
        cfg,
        experiment_name=experiment_name,
        smoke_test=smoke_test,
        resume=resume,
        epochs_override=epochs_override,
        batch_override=batch_override,
        device_override=device_override,
    )

    out_dir = Path(plan["output_dir"])
    ckpt_dir = Path(plan["checkpoint_dir"])

    if smoke_test:
        smoke_yaml = _create_smoke_dataset_yaml(cfg, Path(plan["dataset_yaml"]))
        plan["ultralytics_args"]["data"] = str(smoke_yaml.resolve())
        plan["dataset_yaml"] = str(smoke_yaml)

    snapshot_name = "smoke_test_plan.json" if smoke_test else "training_plan_snapshot.json"
    write_json(out_dir / snapshot_name, plan)

    if dry_run:
        logger.info("Dry run complete for %s; snapshot written to %s", experiment_name, out_dir / snapshot_name)
        return {"status": "dry_run", "plan": plan}

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics is not installed in this Python environment. "
            "Run GPU training on the NVIDIA server virtual environment."
        ) from exc

    env_info = plan["environment"]
    if not env_info["cuda_available"] and str(plan["ultralytics_args"]["device"]) != "cpu":
        logger.warning("CUDA is not available; training may fail unless --device cpu is specified.")

    logger.info(
        "Starting %s (%s): epochs=%s, batch=%s, images=%s, total_steps=%s",
        experiment_name,
        "smoke_test" if smoke_test else "full_train",
        plan["training_budget"]["epochs"],
        plan["training_budget"]["batch_size"],
        plan["training_budget"]["num_train_images"],
        plan["training_budget"]["total_optimization_steps"],
    )

    model = YOLO(plan["model_source"])
    results = model.train(**plan["ultralytics_args"])

    run_dir = out_dir / plan["ultralytics_args"]["name"]
    weights_dir = run_dir / "weights"
    copied_weights: dict[str, str] = {}
    for w_name in ("best.pt", "last.pt"):
        src_w = weights_dir / w_name
        if src_w.exists():
            dst_w = ckpt_dir / (f"smoke_{w_name}" if smoke_test else w_name)
            shutil.copy2(src_w, dst_w)
            copied_weights[w_name] = str(dst_w)

    # Save effective Ultralytics args.yaml snapshot alongside summary
    effective_args = {}
    args_yaml = run_dir / "args.yaml"
    if args_yaml.exists():
        effective_args = yaml.safe_load(args_yaml.read_text(encoding="utf-8")) or {}

    summary = {
        "status": "completed",
        "experiment_name": experiment_name,
        "smoke_test": smoke_test,
        "run_dir": str(run_dir),
        "checkpoints": copied_weights,
        "training_budget": plan["training_budget"],
        "effective_ultralytics_args": effective_args,
        "results_dict": getattr(results, "results_dict", {}),
    }
    write_json(out_dir / ("smoke_summary.json" if smoke_test else "training_summary.json"), summary)
    return summary
