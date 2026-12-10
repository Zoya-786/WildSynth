"""Centralized YAML configuration loading, validation, path resolution, and fingerprinting."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def find_repo_root(start_path: Path | None = None) -> Path:
    """Locate repository root by finding pyproject.toml or configs/ directory."""
    current = (start_path or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "pyproject.toml").exists() or (candidate / "configs").is_dir():
            return candidate
    return Path.cwd().resolve()


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file safely, returning an empty dict if empty."""
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML config {path}, got {type(data).__name__}")
    return data


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override dictionary into a copy of base dictionary."""
    result = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], val)
        else:
            result[key] = val
    return result


def compute_dict_fingerprint(data: dict[str, Any]) -> str:
    """Return deterministic SHA-256 hex digest of a JSON-serializable dictionary."""
    encoded = json.dumps(data, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass
class ProjectConfig:
    """Resolved project configuration bundle across all YAML files."""

    project_root: Path
    config_dir: Path
    dataset: dict[str, Any]
    classes: dict[str, Any]
    preprocessing: dict[str, Any]
    splitting: dict[str, Any]
    training: dict[str, Any]

    @property
    def raw_root(self) -> Path:
        env_override = os.environ.get("IWILDCAM_DATA_ROOT")
        raw = env_override if env_override else self.dataset["dataset"]["raw_root"]
        return Path(raw)

    @property
    def train_images_dir(self) -> Path:
        return self.raw_root / self.dataset["dataset"]["train_images_dir"]

    @property
    def test_images_dir(self) -> Path:
        return self.raw_root / self.dataset["dataset"]["test_images_dir"]

    @property
    def instance_masks_dir(self) -> Path:
        return self.raw_root / self.dataset["dataset"]["instance_masks_dir"]

    @property
    def train_annotations_path(self) -> Path:
        return self.raw_root / self.dataset["dataset"]["train_annotations_file"]

    @property
    def megadetector_path(self) -> Path:
        return self.raw_root / self.dataset["dataset"]["megadetector_file"]

    @property
    def gps_locations_path(self) -> Path:
        return self.raw_root / self.dataset["dataset"]["gps_locations_file"]

    def resolve_output(self, key: str) -> Path:
        rel = Path(self.dataset["outputs"][key])
        return rel if rel.is_absolute() else (self.project_root / rel)

    @property
    def processed_dir(self) -> Path:
        return self.resolve_output("processed_dir")

    @property
    def metadata_dir(self) -> Path:
        return self.resolve_output("metadata_dir")

    @property
    def splits_dir(self) -> Path:
        return self.resolve_output("splits_dir")

    @property
    def yolo_dir(self) -> Path:
        return self.resolve_output("yolo_dir")

    @property
    def gan_ready_dir(self) -> Path:
        return self.resolve_output("gan_ready_dir")

    @property
    def repaired_images_dir(self) -> Path:
        return self.resolve_output("repaired_images_dir")

    @property
    def reports_dir(self) -> Path:
        return self.resolve_output("reports_dir")

    @property
    def experiments_dir(self) -> Path:
        return self.resolve_output("experiments_dir")

    @property
    def checkpoints_dir(self) -> Path:
        return self.resolve_output("checkpoints_dir")

    @property
    def logs_dir(self) -> Path:
        return self.resolve_output("logs_dir")

    def ensure_output_dirs(self) -> None:
        """Create standard output directories if missing."""
        for path in [
            self.processed_dir,
            self.metadata_dir,
            self.splits_dir,
            self.yolo_dir,
            self.gan_ready_dir,
            self.reports_dir,
            self.experiments_dir,
            self.checkpoints_dir,
            self.logs_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_root": str(self.project_root),
            "dataset": self.dataset,
            "classes": self.classes,
            "preprocessing": self.preprocessing,
            "splitting": self.splitting,
            "training": self.training,
        }

    def fingerprint(self) -> str:
        """Compute fingerprint of configuration values (excluding machine-specific project_root)."""
        payload = {
            "dataset": self.dataset,
            "classes": self.classes,
            "preprocessing": self.preprocessing,
            "splitting": self.splitting,
            "training": self.training,
        }
        return compute_dict_fingerprint(payload)


def load_project_config(
    config_dir: Path | str | None = None,
    project_root: Path | str | None = None,
    data_root_override: Path | str | None = None,
    outputs_root_override: Path | str | None = None,
) -> ProjectConfig:
    """Load and validate all YAML configuration files into ProjectConfig."""
    root = Path(project_root).resolve() if project_root else find_repo_root()
    cfg_dir = Path(config_dir).resolve() if config_dir else (root / "configs")

    dataset_cfg = load_yaml(cfg_dir / "dataset.yaml")
    classes_cfg = load_yaml(cfg_dir / "classes.yaml")
    prep_cfg = load_yaml(cfg_dir / "preprocessing.yaml")
    split_cfg = load_yaml(cfg_dir / "splitting.yaml")
    train_cfg = load_yaml(cfg_dir / "training.yaml")

    if data_root_override is not None:
        dataset_cfg.setdefault("dataset", {})["raw_root"] = str(data_root_override)

    if outputs_root_override is not None:
        out_base = Path(outputs_root_override).resolve()
        dataset_cfg["outputs"] = {
            "processed_dir": str(out_base / "data" / "processed"),
            "metadata_dir": str(out_base / "data" / "processed" / "metadata"),
            "splits_dir": str(out_base / "data" / "processed" / "splits"),
            "yolo_dir": str(out_base / "data" / "processed" / "yolo"),
            "gan_ready_dir": str(out_base / "data" / "processed" / "gan_ready"),
            "repaired_images_dir": str(out_base / "data" / "processed" / "repaired_images"),
            "reports_dir": str(out_base / "reports"),
            "experiments_dir": str(out_base / "experiments"),
            "checkpoints_dir": str(out_base / "checkpoints"),
            "logs_dir": str(out_base / "logs"),
        }

    cfg = ProjectConfig(
        project_root=root,
        config_dir=cfg_dir,
        dataset=dataset_cfg,
        classes=classes_cfg,
        preprocessing=prep_cfg,
        splitting=split_cfg,
        training=train_cfg,
    )
    validate_config(cfg)
    return cfg


def validate_config(cfg: ProjectConfig) -> None:
    """Validate critical configuration constraints early."""
    ratios = cfg.splitting.get("target_ratios", {})
    total_ratio = sum(float(ratios.get(k, 0.0)) for k in ("train", "val", "test"))
    if abs(total_ratio - 1.0) > 1e-4:
        raise ValueError(f"Split target_ratios must sum to 1.0, got {total_ratio:.4f}")

    profile = cfg.classes.get("active_profile", "default")
    valid_profiles = {"default", "custom", "all_eligible", "rare_analysis"}
    if profile not in valid_profiles:
        raise ValueError(f"Invalid active_profile '{profile}'. Expected one of {sorted(valid_profiles)}")

    mode = cfg.preprocessing.get("annotations", {}).get("pseudo_label_mode", "conservative")
    if mode not in {"conservative", "permissive"}:
        raise ValueError(f"Invalid pseudo_label_mode '{mode}'. Expected 'conservative' or 'permissive'.")
