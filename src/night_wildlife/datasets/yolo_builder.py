"""YOLO-compatible dataset builder, illumination manifests, and strict validator."""

from __future__ import annotations

import logging
import math
import os
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from night_wildlife.common.config import ProjectConfig, compute_dict_fingerprint
from night_wildlife.common.io_utils import ensure_dir, read_json, write_json, write_yaml

logger = logging.getLogger(__name__)


def link_or_copy_file(src: Path, dst: Path, mode: str = "auto") -> str:
    """Create a symlink (or copy fallback on Windows/permission error) without altering src."""
    if not src.exists():
        raise FileNotFoundError(f"Source image missing for linking/copying: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()

    if mode == "copy":
        shutil.copy2(src, dst)
        return "copy"

    if mode in ("auto", "symlink"):
        try:
            os.symlink(src.resolve(), dst)
            return "symlink"
        except OSError:
            if mode == "symlink":
                raise
            shutil.copy2(src, dst)
            return "copy"

    raise ValueError(f"Invalid link_mode '{mode}'. Expected 'auto', 'symlink', or 'copy'.")


def yolo_label_path(image: Path) -> Path:
    """Mirror Ultralytics' replacement of the last images path component."""
    parts = list(image.parts)
    parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
    return Path(*parts).with_suffix(".txt")


def build_yolo_dataset(cfg: ProjectConfig, force_rebuild: bool = False) -> dict[str, Any]:
    """Generate YOLO images, labels, illumination manifests, and dataset YAML configs."""
    splits_dir = cfg.splits_dir
    for req_file in ("train_manifest.csv", "val_manifest.csv", "test_manifest.csv", "split_fingerprint.json"):
        if not (splits_dir / req_file).exists():
            raise FileNotFoundError(f"Missing split artifact {splits_dir / req_file}. Run 'split' first.")

    split_fp_data = read_json(splits_dir / "split_fingerprint.json")
    species_map_data = read_json(cfg.metadata_dir / "species_mapping.json")
    obj_csv = cfg.metadata_dir / "object_annotations.csv"
    obj_df = pd.read_csv(obj_csv, dtype={"image_id": str}) if obj_csv.exists() else pd.DataFrame()
    if not obj_df.empty and "box_eligible" in obj_df.columns:
        obj_df = obj_df[obj_df["box_eligible"] == True]

    yolo_cfg = cfg.splitting.get("yolo", {})
    link_mode = str(yolo_cfg.get("link_mode", "auto"))
    include_negatives = bool(yolo_cfg.get("include_negatives", True))
    overwrite_flag = bool(yolo_cfg.get("overwrite_existing", False)) or force_rebuild
    identity = {"image_id": str, "location": str, "sequence_id": str}
    split_records = {name: pd.read_csv(splits_dir / f"{name}_manifest.csv", dtype=identity)
                     for name in ("train", "val", "test")}
    from night_wildlife.splitting.splitter import audit_split_leakage, verify_frozen_membership

    combined = pd.concat(split_records.values(), ignore_index=True)
    verify_frozen_membership(splits_dir, combined)
    if not combined["image_id"].is_unique or not audit_split_leakage(combined)["leakage_free"]:
        raise ValueError("Frozen YOLO input contains duplicate IDs or cross-split leakage.")
    version = sorted(combined["classification_version"].dropna().unique())
    if len(version) != 1:
        raise ValueError("Expected one visual illumination classification version across splits.")

    build_fingerprint = compute_dict_fingerprint(
        {
            "split_fingerprint": split_fp_data["split_fingerprint"],
            "yolo_classes": species_map_data["yolo_classes"],
            "include_negatives": include_negatives,
            "version_tag": yolo_cfg.get("version_tag", "v1"),
            "illumination_version": version[0],
            "illumination": combined[["image_id", "final_illumination_domain", "illumination_type",
                                      "illumination_source", "ir_like", "extreme_low_light"]].to_csv(index=False),
            "annotations": obj_df.to_csv(index=False),
        }
    )

    yolo_dir = ensure_dir(cfg.yolo_dir)
    fp_file = yolo_dir / "build_fingerprint.json"
    if fp_file.exists():
        existing_fp = read_json(fp_file).get("build_fingerprint")
        if existing_fp != build_fingerprint and not overwrite_flag:
            raise RuntimeError(
                "Frozen YOLO dataset already exists with a different configuration/split fingerprint. "
                "Pass --force-rebuild (or set splitting.yolo.overwrite_existing: true) to rebuild intentionally."
            )

    # Clean images/, labels/, manifests/ on build to prevent stale files
    for sub_name in ("images", "labels", "manifests"):
        sub_path = yolo_dir / sub_name
        if sub_path.exists():
            shutil.rmtree(sub_path)
        sub_path.mkdir(parents=True, exist_ok=True)

    boxes_by_img: dict[str, list[tuple[int, float, float, float, float]]] = {}
    if not obj_df.empty:
        for b in obj_df.itertuples(index=False):
            boxes_by_img.setdefault(str(b.image_id), []).append(
                (int(b.class_id), float(b.x_center), float(b.y_center), float(b.width), float(b.height))
            )

    manifests_dir = yolo_dir / "manifests"
    link_methods: dict[str, int] = {"symlink": 0, "copy": 0}

    for split_name in ("train", "val", "test"):
        df = split_records[split_name]
        if not include_negatives:
            df = df[df["eligibility_status"] == "eligible_positive"].copy()

        img_split_dir = ensure_dir(yolo_dir / "images" / split_name)
        lbl_split_dir = ensure_dir(yolo_dir / "labels" / split_name)

        built_img_paths: list[str] = []
        for row in df.itertuples(index=False):
            src_img = Path(str(row.effective_image_path or row.original_image_path))
            fname = str(row.filename)
            dst_img = img_split_dir / fname
            used_mode = link_or_copy_file(src_img, dst_img, mode=link_mode)
            link_methods[used_mode] = link_methods.get(used_mode, 0) + 1

            # Keep non-resolved symlink path so Ultralytics maps /images/ -> /labels/ cleanly
            built_img_paths.append(str(dst_img))

            lbl_path = lbl_split_dir / f"{Path(fname).stem}.txt"
            if str(row.eligibility_status) == "eligible_negative":
                lbl_path.write_text("", encoding="utf-8")
            else:
                img_boxes = boxes_by_img.get(str(row.image_id), [])
                lines = [
                    f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"
                    for cid, xc, yc, w, h in img_boxes
                ]
                lbl_path.write_text("\n".join(lines), encoding="utf-8")

        df["yolo_image_path"] = built_img_paths
        split_records[split_name] = df

        # Save all-illumination and night-only manifests
        (manifests_dir / f"{split_name}_all.txt").write_text(
            "\n".join(built_img_paths), encoding="utf-8"
        )
        night_paths = df.loc[df["final_illumination_domain"] == "night", "yolo_image_path"].tolist()
        (manifests_dir / f"{split_name}_night.txt").write_text(
            "\n".join(night_paths), encoding="utf-8"
        )

    # Generate test illumination-specific manifests without copying files
    test_df = split_records["test"]
    domain = test_df["final_illumination_domain"]
    night = domain.eq("night")
    reviewed = test_df["illumination_source"].eq("manual_review")
    ir = test_df["ir_like"].eq(True)
    subset_filters = {
        "test_day": domain.eq("day"),
        "test_twilight": domain.eq("twilight"),
        "test_uncertain": domain.eq("uncertain"),
        "test_night_reviewed": night & reviewed,
        "test_night_inferred": night & ~reviewed,
        "test_night_rgb": night & ~ir,
        "test_night_extreme_low_light": night & test_df["extreme_low_light"].eq(True),
        "test_low_light": test_df["brightness_level"] == "low_light",
        "test_extremely_dark": test_df["brightness_level"] == "extremely_dark",
        "test_ir_like": night & ir,
    }
    for class_id in species_map_data["yolo_classes"]:
        if obj_df.empty:
            subset_filters[f"test_species_{class_id}"] = test_df["image_id"].isin([])
        else:
            ids = obj_df.loc[obj_df["class_id"].eq(int(class_id)), "image_id"]
            subset_filters[f"test_species_{class_id}"] = test_df["image_id"].isin(ids)
    subset_counts: dict[str, int] = {}
    for name, mask in subset_filters.items():
        paths = test_df[mask]["yolo_image_path"].tolist()
        (manifests_dir / f"{name}.txt").write_text("\n".join(paths), encoding="utf-8")
        subset_counts[name] = len(paths)

    names_dict = {int(k): v for k, v in species_map_data["yolo_classes"].items()}

    # Primary training YAML configs (Experiment A & Experiment B)
    _write_yolo_yaml(
        yolo_dir / "dataset_all.yaml",
        yolo_dir=yolo_dir,
        train_ref="manifests/train_all.txt",
        val_ref="manifests/val_all.txt",
        test_ref="manifests/test_all.txt",
        names=names_dict,
    )
    _write_yolo_yaml(
        yolo_dir / "dataset_night_train.yaml",
        yolo_dir=yolo_dir,
        train_ref="manifests/train_night.txt",
        val_ref="manifests/val_all.txt",
        test_ref="manifests/test_night.txt",
        names=names_dict,
    )
    # Standard default dataset.yaml pointing to dataset_all layout
    _write_yolo_yaml(
        yolo_dir / "dataset.yaml",
        yolo_dir=yolo_dir,
        train_ref="manifests/train_all.txt",
        val_ref="manifests/val_all.txt",
        test_ref="manifests/test_all.txt",
        names=names_dict,
    )

    # Subset evaluation YAMLs (val points to the requested test subset so Ultralytics val() evaluates it)
    eval_subsets = {
        "all": "manifests/test_all.txt",
        "night": "manifests/test_night.txt",
        **{name.removeprefix("test_"): f"manifests/{name}.txt" for name in subset_counts},
    }
    for s_name, s_ref in eval_subsets.items():
        _write_yolo_yaml(
            yolo_dir / f"dataset_eval_{s_name}.yaml",
            yolo_dir=yolo_dir,
            train_ref="manifests/train_all.txt",
            val_ref=s_ref,
            test_ref=s_ref,
            names=names_dict,
        )

    night_train = split_records["train"].loc[lambda data: data["final_illumination_domain"].eq("night")]
    archive = ensure_dir(yolo_dir / "illumination_versions" / build_fingerprint[:20])
    shutil.copytree(manifests_dir, archive / "manifests", dirs_exist_ok=True)
    build_info = {
        "build_fingerprint": build_fingerprint,
        "split_fingerprint": split_fp_data["split_fingerprint"],
        "num_classes": len(names_dict),
        "names": names_dict,
        "link_methods": link_methods,
        "split_counts": {k: len(v) for k, v in split_records.items()},
        "illumination_version": version[0],
        "night_train_count": len(night_train),
        "night_train_sources": night_train["illumination_source"].value_counts().to_dict(),
        "night_test_count": int(night.sum()),
        "manifest_snapshot": str(archive),
        "test_subset_counts": subset_counts,
    }
    validation = validate_yolo_dataset(cfg)
    build_info["validation"] = validation
    write_json(fp_file, build_info)
    write_json(cfg.reports_dir / "yolo_dataset_summary.json", build_info)
    return build_info


def _write_yolo_yaml(
    out_path: Path,
    yolo_dir: Path,
    train_ref: str,
    val_ref: str,
    test_ref: str,
    names: dict[int, str],
) -> None:
    payload = {
        "path": str(yolo_dir.resolve()),
        "train": train_ref,
        "val": val_ref,
        "test": test_ref,
        "nc": len(names),
        "names": names,
    }
    write_yaml(out_path, payload)


def validate_yolo_dataset(cfg: ProjectConfig) -> dict[str, Any]:
    """Verify integrity, label correspondence, coordinates, and split membership of YOLO dataset."""
    yolo_dir = cfg.yolo_dir
    species_map = read_json(cfg.metadata_dir / "species_mapping.json")
    valid_class_ids = {int(k) for k in species_map["yolo_classes"].keys()}

    errors: list[str] = []
    stats: dict[str, Any] = {}

    expected_by_split = {}
    expected_night = {}
    for split_name in ("train", "val", "test"):
        manifest_df = pd.read_csv(cfg.splits_dir / f"{split_name}_manifest.csv", dtype={"image_id": str})
        if not cfg.splitting.get("yolo", {}).get("include_negatives", True):
            manifest_df = manifest_df[manifest_df["eligibility_status"] == "eligible_positive"]
        expected_stems = {Path(str(fn)).stem: str(elig) for fn, elig in zip(manifest_df["filename"], manifest_df["eligibility_status"])}

        img_dir = yolo_dir / "images" / split_name
        lbl_dir = yolo_dir / "labels" / split_name
        expected_by_split[split_name] = {img_dir / name for name in manifest_df["filename"]}
        expected_night[split_name] = {
            img_dir / name for name in manifest_df.loc[manifest_df["final_illumination_domain"].eq("night"), "filename"]
        }

        img_files = [p for p in img_dir.iterdir()] if img_dir.exists() else []
        lbl_files = [p for p in lbl_dir.iterdir() if p.suffix == ".txt"] if lbl_dir.exists() else []

        img_stems = {p.stem for p in img_files}
        lbl_stems = {p.stem for p in lbl_files}

        for p in img_files:
            if not p.exists():
                errors.append(f"broken_link:{split_name}:{p.name}")

        missing_lbls = sorted(img_stems - lbl_stems)
        extra_lbls = sorted(lbl_stems - img_stems)
        stale_imgs = sorted(img_stems - set(expected_stems.keys()))
        if len(expected_stems) != len(manifest_df) or set(img_files) != expected_by_split[split_name]:
            errors.append(f"frozen_membership_mismatch:{split_name}")
        if missing_lbls:
            errors.append(f"missing_labels:{split_name}:{len(missing_lbls)}")
        if extra_lbls:
            errors.append(f"extra_labels:{split_name}:{len(extra_lbls)}")
        if stale_imgs:
            errors.append(f"stale_images:{split_name}:{len(stale_imgs)}")

        box_count = 0
        empty_label_count = 0
        for lbl_path in lbl_files:
            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            elig_state = expected_stems.get(lbl_path.stem)
            if elig_state == "eligible_negative" and lines:
                errors.append(f"non_empty_negative_label:{split_name}:{lbl_path.name}")
            if not lines:
                empty_label_count += 1
                if elig_state == "eligible_positive":
                    errors.append(f"empty_positive_label:{split_name}:{lbl_path.name}")
            for ln in lines:
                parts = ln.split()
                if len(parts) != 5:
                    errors.append(f"malformed_label_line:{split_name}:{lbl_path.name}")
                    continue
                try:
                    cid = int(parts[0])
                    xc, yc, w, h = (float(x) for x in parts[1:])
                except ValueError:
                    errors.append(f"non_numeric_label:{split_name}:{lbl_path.name}")
                    continue
                if cid not in valid_class_ids:
                    errors.append(f"invalid_class_id:{split_name}:{lbl_path.name}:{cid}")
                if not all(math.isfinite(v) for v in (xc, yc, w, h)):
                    errors.append(f"non_finite_coords:{split_name}:{lbl_path.name}")
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                    errors.append(f"out_of_range_coords:{split_name}:{lbl_path.name}")
                box_count += 1

        stats[split_name] = {
            "images": len(img_files),
            "labels": len(lbl_files),
            "boxes": box_count,
            "empty_labels": empty_label_count,
        }

    # Verify manifest files resolve to existing image/label pairs
    for mf in (yolo_dir / "manifests").glob("*.txt"):
        manifest_split = mf.stem.split("_", 1)[0]
        lines = [ln.strip() for ln in mf.read_text(encoding="utf-8").splitlines() if ln.strip()]
        expected = ({f"{name}_all": paths for name, paths in expected_by_split.items()}
                    | {f"{name}_night": paths for name, paths in expected_night.items()}).get(mf.stem)
        if expected is not None and (set(map(Path, lines)) != expected or len(lines) != len(expected)):
            errors.append(f"manifest_membership_mismatch:{mf.name}")
        for line in lines:
            p = Path(line)
            if not p.exists():
                errors.append(f"manifest_missing_image:{mf.name}:{line}")
                continue
            if manifest_split in expected_by_split and p not in expected_by_split[manifest_split]:
                errors.append(f"manifest_wrong_partition:{mf.name}:{line}")
            if "images" not in p.parts or not yolo_label_path(p).is_file():
                errors.append(f"manifest_missing_label:{mf.name}:{line}")
    for split in expected_by_split:
        for scope in ("all", "night"):
            if not (yolo_dir / "manifests" / f"{split}_{scope}.txt").is_file():
                errors.append(f"missing_manifest:{split}_{scope}")

    result = {"valid": len(errors) == 0, "error_count": len(errors), "errors": errors[:50], "split_stats": stats}
    if not result["valid"]:
        raise RuntimeError(f"YOLO dataset validation failed: {result['errors']}")
    return result
