"""MegaDetector v4 bounding box validation, YOLO conversion, and species pseudo-labeling."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from night_wildlife.common.config import ProjectConfig
from night_wildlife.common.io_utils import stream_json_array, write_json

logger = logging.getLogger(__name__)


@dataclass
class ConvertedBox:
    x_min: float
    y_min: float
    width: float
    height: float
    x_center: float
    y_center: float
    clipped: bool
    clip_delta: float
    significant_clip: bool


def validate_and_convert_bbox(
    bbox: list[Any] | tuple[Any, ...],
    min_side: float = 0.001,
    min_area: float = 1e-5,
    clip_out_of_bounds: bool = True,
    significant_clip_delta: float = 0.02,
) -> tuple[ConvertedBox | None, str]:
    """Validate normalized MegaDetector [x_min, y_min, w, h] and convert to YOLO center format."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None, "invalid_bbox_length"

    try:
        x_min, y_min, width, height = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return None, "non_numeric_bbox"

    if not all(math.isfinite(v) for v in (x_min, y_min, width, height)):
        return None, "non_finite_bbox"

    if width <= 0.0 or height <= 0.0:
        return None, "non_positive_dimensions"

    x_max = x_min + width
    y_max = y_min + height

    # Completely outside [0, 1]
    if x_max <= 0.0 or y_max <= 0.0 or x_min >= 1.0 or y_min >= 1.0:
        return None, "completely_out_of_bounds"

    orig = (x_min, y_min, x_max, y_max)
    out_of_bounds = x_min < 0.0 or y_min < 0.0 or x_max > 1.0 or y_max > 1.0

    if out_of_bounds and not clip_out_of_bounds:
        return None, "out_of_bounds_unclipped"

    cx_min = max(0.0, min(1.0, x_min))
    cy_min = max(0.0, min(1.0, y_min))
    cx_max = max(0.0, min(1.0, x_max))
    cy_max = max(0.0, min(1.0, y_max))

    c_width = cx_max - cx_min
    c_height = cy_max - cy_min

    if c_width < min_side or c_height < min_side or (c_width * c_height) < min_area:
        return None, "zero_or_tiny_area"

    clip_delta = max(
        abs(cx_min - orig[0]),
        abs(cy_min - orig[1]),
        abs(cx_max - orig[2]),
        abs(cy_max - orig[3]),
    )
    x_center = cx_min + c_width / 2.0
    y_center = cy_min + c_height / 2.0

    return (
        ConvertedBox(
            x_min=round(cx_min, 6),
            y_min=round(cy_min, 6),
            width=round(c_width, 6),
            height=round(c_height, 6),
            x_center=round(x_center, 6),
            y_center=round(y_center, 6),
            clipped=out_of_bounds,
            clip_delta=round(clip_delta, 6),
            significant_clip=clip_delta >= significant_clip_delta,
        ),
        "valid",
    )


def load_train_megadetector_entries(
    md_path: Path,
    target_filenames: set[str],
    train_prefix: str = "train/",
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Stream MegaDetector JSON and index only matching `train/` image filenames."""
    if not md_path.exists():
        raise FileNotFoundError(f"MegaDetector file not found: {md_path}")

    matched: dict[str, dict[str, Any]] = {}
    stats = {
        "total_md_entries": 0,
        "train_prefix_entries": 0,
        "non_train_entries_skipped": 0,
        "matched_train_entries": 0,
    }

    for entry in stream_json_array(md_path, key="images"):
        stats["total_md_entries"] += 1
        raw_file = str(entry.get("file", "")).replace("\\", "/").strip()
        if not raw_file.startswith(train_prefix):
            stats["non_train_entries_skipped"] += 1
            continue
        stats["train_prefix_entries"] += 1
        rel_name = raw_file[len(train_prefix) :]
        if rel_name in target_filenames:
            matched[rel_name] = entry
            stats["matched_train_entries"] += 1

    return matched, stats


def process_megadetector_annotations(cfg: ProjectConfig) -> dict[str, Any]:
    """Associate MegaDetector detections with preprocessed metadata to build pseudo-labels."""
    master_csv = cfg.metadata_dir / "master_metadata.csv"
    if not master_csv.exists():
        raise FileNotFoundError(
            f"Master metadata not found at {master_csv}. Run 'preprocess' first."
        )

    df = pd.read_csv(master_csv, dtype={"image_id": str, "location": str, "sequence_id": str})
    ann_cfg = cfg.preprocessing.get("annotations", {})
    animal_cat = str(ann_cfg.get("animal_category_id", "1"))
    person_cat = str(ann_cfg.get("person_category_id", "2"))
    vehicle_cat = str(ann_cfg.get("vehicle_category_id", "3"))
    min_conf = float(ann_cfg.get("min_confidence", 0.70))
    empty_reject_conf = float(ann_cfg.get("empty_reject_animal_confidence", 0.20))
    mode = str(ann_cfg.get("pseudo_label_mode", "conservative"))
    min_side = float(ann_cfg.get("min_box_side", 0.001))
    min_area = float(ann_cfg.get("min_box_area", 1e-5))
    clip_oob = bool(ann_cfg.get("clip_out_of_bounds", True))
    sig_clip = float(ann_cfg.get("significant_clip_delta", 0.02))
    neg_ratio = float(ann_cfg.get("max_negative_to_positive_ratio", 0.30))
    seed = int(ann_cfg.get("seed", 42))

    target_filenames = set(df["filename"].astype(str).tolist())
    md_by_file, md_load_stats = load_train_megadetector_entries(
        cfg.megadetector_path,
        target_filenames=target_filenames,
        train_prefix=cfg.dataset["dataset"].get("train_prefix", "train/"),
    )

    object_rows: list[dict[str, Any]] = []
    audit = {
        "total_boxes_seen": 0,
        "animal_boxes_seen": 0,
        "person_boxes_excluded": 0,
        "vehicle_boxes_excluded": 0,
        "low_conf_animal_boxes_excluded": 0,
        "invalid_boxes_rejected": 0,
        "clipped_boxes": 0,
        "significant_clipped_boxes": 0,
        "images_missing_md_entry": 0,
    }

    num_dets_col: list[int] = []
    num_valid_col: list[int] = []
    max_conf_col: list[float | None] = []
    ann_source_col: list[str] = []
    review_status_col: list[str] = []
    elig_col: list[str] = []
    reject_col: list[str] = []

    for row in df.itertuples(index=False):
        fname = str(row.filename)
        entry = md_by_file.get(fname)
        if entry is None:
            audit["images_missing_md_entry"] += 1
            dets = []
            max_det_conf: float | None = None
        else:
            dets = entry.get("detections") or []
            try:
                max_det_conf = float(entry.get("max_detection_conf")) if entry.get("max_detection_conf") is not None else None
            except (TypeError, ValueError):
                max_det_conf = None

        num_dets_col.append(len(dets))
        max_conf_col.append(max_det_conf)

        valid_animal_boxes: list[tuple[ConvertedBox, float]] = []
        max_animal_conf = 0.0

        for det in dets:
            audit["total_boxes_seen"] += 1
            det_cat = str(det.get("category", "")).strip()
            try:
                conf = float(det.get("conf", 0.0))
            except (TypeError, ValueError):
                conf = 0.0

            if det_cat == person_cat:
                audit["person_boxes_excluded"] += 1
                continue
            if det_cat == vehicle_cat:
                audit["vehicle_boxes_excluded"] += 1
                continue
            if det_cat != animal_cat:
                continue

            audit["animal_boxes_seen"] += 1
            max_animal_conf = max(max_animal_conf, conf)
            if conf < min_conf:
                audit["low_conf_animal_boxes_excluded"] += 1
                continue

            conv, box_status = validate_and_convert_bbox(
                det.get("bbox", []),
                min_side=min_side,
                min_area=min_area,
                clip_out_of_bounds=clip_oob,
                significant_clip_delta=sig_clip,
            )
            if conv is None:
                audit["invalid_boxes_rejected"] += 1
                continue
            if conv.clipped:
                audit["clipped_boxes"] += 1
            if conv.significant_clip:
                audit["significant_clipped_boxes"] += 1
            valid_animal_boxes.append((conv, conf))

        num_valid_col.append(len(valid_animal_boxes))

        # Preserve prior preprocessing exclusions (missing, corrupt, rare, multi-species, etc.)
        prev_elig = str(row.eligibility_status)
        prev_reason = "" if pd.isna(row.rejection_reason) else str(row.rejection_reason)
        map_status = str(row.species_mapping_status)

        if prev_elig == "excluded":
            ann_source_col.append("none")
            review_status_col.append("excluded_preprocessing")
            elig_col.append("excluded")
            reject_col.append(prev_reason)
            continue

        if map_status == "empty":
            if max_animal_conf >= empty_reject_conf:
                ann_source_col.append("megadetector_conflict")
                review_status_col.append("needs_review_empty_conflict")
                elig_col.append("excluded")
                reject_col.append(f"empty_has_animal_det_conf>={empty_reject_conf}")
            else:
                ann_source_col.append("empty_verified_by_md")
                review_status_col.append("pseudo_label")
                elig_col.append("eligible_negative")
                reject_col.append("")
            continue

        # Target mapped single-species image
        if len(valid_animal_boxes) == 0:
            ann_source_col.append("missing_animal_box")
            review_status_col.append("needs_review_missing_box")
            elig_col.append("excluded")
            reject_col.append("no_valid_animal_box_above_threshold")
            continue

        if mode == "conservative" and len(valid_animal_boxes) > 1:
            # Flag multi-box images for manual review in conservative mode, while still recording boxes
            ann_source_col.append("megadetector_pseudo_label_multibox")
            review_status_col.append("needs_review_multi_box")
            elig_col.append("flagged_review")
            reject_col.append("conservative_mode_multi_animal_boxes")
        else:
            src = "megadetector_pseudo_label" if len(valid_animal_boxes) == 1 else "megadetector_provisional_multibox"
            ann_source_col.append(src)
            review_status_col.append("pseudo_label")
            elig_col.append("eligible_positive")
            reject_col.append("")

        class_id = int(row.mapped_class_id)
        species_name = str(row.mapped_species_name)
        for box_idx, (conv, conf) in enumerate(valid_animal_boxes):
            object_rows.append(
                {
                    "image_id": row.image_id,
                    "filename": fname,
                    "class_id": class_id,
                    "species_name": species_name,
                    "confidence": round(conf, 6),
                    "x_min": conv.x_min,
                    "y_min": conv.y_min,
                    "width": conv.width,
                    "height": conv.height,
                    "x_center": conv.x_center,
                    "y_center": conv.y_center,
                    "clipped": conv.clipped,
                    "clip_delta": conv.clip_delta,
                    "significant_clip": conv.significant_clip,
                    "box_index": box_idx,
                    "annotation_source": ann_source_col[-1],
                    "annotation_review_status": review_status_col[-1],
                    "box_eligible": elig_col[-1] == "eligible_positive",
                }
            )

    df["num_detections"] = num_dets_col
    df["num_valid_boxes"] = num_valid_col
    df["max_detection_confidence"] = max_conf_col
    df["annotation_source"] = ann_source_col
    df["annotation_review_status"] = review_status_col
    df["eligibility_status"] = elig_col
    df["rejection_reason"] = reject_col

    # Apply configurable negative-to-positive ratio cap deterministically
    pos_count = int((df["eligibility_status"] == "eligible_positive").sum())
    neg_indices = df.index[df["eligibility_status"] == "eligible_negative"].tolist()
    max_neg = int(round(pos_count * neg_ratio)) if pos_count > 0 else len(neg_indices)
    if neg_ratio >= 0.0 and len(neg_indices) > max_neg:
        rng = np.random.default_rng(seed)
        chosen = set(rng.choice(neg_indices, size=max_neg, replace=False).tolist())
        for idx in neg_indices:
            if idx not in chosen:
                df.at[idx, "eligibility_status"] = "excluded_negative_cap"
                df.at[idx, "rejection_reason"] = f"negative_ratio_cap:{neg_ratio}"

    obj_df = pd.DataFrame(object_rows)
    obj_csv = cfg.metadata_dir / "object_annotations.csv"
    obj_df.to_csv(obj_csv, index=False)

    df.to_csv(master_csv, index=False)
    df[df["eligibility_status"].isin(["eligible_positive", "eligible_negative"])].to_csv(
        cfg.metadata_dir / "eligible_images.csv", index=False
    )
    df[~df["eligibility_status"].isin(["eligible_positive", "eligible_negative"])].to_csv(
        cfg.metadata_dir / "rejected_images.csv", index=False
    )

    summary = {
        "pseudo_label_mode": mode,
        "min_confidence": min_conf,
        "empty_reject_animal_confidence": empty_reject_conf,
        "max_negative_to_positive_ratio": neg_ratio,
        "megadetector_load_stats": md_load_stats,
        "box_audit": audit,
        "eligibility_counts": df["eligibility_status"].value_counts().to_dict(),
        "total_object_annotations": len(obj_df),
        "eligible_object_annotations": int(obj_df["box_eligible"].sum()) if not obj_df.empty else 0,
    }
    write_json(cfg.metadata_dir / "annotation_summary.json", summary)
    write_json(cfg.reports_dir / "annotation_summary.json", summary)
    logger.info(
        "Annotation processing complete (%s mode): %s",
        mode,
        summary["eligibility_counts"],
    )
    return summary
