"""Runtime inspection and safe association of iWildCam instance masks."""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from night_wildlife.common.config import ProjectConfig
from night_wildlife.common.io_utils import write_json

logger = logging.getLogger(__name__)


def _discover_mask_lookup(
    masks_dir: Path,
    df: pd.DataFrame,
    explicit_pattern: str | None = None,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Inspect instance-masks/ safely and discover how mask filenames map to images."""
    if not masks_dir.exists() or not masks_dir.is_dir():
        return {}, {"available": False, "reason": "instance_masks_dir_not_found", "path": str(masks_dir)}

    mask_files = [p for p in masks_dir.iterdir() if p.is_file()]
    ext_counts = Counter(p.suffix.lower() for p in mask_files)
    sample_names = [p.name for p in sorted(mask_files)[:10]]

    if not mask_files:
        return {}, {
            "available": True,
            "total_mask_files": 0,
            "extensions": {},
            "sample_filenames": [],
            "discovered_pattern": None,
        }

    # Explicit pattern takes priority
    if explicit_pattern:
        lookup: dict[str, Path] = {}
        file_map = {p.name: p for p in mask_files}
        for row in df.itertuples(index=False):
            stem = Path(str(row.filename)).stem
            candidate = explicit_pattern.format(
                image_id=str(row.image_id),
                filename=str(row.filename),
                stem=stem,
            )
            if candidate in file_map:
                lookup[str(row.image_id)] = file_map[candidate]
        return lookup, {
            "available": True,
            "total_mask_files": len(mask_files),
            "extensions": dict(ext_counts),
            "sample_filenames": sample_names,
            "discovered_pattern": explicit_pattern,
            "matched_images": len(lookup),
        }

    # Auto-discover from common conventions safely
    by_name = {p.name: p for p in mask_files}
    by_stem = {p.stem: p for p in mask_files}

    id_matches = sum(1 for iid in df["image_id"].astype(str) if iid in by_stem)
    fn_stem_matches = sum(1 for fn in df["filename"].astype(str) if Path(fn).stem in by_stem)
    mask_suffix_matches = sum(1 for iid in df["image_id"].astype(str) if f"{iid}_mask" in by_stem)

    best_mode = None
    best_count = max(id_matches, fn_stem_matches, mask_suffix_matches)
    lookup = {}
    if best_count > 0:
        if id_matches == best_count:
            best_mode = "{image_id}.<ext>"
            for iid in df["image_id"].astype(str):
                if iid in by_stem:
                    lookup[iid] = by_stem[iid]
        elif fn_stem_matches == best_count:
            best_mode = "{filename_stem}.<ext>"
            for row in df.itertuples(index=False):
                st = Path(str(row.filename)).stem
                if st in by_stem:
                    lookup[str(row.image_id)] = by_stem[st]
        else:
            best_mode = "{image_id}_mask.<ext>"
            for iid in df["image_id"].astype(str):
                if f"{iid}_mask" in by_stem:
                    lookup[iid] = by_stem[f"{iid}_mask"]

    return lookup, {
        "available": True,
        "total_mask_files": len(mask_files),
        "extensions": dict(ext_counts),
        "sample_filenames": sample_names,
        "discovered_pattern": best_mode,
        "matched_images": len(lookup),
        "note": (
            "Pattern auto-discovered safely."
            if best_mode
            else "Could not safely infer mask naming convention; set masks.filename_pattern in configs/preprocessing.yaml."
        ),
    }


def _compute_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def inspect_and_associate_masks(cfg: ProjectConfig) -> dict[str, Any]:
    """Inspect instance-masks/, validate readability & dimensions, and associate to metadata."""
    master_csv = cfg.metadata_dir / "master_metadata.csv"
    if not master_csv.exists():
        raise FileNotFoundError(f"Master metadata not found at {master_csv}.")

    df = pd.read_csv(master_csv, dtype={"image_id": str, "location": str, "sequence_id": str})
    mask_cfg = cfg.preprocessing.get("masks", {})
    if not mask_cfg.get("enabled", True):
        return {"enabled": False}

    lookup, discovery_info = _discover_mask_lookup(
        cfg.instance_masks_dir,
        df,
        explicit_pattern=mask_cfg.get("filename_pattern"),
    )

    obj_csv = cfg.metadata_dir / "object_annotations.csv"
    obj_df = pd.read_csv(obj_csv, dtype={"image_id": str}) if obj_csv.exists() else pd.DataFrame()
    boxes_by_img: dict[str, list[tuple[float, float, float, float]]] = {}
    if not obj_df.empty:
        for r in obj_df.itertuples(index=False):
            boxes_by_img.setdefault(str(r.image_id), []).append(
                (float(r.x_min), float(r.y_min), float(r.width), float(r.height))
            )

    max_inspect = int(mask_cfg.get("max_inspect_samples", 500))
    compare_boxes = bool(mask_cfg.get("compare_to_boxes", True))

    mask_avail: list[bool] = []
    mask_paths: list[str] = []
    readable_count = 0
    unreadable_count = 0
    dim_mismatch_count = 0
    instance_counts: list[int] = []
    ious: list[float] = []
    inspected = 0

    for row in df.itertuples(index=False):
        iid = str(row.image_id)
        mpath = lookup.get(iid)
        if mpath is None:
            mask_avail.append(False)
            mask_paths.append("")
            continue

        mask_avail.append(True)
        mask_paths.append(str(mpath))

        if inspected < max_inspect:
            inspected += 1
            try:
                with Image.open(mpath) as m_img:
                    mw, mh = m_img.size
                    arr = np.asarray(m_img)
                readable_count += 1
                img_w = row.width if pd.notna(row.width) else None
                img_h = row.height if pd.notna(row.height) else None
                if img_w and img_h and (int(mw) != int(img_w) or int(mh) != int(img_h)):
                    dim_mismatch_count += 1

                if arr.ndim == 3:
                    arr_2d = arr[:, :, 0]
                else:
                    arr_2d = arr
                uniq = np.unique(arr_2d)
                fg_ids = [int(v) for v in uniq if int(v) != 0]
                instance_counts.append(len(fg_ids))

                if compare_boxes and fg_ids and iid in boxes_by_img:
                    for fg_id in fg_ids:
                        ys, xs = np.where(arr_2d == fg_id)
                        if xs.size == 0 or ys.size == 0:
                            continue
                        mx1 = float(xs.min()) / float(mw)
                        my1 = float(ys.min()) / float(mh)
                        mw_n = float(xs.max() - xs.min() + 1) / float(mw)
                        mh_n = float(ys.max() - ys.min() + 1) / float(mh)
                        best_iou = max(_compute_iou((mx1, my1, mw_n, mh_n), b) for b in boxes_by_img[iid])
                        ious.append(best_iou)
            except Exception:
                unreadable_count += 1

    df["mask_available"] = mask_avail
    df["mask_path"] = mask_paths
    df.to_csv(master_csv, index=False)

    # Also refresh eligible/rejected CSVs so they carry mask columns
    df[df["eligibility_status"].isin(["eligible_positive", "eligible_negative"])].to_csv(
        cfg.metadata_dir / "eligible_images.csv", index=False
    )
    df[~df["eligibility_status"].isin(["eligible_positive", "eligible_negative"])].to_csv(
        cfg.metadata_dir / "rejected_images.csv", index=False
    )

    by_species = df[df["mask_available"]].groupby("mapped_species_name", dropna=False)["image_id"].count().to_dict()
    by_illum = df[df["mask_available"]].groupby("illumination_type", dropna=False)["image_id"].count().to_dict()

    report = {
        "discovery": discovery_info,
        "total_images_with_mask": int(sum(mask_avail)),
        "inspected_samples": inspected,
        "readable_masks": readable_count,
        "unreadable_masks": unreadable_count,
        "dimension_mismatches": dim_mismatch_count,
        "mean_instances_per_mask": round(float(np.mean(instance_counts)), 3) if instance_counts else None,
        "mean_mask_to_md_box_iou": round(float(np.mean(ious)), 4) if ious else None,
        "masks_by_mapped_species": {str(k): int(v) for k, v in by_species.items()},
        "masks_by_illumination": {str(k): int(v) for k, v in by_illum.items()},
    }
    write_json(cfg.metadata_dir / "mask_inspection_report.json", report)
    write_json(cfg.reports_dir / "mask_inspection_report.json", report)
    logger.info("Mask inspection complete: %d matched masks", report["total_images_with_mask"])
    return report
