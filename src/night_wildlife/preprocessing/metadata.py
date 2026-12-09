"""Metadata parsing and joining for iWildCam 2022 annotations and optional GPS data."""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from night_wildlife.common.io_utils import read_json, stream_json_array

logger = logging.getLogger(__name__)


def parse_categories(annotations_path: Path) -> dict[int, str]:
    """Read categories mapping {category_id: category_name} from train annotations JSON."""
    categories: dict[int, str] = {}
    for item in stream_json_array(annotations_path, key="categories"):
        if not isinstance(item, dict) or "id" not in item:
            continue
        try:
            cid = int(item["id"])
        except (TypeError, ValueError):
            continue
        name = str(item.get("name", f"unknown_{cid}")).strip()
        categories[cid] = name
    return categories


def parse_annotations(
    annotations_path: Path,
) -> tuple[dict[str, list[int]], dict[str, int], dict[str, int]]:
    """Stream annotations array and group category IDs per image_id without overwriting.

    Returns:
        image_to_categories: {image_id: [category_id, ...]} preserving unique category IDs per image
        raw_annotation_counts: {image_id: total annotation entries seen}
        audit_stats: counts of malformed or duplicate annotation entries
    """
    image_to_categories: dict[str, list[int]] = defaultdict(list)
    seen_pairs: set[tuple[str, int]] = set()
    raw_annotation_counts: dict[str, int] = defaultdict(int)
    audit_stats = {
        "total_annotations_read": 0,
        "malformed_annotations": 0,
        "duplicate_image_category_pairs": 0,
    }

    for ann in stream_json_array(annotations_path, key="annotations"):
        audit_stats["total_annotations_read"] += 1
        if not isinstance(ann, dict):
            audit_stats["malformed_annotations"] += 1
            continue
        img_id = ann.get("image_id")
        cat_id = ann.get("category_id")
        if img_id is None or cat_id is None:
            audit_stats["malformed_annotations"] += 1
            continue
        try:
            img_id_str = str(img_id).strip()
            cat_id_int = int(cat_id)
        except (TypeError, ValueError):
            audit_stats["malformed_annotations"] += 1
            continue
        if not img_id_str:
            audit_stats["malformed_annotations"] += 1
            continue

        raw_annotation_counts[img_id_str] += 1
        pair = (img_id_str, cat_id_int)
        if pair in seen_pairs:
            audit_stats["duplicate_image_category_pairs"] += 1
        else:
            seen_pairs.add(pair)
            image_to_categories[img_id_str].append(cat_id_int)

    return dict(image_to_categories), dict(raw_annotation_counts), audit_stats


def parse_images_metadata(
    annotations_path: Path,
    train_images_dir: Path,
    limit: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load iWildCam image metadata, join categories and annotations safely."""
    if not annotations_path.exists():
        raise FileNotFoundError(f"Train annotations file not found: {annotations_path}")

    categories = parse_categories(annotations_path)
    img_to_cats, raw_counts, ann_audit = parse_annotations(annotations_path)

    rows: list[dict[str, Any]] = []
    seen_image_ids: dict[str, int] = defaultdict(int)
    seen_filenames: dict[str, int] = defaultdict(int)
    malformed_images = 0
    total_images_read = 0

    for img in stream_json_array(annotations_path, key="images"):
        total_images_read += 1
        if not isinstance(img, dict) or not img.get("id") or not img.get("file_name"):
            malformed_images += 1
            continue

        img_id = str(img["id"]).strip()
        file_name = str(img["file_name"]).strip()
        seen_image_ids[img_id] += 1
        seen_filenames[file_name] += 1

        cat_ids = img_to_cats.get(img_id, [])
        species_names = [categories.get(c, f"category_{c}") for c in cat_ids]

        rows.append(
            {
                "image_id": img_id,
                "filename": file_name,
                "original_image_path": str((train_images_dir / file_name)),
                "original_category_ids": ";".join(str(c) for c in cat_ids),
                "original_species_names": ";".join(species_names),
                "num_raw_annotations": raw_counts.get(img_id, 0),
                "num_unique_categories": len(cat_ids),
                "datetime": str(img.get("datetime", "") or "").strip(),
                "location": str(img.get("location", "") if img.get("location") is not None else "").strip(),
                "sub_location": str(img.get("sub_location", "") if img.get("sub_location") is not None else "").strip(),
                "sequence_id": str(img.get("seq_id", "") or "").strip(),
                "sequence_frame_number": img.get("seq_frame_num"),
                "seq_num_frames": img.get("seq_num_frames"),
                "metadata_width": img.get("width"),
                "metadata_height": img.get("height"),
                "duplicate_image_id_flag": seen_image_ids[img_id] > 1,
                "duplicate_filename_flag": seen_filenames[file_name] > 1,
            }
        )
        if limit is not None and len(rows) >= limit:
            break

    df = pd.DataFrame(rows)
    if not df.empty:
        # Mark all occurrences of duplicate IDs / filenames, not just later ones
        id_counts = df["image_id"].value_counts()
        fn_counts = df["filename"].value_counts()
        df["duplicate_image_id_flag"] = df["image_id"].map(id_counts) > 1
        df["duplicate_filename_flag"] = df["filename"].map(fn_counts) > 1

    audit = {
        **ann_audit,
        "total_images_read": total_images_read,
        "valid_image_records": len(df),
        "malformed_image_records": malformed_images,
        "num_categories": len(categories),
        "duplicate_image_ids_count": int(df["duplicate_image_id_flag"].sum()) if not df.empty else 0,
        "duplicate_filenames_count": int(df["duplicate_filename_flag"].sum()) if not df.empty else 0,
        "images_without_annotations": int((df["num_unique_categories"] == 0).sum()) if not df.empty else 0,
    }
    return df, audit


def inspect_gps_locations(gps_path: Path) -> dict[str, Any]:
    """Inspect optional gps_locations.json safely without assuming schema."""
    if not gps_path.exists():
        return {"available": False, "reason": "file_not_found", "path": str(gps_path)}

    try:
        data = read_json(gps_path)
    except Exception as exc:
        return {"available": False, "reason": f"parse_error: {exc}", "path": str(gps_path)}

    if isinstance(data, dict):
        sample_keys = list(data.keys())[:5]
        sample_val = data[sample_keys[0]] if sample_keys else None
        return {
            "available": True,
            "top_level_type": "dict",
            "num_entries": len(data),
            "sample_keys": sample_keys,
            "sample_value_type": type(sample_val).__name__,
            "usable_for_solar": isinstance(sample_val, dict)
            and any(k in sample_val for k in ("latitude", "lat"))
            and any(k in sample_val for k in ("longitude", "lon", "lng")),
        }
    if isinstance(data, list):
        sample_item = data[0] if data else None
        return {
            "available": True,
            "top_level_type": "list",
            "num_entries": len(data),
            "sample_item_keys": list(sample_item.keys()) if isinstance(sample_item, dict) else None,
            "usable_for_solar": isinstance(sample_item, dict)
            and any(k in sample_item for k in ("latitude", "lat"))
            and any(k in sample_item for k in ("longitude", "lon", "lng")),
        }
    return {"available": False, "reason": f"unexpected_type_{type(data).__name__}"}
