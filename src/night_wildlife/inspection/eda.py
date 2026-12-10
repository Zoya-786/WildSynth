"""Dataset inspection, exploratory data analysis (EDA), plots, and contact sheets."""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageDraw

from night_wildlife.common.config import ProjectConfig
from night_wildlife.common.io_utils import ensure_dir, stream_json_array, write_json
from night_wildlife.preprocessing.metadata import parse_categories, parse_images_metadata

logger = logging.getLogger(__name__)


def _try_import_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except ImportError:
        logger.warning("matplotlib not installed; skipping EDA plot generation.")
        return None


def inspect_megadetector_summary(
    md_path: Path, train_prefix: str = "train/", limit: int | None = None
) -> dict[str, Any]:
    """Stream MegaDetector JSON to compute entry, category, confidence, and box area stats."""
    if not md_path.exists():
        return {"available": False, "path": str(md_path)}

    total_entries = 0
    train_entries = 0
    test_entries = 0
    cat_counts: Counter[str] = Counter()
    confs: list[float] = []
    areas: list[float] = []
    boxes_per_train_img: list[int] = []

    for entry in stream_json_array(md_path, key="images"):
        total_entries += 1
        rel_file = str(entry.get("file", ""))
        is_train = rel_file.startswith(train_prefix)
        if is_train:
            train_entries += 1
        else:
            test_entries += 1

        dets = entry.get("detections") or []
        if is_train:
            boxes_per_train_img.append(len(dets))
        for det in dets:
            cat = str(det.get("category", "unknown"))
            cat_counts[cat] += 1
            try:
                confs.append(float(det.get("conf", 0.0)))
                bbox = det.get("bbox", [])
                if len(bbox) == 4:
                    areas.append(float(bbox[2]) * float(bbox[3]))
            except (TypeError, ValueError):
                continue

        if limit is not None and total_entries >= limit:
            break

    return {
        "available": True,
        "total_entries": total_entries,
        "train_entries": train_entries,
        "non_train_entries": test_entries,
        "detection_category_counts": dict(cat_counts),
        "mean_confidence": round(sum(confs) / len(confs), 4) if confs else None,
        "mean_bbox_area": round(sum(areas) / len(areas), 5) if areas else None,
        "mean_boxes_per_train_entry": (
            round(sum(boxes_per_train_img) / len(boxes_per_train_img), 3)
            if boxes_per_train_img
            else None
        ),
        "sample_confidences": confs[:5000],
        "sample_areas": areas[:5000],
    }


def run_inspection_and_eda(cfg: ProjectConfig, limit: int | None = None) -> dict[str, Any]:
    """Generate comprehensive EDA summaries (CSV, JSON), plots, and contact sheets."""
    cfg.ensure_output_dirs()
    eda_dir = ensure_dir(cfg.reports_dir / "eda")
    plots_dir = ensure_dir(eda_dir / "plots")
    sheets_dir = ensure_dir(eda_dir / "contact_sheets")

    master_csv = cfg.metadata_dir / "master_metadata.csv"
    if master_csv.exists():
        logger.info("Using preprocessed master metadata at %s", master_csv)
        df = pd.read_csv(master_csv, dtype={"image_id": str, "location": str, "sequence_id": str})
        meta_audit: dict[str, Any] = {"source": "master_metadata.csv"}
    else:
        logger.info("Master metadata not found; inspecting raw annotations JSON directly.")
        df, meta_audit = parse_images_metadata(
            cfg.train_annotations_path, cfg.train_images_dir, limit=limit
        )
        df["file_exists"] = df["original_image_path"].map(lambda p: Path(p).exists())

    categories = parse_categories(cfg.train_annotations_path)
    test_info = cfg.raw_root / cfg.dataset["dataset"].get(
        "test_information_file", "metadata/iwildcam2022_test_information.json",
    )
    official_test_count = sum(1 for _ in stream_json_array(test_info, "images")) if test_info.is_file() else None
    md_summary = inspect_megadetector_summary(
        cfg.megadetector_path,
        train_prefix=cfg.dataset["dataset"].get("train_prefix", "train/"),
        limit=limit,
    )

    # Species-wise unique image counts (avoid double counting repeated annotations)
    species_records: list[dict[str, Any]] = []
    if not df.empty:
        sp_img_sets: dict[int, set[str]] = {}
        sp_night_sets: dict[int, set[str]] = {}
        sp_loc_sets: dict[int, set[str]] = {}
        sp_sequence_sets: dict[int, set[str]] = {}
        sp_boxes: Counter[int] = Counter()
        has_illum = "is_night" in df.columns
        for row in df.itertuples(index=False):
            cats = [] if pd.isna(row.original_category_ids) else [
                int(c) for c in str(row.original_category_ids).split(";") if c
            ]
            for cid in set(cats):
                sp_img_sets.setdefault(cid, set()).add(str(row.image_id))
                if has_illum and bool(row.is_night):
                    sp_night_sets.setdefault(cid, set()).add(str(row.image_id))
                if pd.notna(row.location) and str(row.location):
                    sp_loc_sets.setdefault(cid, set()).add(str(row.location))
                if pd.notna(row.sequence_id) and str(row.sequence_id):
                    sp_sequence_sets.setdefault(cid, set()).add(str(row.sequence_id))
                if len(cats) == 1 and getattr(row, "eligibility_status", "") == "eligible_positive":
                    sp_boxes[cid] += int(row.num_valid_boxes)

        for cid, img_set in sorted(sp_img_sets.items(), key=lambda kv: -len(kv[1])):
            species_records.append(
                {
                    "category_id": cid,
                    "category_name": categories.get(cid, f"category_{cid}"),
                    "unique_images": len(img_set),
                    "night_images": len(sp_night_sets.get(cid, set())),
                    "unique_locations": len(sp_loc_sets.get(cid, set())),
                    "unique_sequences": len(sp_sequence_sets.get(cid, set())),
                    "eligible_boxes": sp_boxes[cid],
                }
            )

    species_df = pd.DataFrame(species_records)
    species_df.to_csv(eda_dir / "species_distribution.csv", index=False)

    # Resolution & location summaries
    w_col = "width" if "width" in df.columns else "metadata_width"
    h_col = "height" if "height" in df.columns else "metadata_height"
    resolutions = {}
    if not df.empty and w_col in df.columns and h_col in df.columns:
        res_series = df[w_col].astype(str) + "x" + df[h_col].astype(str)
        resolutions = res_series.value_counts().head(20).to_dict()

    loc_counts = df["location"].value_counts().to_dict() if not df.empty else {}
    seq_counts = df["sequence_id"].nunique() if not df.empty else 0

    mask_files = []
    if cfg.instance_masks_dir.exists():
        mask_files = [p.name for p in cfg.instance_masks_dir.iterdir() if p.is_file()]

    summary = {
        "metadata_audit": meta_audit,
        "total_unique_images": int(df["image_id"].nunique()) if not df.empty else 0,
        "total_rows": len(df),
        "total_categories_in_json": len(categories),
        "official_unlabeled_test_images": official_test_count,
        "available_images": int(df["file_exists"].sum()) if "file_exists" in df.columns else None,
        "missing_images": int((~df["file_exists"]).sum()) if "file_exists" in df.columns else None,
        "unique_camera_locations": int(df["location"].nunique()) if not df.empty else 0,
        "unique_sequences": int(seq_counts),
        "empty_images_count": int(
            (df["original_category_ids"].astype(str) == "0").sum()
        ) if not df.empty else 0,
        "top_resolutions": resolutions,
        "top_locations": dict(list(loc_counts.items())[:20]),
        "illumination_distribution": (
            df["illumination_type"].value_counts().to_dict()
            if "illumination_type" in df.columns
            else {}
        ),
        "timestamp_condition_distribution": (
            df["timestamp_condition"].value_counts().to_dict()
            if "timestamp_condition" in df.columns
            else {}
        ),
        "megadetector_summary": {
            k: v for k, v in md_summary.items() if not k.startswith("sample_")
        },
        "instance_masks_dir_exists": cfg.instance_masks_dir.exists(),
        "instance_masks_file_count": len(mask_files),
    }

    write_json(eda_dir / "eda_summary.json", summary)

    eda_cfg = cfg.preprocessing.get("eda", {})
    if eda_cfg.get("generate_plots", True):
        _generate_eda_plots(df, species_df, md_summary, plots_dir)
    if eda_cfg.get("generate_contact_sheets", True) and not df.empty:
        _generate_contact_sheets(
            df,
            sheets_dir,
            max_per_group=int(eda_cfg.get("contact_sheet_samples_per_group", 12)),
        )

    logger.info("EDA outputs written to %s", eda_dir)
    return summary


def _generate_eda_plots(
    df: pd.DataFrame,
    species_df: pd.DataFrame,
    md_summary: dict[str, Any],
    plots_dir: Path,
) -> None:
    plt = _try_import_matplotlib()
    if plt is None:
        return

    if not species_df.empty:
        top = species_df.head(20)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(top["category_name"][::-1], top["unique_images"][::-1])
        ax.set_title("Top Species Distribution (Unique Images)")
        ax.set_xlabel("Unique Images")
        fig.tight_layout()
        fig.savefig(plots_dir / "species_distribution.png", dpi=150)
        plt.close(fig)

    if "illumination_type" in df.columns and not df.empty:
        counts = df["illumination_type"].value_counts()
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(counts.index.astype(str), counts.values)
        ax.set_title("Illumination Type Distribution")
        ax.set_ylabel("Images")
        plt.xticks(rotation=30, ha="right")
        fig.tight_layout()
        fig.savefig(plots_dir / "illumination_distribution.png", dpi=150)
        plt.close(fig)

    if "brightness_mean" in df.columns and df["brightness_mean"].dropna().shape[0] > 0:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(df["brightness_mean"].dropna(), bins=40)
        ax.set_title("Mean Brightness Distribution (0-255)")
        ax.set_xlabel("Mean Grayscale Brightness")
        ax.set_ylabel("Images")
        fig.tight_layout()
        fig.savefig(plots_dir / "brightness_distribution.png", dpi=150)
        plt.close(fig)

    confs = md_summary.get("sample_confidences") or []
    if confs:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(confs, bins=30)
        ax.set_title("MegaDetector Confidence Distribution (Sample)")
        ax.set_xlabel("Confidence")
        fig.tight_layout()
        fig.savefig(plots_dir / "megadetector_confidence.png", dpi=150)
        plt.close(fig)


def _generate_contact_sheets(
    df: pd.DataFrame, sheets_dir: Path, max_per_group: int = 12
) -> None:
    """Create small JPEG contact sheets grouped by illumination_type if available."""
    group_col = "illumination_type" if "illumination_type" in df.columns else None
    groups = (
        [(str(k), g) for k, g in df.groupby(group_col)]
        if group_col
        else [("sample_all", df)]
    )

    thumb_w, thumb_h = 240, 160
    cols = 4
    for group_name, grp in groups:
        valid = grp[grp.get("file_exists", True) == True].head(max_per_group)
        if valid.empty:
            continue
        rows = (len(valid) + cols - 1) // cols
        canvas = Image.new("RGB", (cols * thumb_w, rows * thumb_h), color=(20, 20, 20))
        draw = ImageDraw.Draw(canvas)
        for idx, row in enumerate(valid.itertuples(index=False)):
            effective = getattr(row, "effective_image_path", "")
            img_path = Path(effective if pd.notna(effective) and effective else row.original_image_path)
            if not img_path.exists():
                continue
            try:
                with Image.open(img_path) as im:
                    im_rgb = im.convert("RGB")
                    im_rgb.thumbnail((thumb_w, thumb_h))
                    r, c = divmod(idx, cols)
                    canvas.paste(im_rgb, (c * thumb_w, r * thumb_h))
                    label = f"{getattr(row, 'mapped_species_name', '') or getattr(row, 'original_species_names', '')}"[:24]
                    draw.text((c * thumb_w + 4, r * thumb_h + 4), label, fill=(255, 255, 0))
            except Exception:
                continue
        safe_name = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in group_name)
        canvas.save(sheets_dir / f"contact_sheet_{safe_name}.jpg", quality=85)
