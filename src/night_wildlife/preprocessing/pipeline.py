"""Memory-efficient, resumable preprocessing pipeline for the full annotated dataset."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from night_wildlife.common.config import ProjectConfig, compute_dict_fingerprint
from night_wildlife.common.io_utils import ensure_dir, write_json
from night_wildlife.common.species import SpeciesMapping, build_species_mapping
from night_wildlife.preprocessing.duplicates import (
    assign_duplicate_groups,
    compute_dhash,
    compute_file_hash,
)
from night_wildlife.preprocessing.illumination import (
    EXIF_TAGS,
    FEATURE_VERSION,
    PixelQualityStats,
    classify_timestamp_condition,
    compute_pixel_quality_stats,
    preliminary_predictions,
)
from night_wildlife.preprocessing.integrity import verify_single_image
from night_wildlife.preprocessing.metadata import inspect_gps_locations, parse_images_metadata

logger = logging.getLogger(__name__)


def _process_single_record(
    record: dict[str, Any],
    prep_cfg: dict[str, Any],
    repaired_dir: Path,
) -> dict[str, Any]:
    """Process integrity, hashes, pixel quality, and illumination for one image record."""
    img_path = Path(record["original_image_path"])
    integ_cfg = prep_cfg.get("integrity", {})
    dup_cfg = prep_cfg.get("duplicates", {})
    illum_cfg = prep_cfg.get("illumination", {})
    rt_cfg = prep_cfg.get("runtime", {})

    px = PixelQualityStats()

    def capture(image):
        nonlocal px
        px = compute_pixel_quality_stats(
            image,
            thumbnail_max_side=int(rt_cfg.get("thumbnail_max_side", 256)),
            dark_pixel_threshold=int(illum_cfg.get("dark_pixel_threshold", 40)),
            grayscale_diff_threshold=float(illum_cfg.get("grayscale_channel_diff_threshold", 5.0)),
            brightness_thresholds=illum_cfg.get("brightness_thresholds", {}),
            compute_blur=bool(illum_cfg.get("compute_blur_score", True)),
            very_dark_pixel_threshold=int(illum_cfg.get("very_dark_pixel_threshold", 20)),
            bright_pixel_threshold=int(illum_cfg.get("bright_pixel_threshold", 150)),
            grayscale_min_pixel_ratio=float(illum_cfg.get("grayscale_min_pixel_ratio", 0.92)),
            grayscale_max_mean_saturation=float(illum_cfg.get("grayscale_max_mean_saturation", 0.12)),
            crop_margins=tuple(illum_cfg.get("crop_margins", (0, 0, 0, 0))),
            inspect_exif=bool(illum_cfg.get("inspect_exif", True)),
        )

    integ = verify_single_image(
        image_path=img_path,
        allowed_extensions=integ_cfg.get("allowed_extensions", [".jpg", ".jpeg", ".png"]),
        strict_decode=bool(integ_cfg.get("strict_decode", True)),
        capture_warnings=bool(integ_cfg.get("capture_decoder_warnings", True)),
        damaged_handling=str(integ_cfg.get("damaged_handling", "exclude")),
        enable_repair_copy=bool(integ_cfg.get("enable_repair_copy", False)),
        repaired_dir=repaired_dir,
        on_decoded=capture,
    )

    content_hash = ""
    perceptual_hash = ""
    if integ.file_exists and dup_cfg.get("compute_content_hash", True):
        try:
            content_hash = compute_file_hash(
                img_path, algorithm=str(dup_cfg.get("hash_algorithm", "sha256"))
            )
        except OSError:
            content_hash = ""

    usable_for_pixels = integ.integrity_status in {"valid", "truncated_warning", "repaired_copy"}
    pixel_path = Path(integ.effective_image_path) if integ.effective_image_path else img_path

    if usable_for_pixels and dup_cfg.get("enable_near_duplicate", False):
        perceptual_hash = compute_dhash(pixel_path) or ""

    ts_cfg = illum_cfg.get("timestamp", {})
    ts_condition = classify_timestamp_condition(
        record.get("datetime"),
        day_start_hour=int(ts_cfg.get("day_start_hour", 6)),
        day_end_hour=int(ts_cfg.get("day_end_hour", 18)),
        night_start_hour=int(ts_cfg.get("night_start_hour", 20)),
        night_end_hour=int(ts_cfg.get("night_end_hour", 5)),
    )

    if integ.integrity_status == "repaired_copy":
        from PIL import Image

        with Image.open(pixel_path) as image:
            capture(image)
    elif not usable_for_pixels:
        px = PixelQualityStats()

    features = asdict(px)
    extra = features.pop("extra")

    width = integ.width if integ.width is not None else record.get("metadata_width")
    height = integ.height if integ.height is not None else record.get("metadata_height")

    return {
        **record,
        "effective_image_path": integ.effective_image_path,
        "width": width,
        "height": height,
        "file_exists": integ.file_exists,
        "integrity_status": integ.integrity_status,
        "integrity_error": integ.integrity_error,
        "content_hash": content_hash,
        "perceptual_hash": perceptual_hash,
        **features,
        **{f"brightness_hist_{i}": extra.get(f"brightness_hist_{i}") for i in range(8)},
        **{f"exif_{name}": extra.get(f"exif_{name}") for name in EXIF_TAGS.values()},
        "exif_present": extra.get("exif_present", False),
        "exif_read_error": extra.get("exif_read_error", False),
        "exif_flash_fired": extra.get("exif_flash_fired"),
        "original_datetime": record.get("datetime"),
        "timestamp_condition": ts_condition,
    }


def _apply_species_mapping_and_eligibility(
    df: pd.DataFrame,
    species_mapping: SpeciesMapping,
    damaged_handling: str,
) -> pd.DataFrame:
    """Apply species mapping and initial preprocessing eligibility status."""
    out = df.copy()
    mapped_ids: list[int | None] = []
    mapped_names: list[str | None] = []
    map_statuses: list[str] = []
    elig_statuses: list[str] = []
    rejection_reasons: list[str] = []

    acceptable_integrity = {"valid"}
    if damaged_handling == "flag_only":
        acceptable_integrity.update({"truncated_warning", "repaired_copy"})
    elif damaged_handling == "repair_copy":
        acceptable_integrity.add("repaired_copy")

    for row in out.itertuples(index=False):
        raw_cats = "" if pd.isna(row.original_category_ids) else str(row.original_category_ids).strip()
        cat_list = [int(c) for c in raw_cats.split(";") if c != ""]
        cid, sp_name, map_status = species_mapping.map_category_ids(cat_list)
        mapped_ids.append(cid)
        mapped_names.append(sp_name)
        map_statuses.append(map_status)

        reasons: list[str] = []
        if not bool(row.file_exists):
            reasons.append("missing_file")
        elif str(row.integrity_status) not in acceptable_integrity:
            reasons.append(f"integrity:{row.integrity_status}")

        if bool(row.duplicate_image_id_flag):
            reasons.append("duplicate_image_id")

        if map_status in {"multi_class_ambiguous", "rare_excluded", "unmapped_species", "missing_annotation"}:
            reasons.append(f"species:{map_status}")

        if reasons:
            elig_statuses.append("excluded")
            rejection_reasons.append(";".join(reasons))
        else:
            elig_statuses.append("candidate_eligible")
            rejection_reasons.append("")

    out["mapped_class_id"] = pd.array(mapped_ids, dtype="Int64")
    out["mapped_species_name"] = mapped_names
    out["species_mapping_status"] = map_statuses
    out["eligibility_status"] = elig_statuses
    out["rejection_reason"] = rejection_reasons

    # Initialize downstream columns so master_metadata.csv has a stable schema across phases
    defaults = {
        "num_detections": 0,
        "num_valid_boxes": 0,
        "max_detection_confidence": None,
        "mask_available": False,
        "mask_path": "",
        "annotation_source": "pending",
        "annotation_review_status": "pending",
        "split": "",
    }
    for col, val in defaults.items():
        if col not in out.columns:
            out[col] = val

    return out


def run_preprocessing(
    cfg: ProjectConfig,
    limit: int | None = None,
    resume: bool | None = None,
) -> dict[str, Any]:
    """Run full incremental preprocessing and write master metadata manifests."""
    cfg.ensure_output_dirs()
    rt_cfg = cfg.preprocessing.get("runtime", {})
    eff_limit = limit if limit is not None else rt_cfg.get("limit")
    eff_resume = bool(rt_cfg.get("resume", True) if resume is None else resume)
    num_workers = min(8, max(1, int(rt_cfg.get("num_workers", 4))))
    if cfg.preprocessing.get("integrity", {}).get("enable_repair_copy", False):
        num_workers = 1  # Pillow's truncated-image decode setting is process-wide.
    chunk_size = max(1, int(rt_cfg.get("chunk_size", 2000)))

    logger.info("Parsing training metadata from %s", cfg.train_annotations_path)
    meta_df, meta_audit = parse_images_metadata(
        cfg.train_annotations_path,
        cfg.train_images_dir,
        limit=eff_limit,
    )
    gps_info = inspect_gps_locations(cfg.gps_locations_path)

    annotation_stat = cfg.train_annotations_path.stat()
    extraction_config = {key: value for key, value in cfg.preprocessing.get("illumination", {}).items()
                         if key not in {"rules", "review", "classifier"}}
    feature_signature = compute_dict_fingerprint({
        "version": FEATURE_VERSION,
        "thumbnail": rt_cfg.get("thumbnail_max_side", 256),
        "extraction": {key: value for key, value in extraction_config.items() if key != "timestamp"},
    })
    cache_key = compute_dict_fingerprint({
        "version": FEATURE_VERSION, "raw_root": str(cfg.raw_root.resolve()),
        "annotations": [annotation_stat.st_size, annotation_stat.st_mtime_ns],
        "limit": eff_limit, "chunk_size": chunk_size,
        "thumbnail": rt_cfg.get("thumbnail_max_side", 256),
        "integrity": cfg.preprocessing.get("integrity", {}),
        "duplicates": cfg.preprocessing.get("duplicates", {}),
        "extraction": extraction_config,
    })
    ckpt_dir = ensure_dir(cfg.metadata_dir / "checkpoints" / cache_key[:20])
    master_csv = cfg.metadata_dir / "master_metadata.csv"
    if master_csv.exists() and (cfg.metadata_dir / "object_annotations.csv").exists():
        raise ValueError("Preprocessing would replace annotated metadata. Use apply-illumination for new "
                         "rules/reviews, or select a new --outputs-root for feature extraction changes.")

    total_records = len(meta_df)

    processed_chunks: list[pd.DataFrame] = []
    num_chunks = (total_records + chunk_size - 1) // chunk_size

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        for chunk_idx in range(num_chunks):
            chunk_path = ckpt_dir / f"chunk_{chunk_idx:05d}.csv"
            if eff_resume and chunk_path.exists():
                chunk_df = pd.read_csv(chunk_path, dtype={"image_id": str, "location": str, "sequence_id": str})
                processed_chunks.append(chunk_df)
                continue

            start = chunk_idx * chunk_size
            end = min(total_records, start + chunk_size)
            batch = meta_df.iloc[start:end].to_dict(orient="records")
            results = list(
                tqdm(
                    executor.map(
                        lambda r: _process_single_record(r, cfg.preprocessing, cfg.repaired_images_dir),
                        batch,
                    ),
                    total=len(batch),
                    desc=f"Preprocess chunk {chunk_idx + 1}/{num_chunks}",
                    disable=total_records < 200,
                )
            )
            chunk_df = pd.DataFrame(results)
            temporary = chunk_path.with_suffix(".tmp")
            chunk_df.to_csv(temporary, index=False)
            temporary.replace(chunk_path)
            processed_chunks.append(chunk_df)

    full_df = pd.concat(processed_chunks, ignore_index=True) if processed_chunks else pd.DataFrame()

    if not full_df.empty:
        full_df["feature_signature"] = feature_signature
        full_df.drop(columns=["original_image_path", "effective_image_path"], errors="ignore").to_csv(
            cfg.metadata_dir / f"{FEATURE_VERSION}.csv", index=False,
        )
        rule_config = cfg.preprocessing.get("illumination", {}).get("rules", {})
        preliminary = preliminary_predictions(full_df, rule_config)
        snapshot = ensure_dir(cfg.metadata_dir / "illumination_versions" / preliminary["classification_version"].iloc[0])
        preliminary.assign(image_id=full_df["image_id"]).to_csv(snapshot / "labels.csv", index=False)
        full_df = pd.concat([full_df, preliminary], axis=1)
        dup_cfg = cfg.preprocessing.get("duplicates", {})
        full_df = assign_duplicate_groups(
            full_df,
            enable_near_duplicate=bool(dup_cfg.get("enable_near_duplicate", False)),
            hamming_threshold=int(dup_cfg.get("near_duplicate_hamming_threshold", 4)),
        )

        # Build species mapping (if all_eligible, compute category stats first)
        profile = cfg.classes.get("active_profile", "default")
        cat_stats_df = None
        if profile == "all_eligible":
            cat_stats_df = _compute_category_stats_for_mapping(full_df)
        species_mapping = build_species_mapping(cfg.classes, category_stats_df=cat_stats_df)
        species_mapping.save(cfg.metadata_dir)

        damaged_handling = str(cfg.preprocessing.get("integrity", {}).get("damaged_handling", "exclude"))
        full_df = _apply_species_mapping_and_eligibility(full_df, species_mapping, damaged_handling)

        full_df.to_csv(master_csv, index=False)
        full_df[full_df["eligibility_status"] != "excluded"].to_csv(
            cfg.metadata_dir / "eligible_images.csv", index=False
        )
        full_df[full_df["eligibility_status"] == "excluded"].to_csv(
            cfg.metadata_dir / "rejected_images.csv", index=False
        )
    else:
        species_mapping = build_species_mapping(cfg.classes)
        species_mapping.save(cfg.metadata_dir)
        pd.DataFrame().to_csv(master_csv, index=False)

    summary = {
        "config_fingerprint": cfg.fingerprint(),
        "metadata_audit": meta_audit,
        "gps_inspection": gps_info,
        "total_processed": len(full_df),
        "integrity_counts": full_df["integrity_status"].value_counts().to_dict() if not full_df.empty else {},
        "illumination_counts": full_df["illumination_type"].value_counts().to_dict() if not full_df.empty else {},
        "species_mapping_counts": full_df["species_mapping_status"].value_counts().to_dict() if not full_df.empty else {},
        "eligibility_counts": full_df["eligibility_status"].value_counts().to_dict() if not full_df.empty else {},
        "exact_duplicate_files": int((full_df["duplicate_group"].fillna("") != "").sum()) if not full_df.empty else 0,
        "master_metadata_csv": str(master_csv),
    }
    write_json(cfg.metadata_dir / "preprocessing_summary.json", summary)
    write_json(cfg.reports_dir / "preprocessing_summary.json", summary)
    logger.info("Preprocessing complete: %d records written to %s", len(full_df), master_csv)
    return summary


def _compute_category_stats_for_mapping(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-category image, night, location, and sequence counts for all_eligible profile."""
    rows: list[dict[str, Any]] = []
    valid_df = df[df["integrity_status"].isin(["valid", "truncated_warning", "repaired_copy"])]
    exploded: dict[int, list[Any]] = {}

    for rec in valid_df.itertuples(index=False):
        cats = [] if pd.isna(rec.original_category_ids) else [
            int(c) for c in str(rec.original_category_ids).split(";") if c
        ]
        names = str(rec.original_species_names or "").split(";")
        for cid, cname in zip(cats, names):
            exploded.setdefault(cid, []).append(
                (cname, rec.image_id, bool(rec.is_night), str(rec.location), str(rec.sequence_id))
            )

    for cid, items in exploded.items():
        img_ids = {x[1] for x in items}
        night_imgs = {x[1] for x in items if x[2]}
        locs = {x[3] for x in items if x[3]}
        seqs = {x[4] for x in items if x[4]}
        rows.append(
            {
                "category_id": cid,
                "category_name": items[0][0],
                "total_images": len(img_ids),
                "usable_annotations": len(img_ids),
                "night_images": len(night_imgs),
                "camera_locations": len(locs),
                "sequences": len(seqs),
            }
        )
    return pd.DataFrame(rows)
