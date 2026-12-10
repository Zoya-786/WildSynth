"""GAN-ready day/night domain dataset builder strictly from the frozen detector train split."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from night_wildlife.common.config import ProjectConfig
from night_wildlife.common.io_utils import ensure_dir, write_json
from night_wildlife.datasets.yolo_builder import link_or_copy_file
from night_wildlife.splitting.splitter import audit_split_leakage, verify_frozen_membership

logger = logging.getLogger(__name__)


def build_gan_ready_dataset(cfg: ProjectConfig) -> dict[str, Any]:
    """Prepare trainA (day) and trainB (night) domains strictly from frozen train_manifest.csv."""
    train_manifest = cfg.splits_dir / "train_manifest.csv"
    if not train_manifest.exists():
        raise FileNotFoundError(f"Frozen train manifest not found at {train_manifest}. Run 'split' first.")

    df = pd.read_csv(train_manifest, dtype={"image_id": str, "location": str, "sequence_id": str})
    # Strict research integrity guard: never allow val or test images into GAN training domains
    if (df["split"].astype(str) != "train").any():
        raise RuntimeError("Research integrity violation: non-train split rows found in train_manifest.csv.")
    held = [pd.read_csv(cfg.splits_dir / f"{name}_manifest.csv",
                        dtype={"image_id": str, "location": str, "sequence_id": str}).assign(split=name)
            for name in ("val", "test")]
    membership = pd.concat([df, *held], ignore_index=True)
    verify_frozen_membership(cfg.splits_dir, membership)
    if not membership["image_id"].is_unique or not audit_split_leakage(membership)["leakage_free"]:
        raise ValueError("Generation-ready inputs overlap held-out detector partitions.")

    gan_cfg = cfg.splitting.get("gan_ready", {})
    link_mode = str(gan_cfg.get("link_mode", "auto"))
    include_bg = bool(gan_cfg.get("include_backgrounds", False))
    backgrounds = df[df["eligibility_status"].eq("eligible_negative")].copy()

    if not include_bg:
        df = df[df["eligibility_status"] == "eligible_positive"].copy()

    train_a_df = df[df["final_illumination_domain"].eq("day")].copy()
    train_b_df = df[df["final_illumination_domain"].eq("night")].copy()

    gan_dir = ensure_dir(cfg.gan_ready_dir)
    for sub in ("trainA", "trainB", "manifests", "mask_metadata"):
        sub_p = gan_dir / sub
        if sub_p.exists():
            shutil.rmtree(sub_p)
        sub_p.mkdir(parents=True, exist_ok=True)

    species_dir = ensure_dir(gan_dir / "manifests" / "by_species")

    for domain_name, dom_df in (("trainA", train_a_df), ("trainB", train_b_df)):
        dom_dir = gan_dir / domain_name
        dom_paths: list[str] = []
        for row in dom_df.itertuples(index=False):
            src = Path(str(row.effective_image_path or row.original_image_path))
            dst = dom_dir / str(row.filename)
            link_or_copy_file(src, dst, mode=link_mode)
            dom_paths.append(str(dst))
        dom_df["gan_image_path"] = dom_paths
        dom_df.to_csv(gan_dir / "manifests" / f"{domain_name}_manifest.csv", index=False)

        # Species-specific manifests to support future class-balanced GAN sampling
        for sp_name, sp_grp in dom_df.groupby("mapped_species_name", dropna=False):
            safe_sp = "".join(c if c.isalnum() or c in "_-" else "_" for c in str(sp_name))
            sp_grp.to_csv(species_dir / f"{domain_name}_{safe_sp}.csv", index=False)

    # Preserve mask metadata for future mask-guided GANs
    mask_cols = [
        c
        for c in (
            "image_id",
            "filename",
            "mapped_class_id",
            "mapped_species_name",
            "illumination_type",
            "mask_available",
            "mask_path",
            "num_valid_boxes",
        )
        if c in df.columns
    ]
    combined = pd.concat(
        [train_a_df.assign(gan_domain="trainA"), train_b_df.assign(gan_domain="trainB")],
        ignore_index=True,
    )
    manifest_dir = gan_dir / "manifests"
    train_b_df[train_b_df["ir_like"].eq(True)].to_csv(manifest_dir / "night_ir_like.csv", index=False)
    train_b_df[~train_b_df["ir_like"].eq(True)].to_csv(manifest_dir / "night_rgb.csv", index=False)
    train_b_df[train_b_df["extreme_low_light"].eq(True)].to_csv(manifest_dir / "night_extreme_low_light.csv", index=False)
    backgrounds.to_csv(manifest_dir / "backgrounds.csv", index=False)
    objects = cfg.metadata_dir / "object_annotations.csv"
    if objects.exists():
        boxes = pd.read_csv(objects, dtype={"image_id": str})
        boxes[boxes["image_id"].isin(combined["image_id"])].to_csv(manifest_dir / "object_annotations.csv", index=False)
    if not combined.empty:
        combined[["gan_domain", *mask_cols]].to_csv(
            gan_dir / "mask_metadata" / "gan_mask_metadata.csv", index=False
        )

    # Domain comparison report highlighting species/brightness imbalances
    sp_a = train_a_df["mapped_species_name"].value_counts().to_dict()
    sp_b = train_b_df["mapped_species_name"].value_counts().to_dict()
    all_sp = sorted(set(sp_a.keys()) | set(sp_b.keys()))
    comp_rows = []
    for sp in all_sp:
        ca = int(sp_a.get(sp, 0))
        cb = int(sp_b.get(sp, 0))
        comp_rows.append(
            {
                "species": str(sp),
                "trainA_day_count": ca,
                "trainB_night_count": cb,
                "trainA_share": round(ca / max(1, len(train_a_df)), 4),
                "trainB_share": round(cb / max(1, len(train_b_df)), 4),
            }
        )
    pd.DataFrame(comp_rows).to_csv(
        gan_dir / "manifests" / "domain_species_comparison.csv", index=False
    )

    report = {
        "source_split_strictly_train": True,
        "include_backgrounds": include_bg,
        "trainA_day_count": len(train_a_df),
        "trainB_night_count": len(train_b_df),
        "classification_versions": sorted(df["classification_version"].dropna().unique()),
        "background_count": len(backgrounds),
        "uncertain_excluded": int(df["final_illumination_domain"].eq("uncertain").sum()),
        "night_ir_like": int(train_b_df["ir_like"].eq(True).sum()),
        "night_rgb": int((~train_b_df["ir_like"].eq(True)).sum()),
        "night_extreme_low_light": int(train_b_df["extreme_low_light"].eq(True).sum()),
        "trainA_boxes_available": int(train_a_df["num_valid_boxes"].gt(0).sum()),
        "trainB_boxes_available": int(train_b_df["num_valid_boxes"].gt(0).sum()),
        "trainA_species": {str(k): int(v) for k, v in sp_a.items()},
        "trainB_species": {str(k): int(v) for k, v in sp_b.items()},
        "trainA_mean_brightness": (
            round(float(train_a_df["brightness_mean"].dropna().mean()), 2)
            if not train_a_df.empty and train_a_df["brightness_mean"].dropna().shape[0] > 0
            else None
        ),
        "trainB_mean_brightness": (
            round(float(train_b_df["brightness_mean"].dropna().mean()), 2)
            if not train_b_df.empty and train_b_df["brightness_mean"].dropna().shape[0] > 0
            else None
        ),
        "trainA_unique_locations": int(train_a_df["location"].nunique()) if not train_a_df.empty else 0,
        "trainB_unique_locations": int(train_b_df["location"].nunique()) if not train_b_df.empty else 0,
        "trainA_masks_available": int(train_a_df["mask_available"].sum()) if "mask_available" in train_a_df.columns and not train_a_df.empty else 0,
        "trainB_masks_available": int(train_b_df["mask_available"].sum()) if "mask_available" in train_b_df.columns and not train_b_df.empty else 0,
    }
    write_json(gan_dir / "manifests" / "gan_domain_comparison.json", report)
    write_json(cfg.reports_dir / "gan_domain_comparison.json", report)
    logger.info(
        "GAN-ready dataset prepared: trainA=%d (day), trainB=%d (night)",
        len(train_a_df),
        len(train_b_df),
    )
    return report
