"""File-based manual annotation review export and import workflow."""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any

import pandas as pd
from PIL import Image, ImageDraw

from night_wildlife.common.config import ProjectConfig
from night_wildlife.common.io_utils import ensure_dir, write_json

VALID_REVIEW_STATUSES = {
    "pseudo_label",
    "reviewed",
    "corrected",
    "independently_verified",
    "rejected",
}


def export_review_batch(
    cfg: ProjectConfig,
    output_dir: Path | None = None,
    max_samples: int = 100,
    include_statuses: tuple[str, ...] = ("needs_review_multi_box", "needs_review_empty_conflict", "pseudo_label"),
) -> Path:
    """Export a review manifest, YOLO labels, and rendered box previews for manual inspection."""
    out_dir = ensure_dir(output_dir or (cfg.reports_dir / "annotation_review"))
    previews_dir = ensure_dir(out_dir / "previews")
    labels_dir = ensure_dir(out_dir / "labels")

    master_df = pd.read_csv(cfg.metadata_dir / "master_metadata.csv", dtype={"image_id": str})
    obj_csv = cfg.metadata_dir / "object_annotations.csv"
    obj_df = pd.read_csv(obj_csv, dtype={"image_id": str}) if obj_csv.exists() else pd.DataFrame()

    subset = master_df[master_df["annotation_review_status"].isin(include_statuses)].head(max_samples)
    review_rows: list[dict[str, Any]] = []

    for row in subset.itertuples(index=False):
        iid = str(row.image_id)
        img_boxes = obj_df[obj_df["image_id"] == iid] if not obj_df.empty else pd.DataFrame()

        # Write current YOLO label file for easy import into CVAT / Label Studio
        lbl_path = labels_dir / f"{Path(str(row.filename)).stem}.txt"
        lines = [
            f"{int(b.class_id)} {float(b.x_center):.6f} {float(b.y_center):.6f} {float(b.width):.6f} {float(b.height):.6f}"
            for b in img_boxes.itertuples(index=False)
        ]
        lbl_path.write_text("\n".join(lines), encoding="utf-8")

        # Draw preview if source image exists
        src = Path(str(row.effective_image_path or row.original_image_path))
        if src.exists():
            try:
                with Image.open(src) as im:
                    rgb = im.convert("RGB")
                    w, h = rgb.size
                    draw = ImageDraw.Draw(rgb)
                    for b in img_boxes.itertuples(index=False):
                        x1 = (float(b.x_center) - float(b.width) / 2.0) * w
                        y1 = (float(b.y_center) - float(b.height) / 2.0) * h
                        x2 = (float(b.x_center) + float(b.width) / 2.0) * w
                        y2 = (float(b.y_center) + float(b.height) / 2.0) * h
                        draw.rectangle([x1, y1, x2, y2], outline=(255, 255, 0), width=2)
                        draw.text((x1 + 2, max(0.0, y1 - 12)), f"{b.species_name} ({b.confidence:.2f})", fill=(255, 255, 0))
                    rgb.save(previews_dir / f"{Path(str(row.filename)).stem}.jpg", quality=90)
            except Exception:
                pass

        review_rows.append(
            {
                "image_id": iid,
                "filename": row.filename,
                "mapped_species_name": row.mapped_species_name,
                "illumination_type": row.illumination_type,
                "current_status": row.annotation_review_status,
                "new_review_status": row.annotation_review_status,
                "notes": "",
            }
        )

    manifest_path = out_dir / "review_manifest.csv"
    pd.DataFrame(review_rows).to_csv(manifest_path, index=False)
    return manifest_path


def import_reviewed_annotations(
    cfg: ProjectConfig,
    review_manifest_csv: Path,
    corrected_labels_dir: Path | None = None,
) -> dict[str, Any]:
    """Import human review decisions and optional corrected YOLO label files into metadata."""
    master_csv = cfg.metadata_dir / "master_metadata.csv"
    obj_csv = cfg.metadata_dir / "object_annotations.csv"

    master_df = pd.read_csv(master_csv, dtype={"image_id": str})
    obj_df = pd.read_csv(obj_csv, dtype={"image_id": str}) if obj_csv.exists() else pd.DataFrame()
    rev_df = pd.read_csv(review_manifest_csv, dtype={"image_id": str})

    updated_count = 0
    rejected_count = 0
    corrected_boxes_count = 0

    for rec in rev_df.itertuples(index=False):
        iid = str(rec.image_id)
        status = str(rec.new_review_status).strip()
        if status not in VALID_REVIEW_STATUSES:
            raise ValueError(f"Invalid review status '{status}' for image_id={iid}")

        mask = master_df["image_id"] == iid
        if not mask.any():
            continue
        updated_count += 1
        master_df.loc[mask, "annotation_review_status"] = status

        if status == "rejected":
            master_df.loc[mask, "eligibility_status"] = "excluded"
            master_df.loc[mask, "rejection_reason"] = "manual_review_rejected"
            if not obj_df.empty:
                obj_df.loc[obj_df["image_id"] == iid, "box_eligible"] = False
            rejected_count += 1
            continue

        if corrected_labels_dir is not None:
            fname = str(master_df.loc[mask, "filename"].iloc[0])
            lbl_file = corrected_labels_dir / f"{Path(fname).stem}.txt"
            if lbl_file.exists():
                lines = [ln.strip() for ln in lbl_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if not obj_df.empty:
                    obj_df = obj_df[obj_df["image_id"] != iid]
                new_rows = []
                for idx, ln in enumerate(lines):
                    parts = ln.split()
                    if len(parts) != 5:
                        raise ValueError(f"Malformed YOLO line in {lbl_file}: {ln}")
                    cid, xc, yc, w, h = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                    new_rows.append(
                        {
                            "image_id": iid,
                            "filename": fname,
                            "class_id": cid,
                            "species_name": str(master_df.loc[mask, "mapped_species_name"].iloc[0]),
                            "confidence": 1.0,
                            "x_min": round(xc - w / 2.0, 6),
                            "y_min": round(yc - h / 2.0, 6),
                            "width": round(w, 6),
                            "height": round(h, 6),
                            "x_center": round(xc, 6),
                            "y_center": round(yc, 6),
                            "clipped": False,
                            "clip_delta": 0.0,
                            "significant_clip": False,
                            "box_index": idx,
                            "annotation_source": "manual_review",
                            "annotation_review_status": status,
                            "box_eligible": True,
                        }
                    )
                if new_rows:
                    obj_df = pd.concat([obj_df, pd.DataFrame(new_rows)], ignore_index=True)
                    master_df.loc[mask, "eligibility_status"] = "eligible_positive"
                    master_df.loc[mask, "num_valid_boxes"] = len(new_rows)
                    corrected_boxes_count += len(new_rows)
                else:
                    master_df.loc[mask, "eligibility_status"] = "eligible_negative"
                    master_df.loc[mask, "num_valid_boxes"] = 0

                master_df.loc[mask, "annotation_source"] = "manual_review"
                master_df.loc[mask, "rejection_reason"] = ""

    master_df.to_csv(master_csv, index=False)
    obj_df.to_csv(obj_csv, index=False)
    master_df[master_df["eligibility_status"].isin(["eligible_positive", "eligible_negative"])].to_csv(
        cfg.metadata_dir / "eligible_images.csv", index=False
    )

    report = {
        "updated_images": updated_count,
        "rejected_images": rejected_count,
        "corrected_boxes_imported": corrected_boxes_count,
    }
    write_json(cfg.metadata_dir / "review_import_report.json", report)
    return report
def reuse_detection_annotations(cfg: ProjectConfig, source: Path) -> None:
    """Carry archived boxes, masks and eligibility into new visual metadata."""
    from night_wildlife.common.io_utils import read_json

    destination = cfg.metadata_dir
    if source.resolve() == destination.resolve() or (destination / "object_annotations.csv").exists():
        raise ValueError("Reuse detection annotations only in a newly preprocessed output root.")
    if read_json(source / "species_mapping.json")["yolo_classes"] != read_json(destination / "species_mapping.json")["yolo_classes"]:
        raise ValueError("Archived detection boxes use a different YOLO class mapping.")
    identity = {"image_id": str, "location": str, "sequence_id": str, "content_hash": str}
    old = pd.read_csv(source / "master_metadata.csv", dtype=identity).set_index("image_id")
    new = pd.read_csv(destination / "master_metadata.csv", dtype=identity).set_index("image_id")
    if not old.index.is_unique or not new.index.is_unique or set(old.index) != set(new.index):
        raise ValueError("Archived detection metadata describes different image IDs.")
    old = old.reindex(new.index)
    for column in ("content_hash", "integrity_status", "original_category_ids", "mapped_class_id"):
        if not old[column].fillna("").equals(new[column].fillna("")):
            raise ValueError(f"Cannot reuse detection metadata after changes to {column}.")
    fields = ["num_detections", "num_valid_boxes", "max_detection_confidence", "annotation_source",
              "annotation_review_status", "eligibility_status", "rejection_reason", "mask_available", "mask_path"]
    boxes = source / "object_annotations.csv"
    if not boxes.is_file():
        raise FileNotFoundError(boxes)
    new[fields] = old[fields]
    new = new.reset_index()
    eligible = new["eligibility_status"].isin(["eligible_positive", "eligible_negative"])
    for name, data in (("master_metadata.csv", new), ("eligible_images.csv", new[eligible]),
                       ("rejected_images.csv", new[~eligible])):
        target = destination / name
        temporary = target.with_suffix(".tmp")
        data.to_csv(temporary, index=False)
        temporary.replace(target)
    shutil.copy2(boxes, destination / boxes.name)
