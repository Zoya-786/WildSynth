"""Export compact review packages and import human illumination labels."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from night_wildlife.common.config import ProjectConfig
from night_wildlife.preprocessing.illumination import DOMAINS

REVIEW_COLUMNS = ["image_id", "reviewed_label", "reviewer", "review_notes", "review_status",
                  "reviewed_attributes", "review_mode"]
ATTRIBUTES = {"ir_like", "rgb", "extreme_low_light", "artificial_lighting"}
IDENTIFIERS = {"image_id": str, "location": str, "sequence_id": str}


def master_metadata(cfg: ProjectConfig) -> pd.DataFrame:
    return pd.read_csv(cfg.metadata_dir / "master_metadata.csv", dtype=IDENTIFIERS)


def read_reviews(cfg: ProjectConfig) -> pd.DataFrame:
    path = cfg.metadata_dir / "illumination_reviews.csv"
    if path.exists():
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    return pd.DataFrame(columns=REVIEW_COLUMNS)


def frozen_metadata(cfg: ProjectConfig, frame: pd.DataFrame) -> pd.DataFrame:
    """Look up frozen development/audit membership by exact image ID."""
    from night_wildlife.splitting.splitter import audit_split_leakage, verify_frozen_membership

    root = cfg.splits_dir
    if not (root / "split_fingerprint.json").is_file():
        raise ValueError("Run split to freeze detector partitions first.")
    parts = []
    for split in ("train", "val", "test"):
        part = pd.read_csv(root / f"{split}_manifest.csv", dtype=IDENTIFIERS)
        parts.append(part[["image_id"]].assign(detector_split=split))
    membership = pd.concat(parts, ignore_index=True)
    verify_frozen_membership(root, membership.rename(columns={"detector_split": "split"}))
    merged = frame.drop(columns=["split", "detector_split"], errors="ignore").merge(
        membership, on="image_id", validate="one_to_one",
    )
    if len(merged) != len(membership):
        raise ValueError("Frozen split contains IDs missing from master metadata.")
    audit = audit_split_leakage(merged.rename(columns={"detector_split": "split"}))
    if not audit["leakage_free"]:
        raise ValueError(f"Current metadata conflicts with frozen splits: {audit}")
    return merged


def export_illumination_review(
    cfg: ProjectConfig, output: Path, mode: str = "assisted",
    partition: str = "train", max_samples: int | None = None,
) -> dict:
    """Sample distinct sequences across visual, biological and camera strata."""
    if mode not in {"blind", "assisted"} or partition not in {"train", "val", "test"}:
        raise ValueError("Invalid illumination review mode or partition.")
    if partition != "train" and mode != "blind":
        raise ValueError("Held-out detector partitions require blind review.")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output directory for the review package.")
    review_cfg = cfg.preprocessing.get("illumination", {}).get("review", {})
    maximum = int(review_cfg.get("max_samples", 750) if max_samples is None else max_samples)
    if maximum < 1:
        raise ValueError("max_samples must be positive.")
    master = master_metadata(cfg)
    reserved = frozen_metadata(cfg, master)
    if partition == "train":
        # Include readable rare species and background frames from known train cameras.
        train = reserved[reserved["detector_split"] == "train"]
        held = reserved[reserved["detector_split"] != "train"]
        frame = master[master["location"].isin(train["location"].dropna())].copy()
        for key in ("image_id", "sequence_id", "content_hash", "duplicate_group", "near_duplicate_group"):
            if key in held:
                frame = frame[~frame[key].isin(held[key].dropna().loc[lambda values: values != ""])]
    else:
        frame = reserved[reserved["detector_split"] == partition].copy()
    frame = frame[frame["brightness_mean"].notna() & frame["effective_image_path"].notna()]
    frame = frame[~frame["image_id"].isin(read_reviews(cfg)["image_id"])]
    columns = ["location", "exif_camera_model", "original_species_names", "brightness_level",
               "grayscale_like", "visual_condition", "illumination_confidence", "timestamp_disagreement"]
    frame = frame.sample(frac=1, random_state=int(review_cfg.get("seed", 42)))
    frame["_rarity"] = sum(1 / frame[col].fillna("(missing)").map(
        frame[col].fillna("(missing)").value_counts()) for col in columns)
    frame = frame.sort_values("_rarity", ascending=False, kind="stable")
    selected, sequences, hashes = [], set(), set()
    for row in frame.itertuples(index=False):
        sequence = row.sequence_id if pd.notna(row.sequence_id) else row.image_id
        digest = getattr(row, "content_hash", None)
        if sequence in sequences or (pd.notna(digest) and digest in hashes):
            continue
        selected.append(row)
        sequences.add(sequence)
        if pd.notna(digest) and digest:
            hashes.add(digest)
        if len(selected) == maximum:
            break
    if not selected:
        raise ValueError(f"No readable, unreviewed candidates in detector {partition}.")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for start in range(0, len(selected), 20):
        page = Image.new("RGB", (1000, 840), "white")
        draw = ImageDraw.Draw(page)
        name = f"sheet_{start // 20 + 1:03d}.jpg"
        for index, row in enumerate(selected[start:start + 20]):
            x, y = index % 4 * 250, index // 4 * 168
            with Image.open(row.effective_image_path) as image:
                preview = image.convert("RGB")
                preview.thumbnail((242, 138), Image.Resampling.BILINEAR)
            page.paste(preview, (x + 4, y + 3))
            draw.text((x + 4, y + 144), f"{index + 1:02d} {row.image_id}", fill="black")
            item = dict.fromkeys(REVIEW_COLUMNS, "")
            item.update(image_id=row.image_id, image_path=f"{name}#{index + 1:02d}",
                        location=row.location, sequence_id=row.sequence_id, review_mode=mode,
                        review_status="pending")
            if mode == "assisted":
                item.update(preliminary_label=row.visual_condition, timestamp_condition=row.timestamp_condition,
                            brightness_level=row.brightness_level, grayscale_like=row.grayscale_like,
                            illumination_evidence=row.illumination_evidence)
            rows.append(item)
        page.save(output / name, quality=83)
    pd.DataFrame(rows).to_csv(output / "review.csv", index=False)
    return {"images": len(rows), "mode": mode, "partition": partition, "output": str(output)}


def import_illumination_review(cfg: ProjectConfig, path: Path) -> dict:
    """Validate every row before storing labels and reviewer provenance."""
    incoming = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = set(REVIEW_COLUMNS[:5])
    if not required.issubset(incoming):
        raise ValueError(f"Missing review columns: {sorted(required - set(incoming))}")
    frame = master_metadata(cfg)
    known = set(frame.loc[frame["brightness_mean"].notna(), "image_id"])
    frozen = frozen_metadata(cfg, frame).set_index("image_id")["detector_split"].to_dict()
    reviews = read_reviews(cfg).set_index("image_id").to_dict("index")
    for item in incoming.to_dict("records"):
        image_id = item["image_id"].strip()
        label = item["reviewed_label"].strip().lower()
        status = item["review_status"].strip().lower()
        if image_id not in known:
            raise ValueError(f"Unknown or unreadable image ID: {image_id}")
        if status not in {"pending", "reviewed", "skipped"}:
            raise ValueError(f"Invalid review status for {image_id}: {status}")
        if label and label not in DOMAINS:
            raise ValueError(f"Invalid illumination label for {image_id}: {label}")
        if status != "reviewed":
            if label:
                raise ValueError(f"Set review_status=reviewed to record label for {image_id}")
            continue
        mode = item.get("review_mode", "assisted").strip().lower()
        attributes = {part.strip() for part in item.get("reviewed_attributes", "").split(";") if part.strip()}
        if (not label or not item["reviewer"].strip() or mode not in {"assisted", "blind"}
                or attributes - ATTRIBUTES or {"ir_like", "rgb"} <= attributes):
            raise ValueError(f"Invalid reviewer, label, mode or attributes for {image_id}")
        if frozen.get(image_id) in {"val", "test"} and mode != "blind":
            raise ValueError(f"Use blind review for held-out image {image_id}")
        record = {
            "reviewed_label": label, "reviewer": item["reviewer"].strip(),
            "review_notes": item["review_notes"].strip(), "review_status": status,
            "reviewed_attributes": ";".join(sorted(attributes)), "review_mode": mode,
        }
        if image_id in reviews and reviews[image_id] != record:
            raise ValueError(f"Conflicting reviews for {image_id}")
        reviews[image_id] = record
    target = cfg.metadata_dir / "illumination_reviews.csv"
    temporary = target.with_suffix(".tmp")
    pd.DataFrame([{"image_id": key, **value} for key, value in sorted(reviews.items())],
                 columns=REVIEW_COLUMNS).to_csv(temporary, index=False)
    temporary.replace(target)
    return {"total_reviewed": len(reviews), "manifest": str(target)}
