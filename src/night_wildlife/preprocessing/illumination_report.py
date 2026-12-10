"""Compare timestamp and visual illumination labels with auditable denominators."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from night_wildlife.common.config import ProjectConfig
from night_wildlife.common.io_utils import read_json, write_json
from night_wildlife.preprocessing.illumination import DOMAINS, EXIF_TAGS
from night_wildlife.preprocessing.illumination_model import prediction_metrics
from night_wildlife.preprocessing.illumination_review import frozen_metadata, master_metadata


def illumination_report(cfg: ProjectConfig) -> dict:
    frame = master_metadata(cfg)
    version = str(frame["classification_version"].iloc[0])
    out = cfg.reports_dir / "illumination" / version
    out.mkdir(parents=True, exist_ok=True)
    table = pd.crosstab(frame["timestamp_condition"], frame["final_illumination_domain"]).reindex(
        index=DOMAINS, columns=DOMAINS, fill_value=0,
    )
    table.to_csv(out / "timestamp_vs_visual.csv")
    comparable = frame["timestamp_condition"].ne("uncertain") & frame["final_illumination_domain"].ne("uncertain")
    frame["comparable"] = comparable
    frame["disagrees"] = comparable & frame["timestamp_condition"].ne(frame["final_illumination_domain"])
    frame["old_night"] = frame["timestamp_condition"].eq("night")
    frame["new_night"] = frame["final_illumination_domain"].eq("night")
    species_frames = frame.assign(species=frame["original_species_names"].str.split(";")).explode("species")
    for key, source in (("species", species_frames), ("location", frame)):
        source.groupby(key, dropna=False).agg(
            images=("image_id", "size"), comparable=("comparable", "sum"),
            disagreements=("disagrees", "sum"), timestamp_night=("old_night", "sum"),
            accepted_night=("new_night", "sum"),
        ).to_csv(out / f"disagreement_by_{key}.csv")
    sequences = frame.dropna(subset=["sequence_id"])
    sequence_counts = sequences.groupby(["location", "sequence_id", "final_illumination_domain"],
                                       dropna=False).size().unstack(fill_value=0).reindex(columns=DOMAINS, fill_value=0)
    sequence_counts["mixed_accepted_domains"] = sequence_counts[list(DOMAINS[:-1])].gt(0).sum(axis=1).gt(1)
    sequence_counts.to_csv(out / "sequence_consistency.csv")
    exif_fields = ["exif_present", "exif_read_error", *(f"exif_{name}" for name in EXIF_TAGS.values())]
    exif = frame.reindex(columns=exif_fields).notna()
    for key in ("exif_present", "exif_read_error"):
        exif[key] = frame.get(key, pd.Series(False, index=frame.index)).eq(True)
    for key in ("location", "exif_camera_model"):
        group = frame[key] if key in frame else pd.Series("(missing)", index=frame.index)
        exif.assign(images=1).groupby(group, dropna=False).sum().to_csv(out / f"exif_by_{key}.csv")
    def counts(column: str) -> dict:
        return frame[column].fillna("missing").value_counts().to_dict()
    eligible = frame[frame["eligibility_status"].isin(["eligible_positive", "eligible_negative"])]
    summary = {
        "classification_version": version, "images": len(frame),
        "timestamp_counts": counts("timestamp_condition"), "preliminary_counts": counts("visual_condition"),
        "final_domain_counts": counts("final_illumination_domain"), "brightness_counts": counts("brightness_level"),
        "timestamp_night": int(frame["old_night"].sum()), "accepted_night": int(frame["new_night"].sum()),
        "compared": int(comparable.sum()), "disagreed": int(frame["disagrees"].sum()),
        "agreed": int((comparable & ~frame["disagrees"]).sum()),
        "ir_like": int(frame["ir_like"].eq(True).sum()),
        "rgb_night": int((frame["new_night"] & ~frame["ir_like"].eq(True)).sum()),
        "extreme_low_light": int(frame["extreme_low_light"].eq(True).sum()),
        "classification_coverage": float(frame["final_illumination_domain"].ne("uncertain").mean()),
        "sources": counts("illumination_source"), "reviewed": int(frame["illumination_source"].eq("manual_review").sum()),
        "confidence_distribution": {
            str(kind): values["illumination_confidence"].astype(str).value_counts().to_dict()
            for kind, values in frame.groupby("confidence_type")
        },
        "mixed_accepted_sequences": int(sequence_counts["mixed_accepted_domains"].sum()),
        "exif": exif.sum().astype(int).to_dict(),
        "eligible_after_annotation": eligible["final_illumination_domain"].value_counts().to_dict(),
    }
    snapshot = cfg.metadata_dir / "illumination_versions" / version / "classifier.json"
    if snapshot.exists():
        summary["classifier_development"] = read_json(snapshot)["metrics"]
    if "automatic_raw_domain" in frame and (cfg.splits_dir / "split_fingerprint.json").exists():
        audit = frozen_metadata(cfg, frame)
        audit = audit[audit["detector_split"].isin(["val", "test"]) & audit["review_mode"].eq("blind")
                      & audit["illumination_source"].eq("manual_review")]
        for split, rows in audit.groupby("detector_split"):
            summary.setdefault("blind_heldout_audit", {})[split] = prediction_metrics(
                rows["final_illumination_domain"].to_numpy(), rows["automatic_raw_domain"].to_numpy(),
                rows["automatic_illumination_domain"].to_numpy(), list(DOMAINS),
            )
    for key, path in (("detector_dataset", cfg.reports_dir / "yolo_dataset_summary.json"),
                      ("generation_domains", cfg.reports_dir / "gan_domain_comparison.json")):
        if path.exists():
            values = read_json(path)
            if values.get("illumination_version") == version or values.get("classification_versions") == [version]:
                summary[key] = values
    summary["plots_generated"] = _plots(frame, table, out)
    write_json(out / "summary.json", summary)
    from night_wildlife.inspection.eda import _generate_contact_sheets

    sheets = out / "contact_sheets"
    sheets.mkdir(exist_ok=True)
    _generate_contact_sheets(frame, sheets, max_per_group=12)
    return summary


def _plots(frame: pd.DataFrame, table: pd.DataFrame, out: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, axis = plt.subplots(figsize=(8, 4))
    axis.hist(frame["brightness_mean"].dropna(), bins=32, range=(0, 256))
    axis.set(xlabel="Mean grayscale brightness (0–255)", ylabel="Images")
    fig.tight_layout()
    fig.savefig(out / "brightness_distribution.png")
    plt.close(fig)
    axis = table.plot.bar(figsize=(8, 4))
    axis.set(xlabel="Timestamp condition", ylabel="Images")
    axis.legend(title="Accepted visual domain")
    axis.figure.tight_layout()
    axis.figure.savefig(out / "timestamp_vs_visual.png")
    plt.close(axis.figure)
    return True
