"""Train and apply a visual-only Random Forest with frozen camera isolation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from night_wildlife.common.config import ProjectConfig, compute_dict_fingerprint
from night_wildlife.common.io_utils import write_json
from night_wildlife.preprocessing.illumination import DOMAINS, FEATURE_VERSION, illumination_fields, preliminary_predictions
from night_wildlife.preprocessing.illumination_review import IDENTIFIERS, frozen_metadata, master_metadata, read_reviews
from night_wildlife.splitting.splitter import _build_leakage_free_groups

FEATURES = (
    "brightness_mean", "brightness_std", "brightness_p10", "brightness_p25", "brightness_p50",
    "brightness_p75", "brightness_p90", "contrast", "dark_pixel_ratio", "very_dark_pixel_ratio",
    "bright_pixel_ratio", "color_difference", "saturation_mean", "saturation_median",
    "grayscale_pixel_ratio", "center_brightness", "surround_brightness", "region_brightness_range",
    *(f"brightness_hist_{i}" for i in range(8)),
)


def split_fingerprint(cfg: ProjectConfig) -> str:
    with (cfg.splits_dir / "split_fingerprint.json").open(encoding="utf-8") as source:
        return json.load(source)["split_fingerprint"]


def prediction_metrics(y, raw, accepted, labels: list[str]) -> dict:
    """Measure raw predictions and separately quantify selective acceptance."""
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support

    precision, recall, f1, support = precision_recall_fscore_support(y, raw, labels=labels, zero_division=0)
    keep = accepted != "uncertain"
    return {
        "accuracy": float(accuracy_score(y, raw)),
        "balanced_accuracy": float(balanced_accuracy_score(y, raw)),
        "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()), "macro_f1": float(f1.mean()),
        "classes": dict(zip(labels, ({"precision": float(p), "recall": float(r), "support": int(n)}
                                     for p, r, n in zip(precision, recall, support)))),
        "confusion_matrix": confusion_matrix(y, raw, labels=labels).tolist(), "class_order": labels,
        "acceptance_confusion_matrix": confusion_matrix(y, accepted, labels=list(DOMAINS)).tolist(),
        "acceptance_class_order": list(DOMAINS),
        "coverage": float(keep.mean()), "abstained": int((~keep).sum()),
        "accepted_error": float((y[keep] != accepted[keep]).mean()) if keep.any() else None,
    }


def _predict(model, features: pd.DataFrame, threshold: float):
    votes = model.predict_proba(features[list(FEATURES)])
    best = votes.argmax(axis=1)
    raw = model.classes_[best]
    strength = votes.max(axis=1)
    return raw, strength, np.where(strength >= threshold, raw, "uncertain")


def train_illumination_classifier(cfg: ProjectConfig, output: Path) -> dict:
    """Fit on review labels from frozen train and validate across camera groups."""
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedGroupKFold

    options = cfg.preprocessing.get("illumination", {}).get("classifier", {})
    threshold = float(options.get("acceptance_threshold", 0.75))
    classes = list(options.get("classes", ["day", "night", "twilight"]))
    if (not 0 < threshold <= 1 or len(set(classes)) != len(classes)
            or not {"day", "night"}.issubset(classes) or set(classes) - set(DOMAINS[:-1])):
        raise ValueError("Set a valid acceptance threshold and distinct day/night/optional twilight classes.")
    data = frozen_metadata(cfg, master_metadata(cfg))
    seed = int(options.get("seed", 42))
    folds = int(options.get("folds", 3))
    minimum = int(options.get("min_per_class", 15))
    if folds < 2 or minimum < 1:
        raise ValueError("Classifier requires at least two folds and a positive review minimum.")
    train = data[(data["detector_split"] == "train") & data["location"].notna()].reset_index(drop=True)
    train["group"] = -1
    for group, indices in enumerate(_build_leakage_free_groups(train, cfg.splitting)):
        train.loc[indices, "group"] = group
    sample = train.merge(read_reviews(cfg), on="image_id", validate="one_to_one")
    sample = sample[sample["reviewed_label"].isin(classes)].dropna(subset=list(FEATURES)).reset_index(drop=True)
    counts = sample["reviewed_label"].value_counts()
    camera_groups = sample.groupby("reviewed_label")["group"].nunique()
    if any(counts.get(label, 0) < minimum or camera_groups.get(label, 0) < folds for label in classes):
        raise ValueError(f"Insufficient reviewed class or camera coverage: images={counts.to_dict()}, groups={camera_groups.to_dict()}")
    features, y = sample[list(FEATURES)], sample["reviewed_label"].to_numpy()
    validator = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    forest_options = {
        "n_estimators": int(options.get("n_estimators", 200)),
        "min_samples_leaf": int(options.get("min_samples_leaf", 2)),
        "max_depth": options.get("max_depth"),
        "class_weight": "balanced", "random_state": seed,
        "n_jobs": min(8, max(1, int(options.get("workers", 2)))),
    }
    predictions, accepted = np.empty(len(y), dtype=object), np.empty(len(y), dtype=object)
    strengths = np.empty(len(y))
    fold_summary = []
    for fitting, validation in validator.split(features, y, sample["group"]):
        if set(y[fitting]) != set(classes) or set(y[validation]) != set(classes):
            raise ValueError("Grouped folds lack class coverage. Review more independent cameras.")
        model = RandomForestClassifier(**forest_options).fit(features.iloc[fitting], y[fitting])
        predictions[validation], strengths[validation], accepted[validation] = _predict(model, features.iloc[validation], threshold)
        fold_summary.append({
            "fit_locations": sorted(sample.iloc[fitting]["location"].unique()),
            "validation_locations": sorted(sample.iloc[validation]["location"].unique()),
        })
    metrics = prediction_metrics(y, predictions, accepted, classes)
    metrics["vote_reliability"] = []
    for lower in np.linspace(0, 0.8, 5):
        mask = (strengths >= lower) & ((strengths < lower + 0.2) if lower < 0.8 else (strengths <= 1))
        if mask.any():
            metrics["vote_reliability"].append({
                "count": int(mask.sum()), "mean_vote": float(strengths[mask].mean()),
                "observed_accuracy": float((predictions[mask] == y[mask]).mean()),
            })
    sample_hash = compute_dict_fingerprint({"samples": sorted(zip(sample["image_id"], y, sample["location"])),
                                           "features": features.to_numpy().tolist()})
    freeze = split_fingerprint(cfg)
    version = "visual-rf-" + compute_dict_fingerprint({"sample": sample_hash, "options": options, "split": freeze})[:16]
    summary = {
        "version": version, "feature_version": FEATURE_VERSION, "features": list(FEATURES),
        "feature_signatures": sorted(data["feature_signature"].dropna().unique()) if "feature_signature" in data else [],
        "class_mapping": {label: index for index, label in enumerate(classes)}, "options": options,
        "threshold": threshold, "split_fingerprint": freeze, "training_sample_fingerprint": sample_hash,
        "metrics": metrics, "folds": fold_summary, "samples": len(sample),
        "confidence_type": "uncalibrated_forest_vote",
    }
    model = RandomForestClassifier(**forest_options).fit(features, y)
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"{version}.joblib"
    temporary = target.with_suffix(".tmp")
    joblib.dump({"model": model, "summary": summary}, temporary)
    temporary.replace(target)
    summary["artifact"] = str(target)
    write_json(output / f"{version}.json", summary)
    return summary


def apply_illumination(cfg: ProjectConfig, model_path: Path | None = None) -> dict:
    """Refresh illumination while retaining all object annotation and eligibility fields."""
    frame = master_metadata(cfg)
    if "visual_condition" not in frame:
        raise ValueError("Preprocess into a versioned output root before applying illumination.")
    reviews = read_reviews(cfg).set_index("image_id")
    if not reviews.empty or model_path is not None:
        frozen_metadata(cfg, frame)
    rules = cfg.preprocessing.get("illumination", {}).get("rules", {})
    preliminary = preliminary_predictions(frame, rules)
    frame["visual_condition"] = preliminary["visual_condition"]
    for column in ("illumination_confidence", "illumination_evidence", "artificial_lighting_evidence", "grayscale_like"):
        frame[f"rule_{column}"] = preliminary[column]
    model_results = {}
    model_summary = None
    version = "visual-rules-v1"
    if model_path is not None:
        import joblib

        artifact = joblib.load(model_path)
        model_summary = artifact["summary"]
        if (model_summary["feature_version"] != FEATURE_VERSION or model_summary["features"] != list(FEATURES)
                or model_summary["split_fingerprint"] != split_fingerprint(cfg)
                or model_summary["feature_signatures"] != sorted(frame.get("feature_signature", pd.Series(dtype=str)).dropna().unique())):
            raise ValueError("Illumination model has an incompatible feature schema or frozen split.")
        version = model_summary["version"]
        readable = frame.dropna(subset=list(FEATURES))
        if not readable.empty:
            raw, scores, accepted = _predict(artifact["model"], readable, model_summary["threshold"])
            model_results = dict(zip(readable["image_id"], zip(raw, scores, accepted)))
    version += "-" + compute_dict_fingerprint({
        "rules": rules,
        "reviews": reviews.to_dict("index"),
    })[:12]
    labels = []
    for row in frame.itertuples(index=False):
        domain, score, source = row.visual_condition, row.rule_illumination_confidence, "visual_rules"
        confidence_type, evidence, review_status = "heuristic", row.rule_illumination_evidence, "pending"
        artificial = bool(row.rule_artificial_lighting_evidence)
        ir_like = extreme = None
        raw = domain
        if row.image_id in model_results:
            raw, score, domain = model_results[row.image_id]
            source, confidence_type, evidence = "random_forest", "uncalibrated_forest_vote", f"forest_prediction={raw}"
        automatic = domain
        automatic_source, automatic_confidence, automatic_confidence_type = source, score, confidence_type
        reviewer = mode = notes = attributes_text = ""
        if row.image_id in reviews.index:
            review = reviews.loc[row.image_id]
            domain, reviewer, mode, notes = (review[key] for key in ("reviewed_label", "reviewer", "review_mode", "review_notes"))
            attributes_text = review["reviewed_attributes"]
            attributes = set(attributes_text.split(";"))
            if "ir_like" in attributes or "rgb" in attributes:
                ir_like = "ir_like" in attributes
            if "extreme_low_light" in attributes:
                extreme = True
            artificial |= "artificial_lighting" in attributes
            source, score, confidence_type = "manual_review", "reviewed", "manual"
            evidence, review_status = "human_visual_review", "reviewed"
        labels.append({
            **illumination_fields(domain, row.brightness_level, row.rule_grayscale_like, ir_like=ir_like, extreme=extreme),
            "visual_condition": row.visual_condition,
            "automatic_illumination_domain": automatic, "automatic_raw_domain": raw,
            "automatic_illumination_source": automatic_source, "automatic_illumination_confidence": automatic_confidence,
            "automatic_confidence_type": automatic_confidence_type,
            "illumination_source": source, "illumination_confidence": score, "confidence_type": confidence_type,
            "illumination_evidence": evidence, "illumination_review_status": review_status,
            "timestamp_disagreement": row.timestamp_condition != domain if "uncertain" not in (row.timestamp_condition, domain) else None,
            "classification_version": version, "reviewer": reviewer, "review_mode": mode, "review_notes": notes,
            "reviewed_attributes": attributes_text, "artificial_lighting_evidence": artificial,
        })
    updates = pd.DataFrame(labels, index=frame.index)
    frame = pd.concat([frame.drop(columns=list(updates), errors="ignore"), updates], axis=1)
    snapshot = cfg.metadata_dir / "illumination_versions" / version
    snapshot.mkdir(parents=True, exist_ok=True)
    frame[["image_id", *updates.columns]].to_csv(snapshot / "labels.csv", index=False)
    if model_summary:
        write_json(snapshot / "classifier.json", model_summary)
    frames = {"master_metadata.csv": frame}
    for name in ("eligible_images.csv", "rejected_images.csv"):
        path = cfg.metadata_dir / name
        if path.is_file():
            previous = pd.read_csv(path, dtype=IDENTIFIERS)
            fresh = frame.set_index("image_id").loc[previous["image_id"], list(updates)].reset_index()
            frames[name] = previous.drop(columns=list(updates), errors="ignore").merge(
                fresh, on="image_id", validate="one_to_one",
            )
    for name, data in frames.items():
        target = cfg.metadata_dir / name
        temporary = target.with_suffix(".tmp")
        data.to_csv(temporary, index=False)
        temporary.replace(target)
    return {"classification_version": version, "images": len(frame), "reviewed": int(len(reviews)),
            "snapshot": str(snapshot)}
