"""Deterministic location/sequence/duplicate-grouped dataset splitting and leakage audit."""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from night_wildlife.common.config import ProjectConfig, compute_dict_fingerprint
from night_wildlife.common.io_utils import ensure_dir, read_json, write_json

logger = logging.getLogger(__name__)


def _build_leakage_free_groups(df: pd.DataFrame, split_cfg: dict[str, Any]) -> list[list[int]]:
    """Build connected components across location, sequence_id, and duplicate groups.

    If a sequence or duplicate content spans multiple camera locations, Union-Find merges
    those locations into a single atomic component so zero leakage is possible.
    """
    n = len(df)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    grouping = split_cfg.get("grouping", {})
    key_cols = list(dict.fromkeys([
        str(grouping.get("primary_key", "location")), "location", "sequence_id",
        "duplicate_group", "content_hash", "near_duplicate_group",
    ]))

    for col in key_cols:
        if col not in df.columns:
            continue
        buckets: dict[str, list[int]] = defaultdict(list)
        for idx, raw_val in enumerate(df[col].tolist()):
            val = "" if pd.isna(raw_val) else str(raw_val).strip()
            if not val:
                continue
            buckets[val].append(idx)
        for indices in buckets.values():
            first = indices[0]
            for other in indices[1:]:
                union(first, other)

    # Also unify by image_id as final safety net
    id_buckets: dict[str, list[int]] = defaultdict(list)
    for idx, iid in enumerate(df["image_id"].astype(str).tolist()):
        id_buckets[iid].append(idx)
    for indices in id_buckets.values():
        first = indices[0]
        for other in indices[1:]:
            union(first, other)

    comps: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        comps[find(idx)].append(idx)
    return list(comps.values())


def run_splitting(cfg: ProjectConfig, reuse_from: Path | None = None) -> dict[str, Any]:
    """Create frozen, leakage-audited train/val/test splits from eligible images."""
    eligible_csv = cfg.metadata_dir / "eligible_images.csv"
    master_csv = cfg.metadata_dir / "master_metadata.csv"
    if not eligible_csv.exists():
        raise FileNotFoundError(
            f"Eligible images manifest not found at {eligible_csv}. Run 'prepare-annotations' first."
        )

    df = pd.read_csv(eligible_csv, dtype={"image_id": str, "location": str, "sequence_id": str})
    if df.empty:
        raise ValueError("Cannot split an empty eligible_images manifest.")

    split_cfg = cfg.splitting
    seed = int(split_cfg.get("seed", 42))
    ratios = split_cfg.get("target_ratios", {"train": 0.70, "val": 0.15, "test": 0.15})
    split_names = ("train", "val", "test")
    target_fracs = {s: float(ratios[s]) for s in split_names}

    splits_dir = ensure_dir(cfg.splits_dir)
    frozen_dir = splits_dir if reuse_from is None else reuse_from
    if reuse_from is not None and (splits_dir / "split_fingerprint.json").exists():
        raise ValueError("This output root already has frozen splits. Refresh with split alone.")
    split_files = [frozen_dir / f"{name}_manifest.csv" for name in split_names]
    fingerprint_file = frozen_dir / "split_fingerprint.json"
    frozen = fingerprint_file.exists()
    if reuse_from is not None and not frozen:
        raise ValueError(f"No frozen split fingerprint in {reuse_from}")
    if frozen != all(path.exists() for path in split_files) or (not frozen and any(path.exists() for path in split_files)):
        raise ValueError("Incomplete frozen split artifacts. Restore them before continuing.")
    if frozen:
        previous = pd.concat(
            [pd.read_csv(path, dtype={"image_id": str, "location": str, "sequence_id": str})
             .assign(split=name) for name, path in zip(split_names, split_files)],
            ignore_index=True,
        )
        if not previous["image_id"].is_unique or not set(previous["image_id"]).issubset(df["image_id"]):
            raise ValueError("Current eligibility is missing frozen images or the frozen IDs are duplicated.")
        verify_frozen_membership(frozen_dir, previous)
        df = previous[["image_id", "split"]].merge(
            df.drop(columns=["split"], errors="ignore"), on="image_id", validate="one_to_one",
        )
        if master_csv.exists():
            master = pd.read_csv(master_csv, dtype={"image_id": str, "location": str, "sequence_id": str})
            assignments = dict(zip(df["image_id"], df["split"]))
            partitions = master["image_id"].map(assignments).fillna("").tolist()
            if any(len({partitions[i] for i in component if partitions[i]}) > 1
                   for component in _build_leakage_free_groups(master, split_cfg)):
                raise ValueError("Frozen splits overlap through connected camera, sequence or duplicate groups.")
        groups = []
    elif master_csv.exists():
        master = pd.read_csv(master_csv, dtype={"image_id": str, "location": str, "sequence_id": str})
        positions = {key: index for index, key in enumerate(df["image_id"])}
        master_ids = master["image_id"].tolist()
        groups = [[positions[master_ids[i]] for i in component if master_ids[i] in positions]
                  for component in _build_leakage_free_groups(master, split_cfg)]
        groups = [component for component in groups if component]
    else:
        groups = _build_leakage_free_groups(df, split_cfg)
    rng = np.random.default_rng(seed)

    # Summarize each connected component for balanced greedy assignment
    all_classes = sorted(
        {int(c) for c in df["mapped_class_id"].dropna().astype(int).tolist()}
    )
    total_images = len(df)
    total_night = int(df["is_night"].astype(bool).sum())
    total_class_counts = {
        c: int((df["mapped_class_id"] == c).sum()) for c in all_classes
    }

    group_infos: list[dict[str, Any]] = []
    for g_idx, indices in enumerate(groups):
        sub = df.iloc[indices]
        cls_counts = {c: int((sub["mapped_class_id"] == c).sum()) for c in all_classes}
        group_infos.append(
            {
                "group_idx": g_idx,
                "indices": indices,
                "n_images": len(indices),
                "n_night": int(sub["is_night"].astype(bool).sum()),
                "n_locs": int(sub["location"].nunique()),
                "class_counts": cls_counts,
                "rare_score": sum(
                    cls_counts[c] / max(1, total_class_counts[c]) for c in all_classes
                ),
                "tie_breaker": float(rng.random()),
            }
        )

    # Assign larger/rarer-class components first for better balance across splits
    group_infos.sort(key=lambda g: (-g["rare_score"], -g["n_images"], g["tie_breaker"]))

    assigned_indices: dict[str, list[int]] = {s: [] for s in split_names}
    cur_images = {s: 0 for s in split_names}
    cur_night = {s: 0 for s in split_names}
    cur_class = {s: {c: 0 for c in all_classes} for s in split_names}

    for g in group_infos:
        best_split = "train"
        best_cost = float("inf")
        for s in split_names:
            # Measure change in total Sum of Squared Errors (SSE) across all splits:
            # delta_SSE = (d + delta)^2 - d^2 = 2*d*delta + delta^2, where d = current_frac - target_frac.
            # This naturally assigns items to whichever split is most under-filled relative to its target.
            img_delta = g["n_images"] / max(1, total_images)
            img_d = cur_images[s] / max(1, total_images) - target_fracs[s]
            img_cost = 2.0 * img_d * img_delta + img_delta ** 2

            night_cost = 0.0
            if total_night > 0 and g["n_night"] > 0:
                n_delta = g["n_night"] / total_night
                n_d = cur_night[s] / total_night - target_fracs[s]
                night_cost = 2.0 * n_d * n_delta + n_delta ** 2

            cls_cost = 0.0
            for c in all_classes:
                tot_c = total_class_counts[c]
                if tot_c > 0 and g["class_counts"][c] > 0:
                    c_delta = g["class_counts"][c] / tot_c
                    c_d = cur_class[s][c] / tot_c - target_fracs[s]
                    cls_cost += 2.0 * c_d * c_delta + c_delta ** 2

            empty_bonus = -10.0 if (len(group_infos) >= 3 and cur_images[s] == 0) else 0.0
            cost = img_cost + 1.5 * night_cost + 2.5 * cls_cost + empty_bonus
            if cost < best_cost:
                best_cost = cost
                best_split = s

        assigned_indices[best_split].extend(g["indices"])
        cur_images[best_split] += g["n_images"]
        cur_night[best_split] += g["n_night"]
        for c in all_classes:
            cur_class[best_split][c] += g["class_counts"][c]

    split_col = [""] * len(df)
    for s, idxs in assigned_indices.items():
        for idx in idxs:
            split_col[idx] = s
    if frozen:
        cur_images = {name: int((df["split"] == name).sum()) for name in split_names}
        cur_night = {name: int(df.loc[df["split"] == name, "is_night"].eq(True).sum()) for name in split_names}
    else:
        df["split"] = split_col

    leakage_audit = audit_split_leakage(df)
    if not leakage_audit["leakage_free"]:
        raise RuntimeError(f"Split leakage detected: {leakage_audit}")
    if frozen:
        prior_versions = previous.get("classification_version", pd.Series(["timestamp-legacy"]))
        version = str(prior_versions.iloc[0])
        if "classification_version" in df and not df["classification_version"].eq(version).all():
            archive = ensure_dir(splits_dir / "illumination_versions" / version)
            for name in split_names:
                target = archive / f"{name}_manifest.csv"
                if not target.exists():
                    previous[previous["split"] == name].to_csv(target, index=False)
    for s in split_names:
        target = splits_dir / f"{s}_manifest.csv"
        temporary = target.with_suffix(".tmp")
        df[df["split"] == s].to_csv(temporary, index=False)
        temporary.replace(target)

    assign_df = df[["image_id", "filename", "location", "sequence_id", "duplicate_group", "mapped_class_id", "mapped_species_name", "illumination_type", "is_night", "eligibility_status", "split"]]
    assign_df.to_csv(splits_dir / "split_assignments.csv", index=False)

    loc_assign = (
        df.groupby(["location", "split"])["image_id"]
        .count()
        .reset_index()
        .rename(columns={"image_id": "image_count"})
    )
    loc_assign.to_csv(splits_dir / "location_assignments.csv", index=False)

    # Update master_metadata.csv with frozen split assignments
    if master_csv.exists():
        master_df = pd.read_csv(master_csv, dtype={"image_id": str, "location": str, "sequence_id": str})
        split_map = dict(zip(df["image_id"].astype(str), df["split"].astype(str)))
        master_df["split"] = master_df["image_id"].astype(str).map(lambda x: split_map.get(x, ""))
        master_df.to_csv(master_csv, index=False)

    # Reports
    cls_rep = (
        df.groupby(["split", "mapped_species_name"], dropna=False)["image_id"]
        .count()
        .reset_index()
        .rename(columns={"image_id": "image_count"})
    )
    cls_rep.to_csv(splits_dir / "class_distribution_report.csv", index=False)

    illum_rep = (
        df.groupby(["split", "illumination_type"], dropna=False)["image_id"]
        .count()
        .reset_index()
        .rename(columns={"image_id": "image_count"})
    )
    illum_rep.to_csv(splits_dir / "illumination_distribution_report.csv", index=False)

    coverage_report = check_split_coverage(df, split_cfg, all_classes)

    split_fingerprint = read_json(fingerprint_file)["split_fingerprint"] if frozen else compute_dict_fingerprint(
        {
            "seed": seed,
            "splitting_config": split_cfg,
            "assignments": sorted(
                zip(df["image_id"].astype(str).tolist(), df["split"].astype(str).tolist())
            ),
        }
    )

    write_json(splits_dir / "split_config.json", split_cfg)
    write_json(
        splits_dir / "split_fingerprint.json",
        {
            "split_fingerprint": split_fingerprint,
            "membership_fingerprint": membership_fingerprint(df),
            "counts": cur_images,
            "night_counts": cur_night,
            "coverage_report": coverage_report,
        },
    )
    write_json(splits_dir / "leakage_audit.json", leakage_audit)
    write_json(cfg.reports_dir / "leakage_audit.json", leakage_audit)

    if not leakage_audit["leakage_free"]:
        raise RuntimeError(f"Split leakage detected: {leakage_audit}")

    logger.info("Frozen splits written to %s (counts=%s, fingerprint=%s)", splits_dir, cur_images, split_fingerprint[:12])
    return {
        "split_fingerprint": split_fingerprint,
        "counts": cur_images,
        "night_counts": cur_night,
        "leakage_audit": leakage_audit,
        "coverage_report": coverage_report,
    }


def membership_fingerprint(frame: pd.DataFrame) -> str:
    return compute_dict_fingerprint({"members": sorted(zip(frame["image_id"], frame["split"]))})


def verify_frozen_membership(directory: Path, frame: pd.DataFrame) -> None:
    """Check immutable IDs against the recorded fingerprint when it is available."""
    snapshot = read_json(directory / "split_fingerprint.json")
    expected = snapshot.get("membership_fingerprint")
    if expected and expected != membership_fingerprint(frame):
        raise ValueError("Frozen split membership differs from the recorded fingerprint.")
    legacy_config = directory / "split_config.json"
    if expected is None and legacy_config.is_file():
        config = read_json(legacy_config)
        legacy = compute_dict_fingerprint({
            "seed": int(config.get("seed", 42)), "splitting_config": config,
            "assignments": sorted(zip(frame["image_id"], frame["split"])),
        })
        if legacy != snapshot["split_fingerprint"]:
            raise ValueError("Legacy frozen split membership differs from the recorded fingerprint.")


def audit_split_leakage(df: pd.DataFrame) -> dict[str, Any]:
    """Verify zero overlap across splits for image_id, location, sequence_id, duplicate_group, content_hash."""
    splits = ("train", "val", "test")
    cols = ["image_id", "location", "sequence_id", "duplicate_group", "content_hash", "near_duplicate_group"]
    overlaps: dict[str, dict[str, list[str]]] = {}
    leakage_free = True

    for col in cols:
        if col not in df.columns:
            continue
        sets_by_split: dict[str, set[str]] = {}
        for s in splits:
            vals = df[df["split"] == s][col].dropna().astype(str).map(str.strip)
            sets_by_split[s] = {v for v in vals if v != ""}

        col_overlaps: dict[str, list[str]] = {}
        for i in range(len(splits)):
            for j in range(i + 1, len(splits)):
                a, b = splits[i], splits[j]
                inter = sorted(sets_by_split[a] & sets_by_split[b])
                if inter:
                    leakage_free = False
                    col_overlaps[f"{a}_vs_{b}"] = inter[:20]
        overlaps[col] = col_overlaps

    return {"leakage_free": leakage_free, "overlaps": overlaps}


def check_split_coverage(
    df: pd.DataFrame, split_cfg: dict[str, Any], all_classes: list[int]
) -> dict[str, Any]:
    """Check minimum class, night, and location coverage across splits without hiding gaps."""
    reqs = split_cfg.get("minimum_coverage", {})
    min_per_split = {
        "train": int(reqs.get("min_train_per_class", 1)),
        "val": int(reqs.get("min_val_per_class", 1)),
        "test": int(reqs.get("min_test_per_class", 1)),
    }
    min_night = int(reqs.get("min_night_per_split", 1))
    min_locs = int(reqs.get("min_locations_per_split", 1))

    warnings_list: list[str] = []
    for s in ("train", "val", "test"):
        sub = df[df["split"] == s]
        if int(sub["is_night"].astype(bool).sum()) < min_night:
            warnings_list.append(f"{s}:night_images<{min_night}")
        if int(sub["location"].nunique()) < min_locs:
            warnings_list.append(f"{s}:locations<{min_locs}")
        for c in all_classes:
            cnt = int((sub["mapped_class_id"] == c).sum())
            if cnt < min_per_split[s]:
                warnings_list.append(f"{s}:class_{c}<{min_per_split[s]} (actual={cnt})")
            if s in {"val", "test"} and not ((sub["mapped_class_id"] == c) & sub["is_night"].eq(True)).any():
                warnings_list.append(f"{s}:class_{c}:no_accepted_night_images")

    return {"all_requirements_met": len(warnings_list) == 0, "limitations": warnings_list}
