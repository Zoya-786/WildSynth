"""Deterministic location/sequence/duplicate-grouped dataset splitting and leakage audit."""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from night_wildlife.common.config import ProjectConfig, compute_dict_fingerprint
from night_wildlife.common.io_utils import ensure_dir, write_json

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
    key_cols: list[str] = [str(grouping.get("primary_key", "location"))]
    if grouping.get("enforce_sequence_isolation", True):
        key_cols.append("sequence_id")
    if grouping.get("enforce_duplicate_isolation", True):
        key_cols.extend(["duplicate_group", "content_hash"])
    if grouping.get("enforce_near_duplicate_isolation", False):
        key_cols.append("near_duplicate_group")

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


def run_splitting(cfg: ProjectConfig) -> dict[str, Any]:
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
    df["split"] = split_col

    splits_dir = ensure_dir(cfg.splits_dir)
    for s in split_names:
        df[df["split"] == s].to_csv(splits_dir / f"{s}_manifest.csv", index=False)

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

    leakage_audit = audit_split_leakage(df)
    coverage_report = check_split_coverage(df, split_cfg, all_classes)

    split_fingerprint = compute_dict_fingerprint(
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


def audit_split_leakage(df: pd.DataFrame) -> dict[str, Any]:
    """Verify zero overlap across splits for image_id, location, sequence_id, duplicate_group, content_hash."""
    splits = ("train", "val", "test")
    cols = ["image_id", "location", "sequence_id", "duplicate_group", "content_hash"]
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

    return {"all_requirements_met": len(warnings_list) == 0, "limitations": warnings_list}
