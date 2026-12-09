"""Species selection and deterministic category-to-YOLO class ID mapping."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from night_wildlife.common.io_utils import write_json, write_yaml


@dataclass
class SpeciesMapping:
    """Deterministic mapping between original iWildCam category IDs and YOLO class IDs."""

    profile: str
    class_to_name: dict[int, str]
    name_to_class: dict[str, int]
    category_to_class: dict[int, int]
    category_to_name: dict[int, str]
    empty_category_ids: set[int]
    rare_species_categories: dict[str, list[int]]
    eligibility_report: list[dict[str, Any]]

    def map_category_ids(
        self, category_ids: list[int]
    ) -> tuple[int | None, str | None, str]:
        """Map a list of original category IDs for one image to YOLO class info.

        Returns:
            (mapped_class_id, mapped_species_name, status)
            status is one of:
              - 'mapped'
              - 'empty'
              - 'multi_class_ambiguous'
              - 'rare_excluded'
              - 'unmapped_species'
              - 'missing_annotation'
        """
        if not category_ids:
            return None, None, "missing_annotation"

        unique_cats = sorted(set(int(c) for c in category_ids))

        # Check mapped target classes first
        matched_classes = {
            self.category_to_class[c] for c in unique_cats if c in self.category_to_class
        }

        if len(matched_classes) > 1:
            return None, None, "multi_class_ambiguous"

        if len(matched_classes) == 1:
            # Also check if an unmapped non-empty animal category co-occurs
            non_empty_unmapped = [
                c
                for c in unique_cats
                if c not in self.category_to_class and c not in self.empty_category_ids
            ]
            if non_empty_unmapped:
                return None, None, "multi_class_ambiguous"
            cid = next(iter(matched_classes))
            return cid, self.class_to_name[cid], "mapped"

        # No target class matched; check if purely empty
        if all(c in self.empty_category_ids for c in unique_cats):
            return None, "empty", "empty"

        # Check if any belongs to tracked rare species
        rare_lookup = {
            cat_id: sp_name
            for sp_name, ids in self.rare_species_categories.items()
            for cat_id in ids
        }
        matched_rare = [rare_lookup[c] for c in unique_cats if c in rare_lookup]
        if matched_rare:
            return None, matched_rare[0], "rare_excluded"

        return None, None, "unmapped_species"

    def to_serializable(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "num_classes": len(self.class_to_name),
            "yolo_classes": {str(k): v for k, v in sorted(self.class_to_name.items())},
            "name_to_class_id": dict(self.name_to_class),
            "original_category_to_yolo_class": {
                str(k): v for k, v in sorted(self.category_to_class.items())
            },
            "original_category_to_species_name": {
                str(k): v for k, v in sorted(self.category_to_name.items())
            },
            "empty_category_ids": sorted(self.empty_category_ids),
            "rare_species_categories": self.rare_species_categories,
            "eligibility_report": self.eligibility_report,
        }

    def save(self, output_dir: Path) -> tuple[Path, Path]:
        """Save deterministic species mapping as JSON and YAML."""
        payload = self.to_serializable()
        json_path = write_json(output_dir / "species_mapping.json", payload)
        yaml_path = write_yaml(output_dir / "species_mapping.yaml", payload)
        return json_path, yaml_path


def _build_mapping_from_dict(
    profile: str,
    class_dict: dict[str, list[int]],
    empty_ids: list[int],
    rare_dict: dict[str, list[int]],
    eligibility_report: list[dict[str, Any]] | None = None,
) -> SpeciesMapping:
    class_to_name: dict[int, str] = {}
    name_to_class: dict[str, int] = {}
    category_to_class: dict[int, int] = {}
    category_to_name: dict[int, str] = {}

    for idx, (species_name, cat_ids) in enumerate(class_dict.items()):
        class_to_name[idx] = species_name
        name_to_class[species_name] = idx
        for raw_cid in cat_ids:
            cid = int(raw_cid)
            if cid in category_to_class:
                raise ValueError(
                    f"Category ID {cid} is assigned to multiple classes "
                    f"({category_to_name[cid]} and {species_name})."
                )
            category_to_class[cid] = idx
            category_to_name[cid] = species_name

    return SpeciesMapping(
        profile=profile,
        class_to_name=class_to_name,
        name_to_class=name_to_class,
        category_to_class=category_to_class,
        category_to_name=category_to_name,
        empty_category_ids={int(c) for c in empty_ids},
        rare_species_categories={
            k: [int(x) for x in v] for k, v in rare_dict.items()
        },
        eligibility_report=eligibility_report or [],
    )


def evaluate_all_eligible_species(
    classes_cfg: dict[str, Any],
    stats_df: pd.DataFrame,
) -> tuple[dict[str, list[int]], list[dict[str, Any]]]:
    """Select species meeting all_eligible_requirements from per-category dataset statistics.

    Expected columns in stats_df:
      category_id, category_name, total_images, usable_annotations,
      night_images, camera_locations, sequences
    """
    reqs = classes_cfg.get("all_eligible_requirements", {})
    min_total = int(reqs.get("min_total_images", 500))
    min_usable = int(reqs.get("min_usable_annotations", 300))
    min_night = int(reqs.get("min_night_images", 100))
    min_locs = int(reqs.get("min_camera_locations", 5))
    min_seqs = int(reqs.get("min_sequences", 20))
    excluded = {int(c) for c in reqs.get("exclude_categories", [0])}

    eligible: dict[str, list[int]] = {}
    report: list[dict[str, Any]] = []

    sorted_df = stats_df.sort_values(
        by=["total_images", "category_id"], ascending=[False, True]
    )
    for row in sorted_df.itertuples(index=False):
        cid = int(row.category_id)
        name = str(row.category_name).strip().replace(" ", "_")
        if cid in excluded:
            reasons = ["excluded_category"]
        else:
            reasons = []
            if int(row.total_images) < min_total:
                reasons.append(f"total_images<{min_total}")
            if int(row.usable_annotations) < min_usable:
                reasons.append(f"usable_annotations<{min_usable}")
            if int(row.night_images) < min_night:
                reasons.append(f"night_images<{min_night}")
            if int(row.camera_locations) < min_locs:
                reasons.append(f"camera_locations<{min_locs}")
            if int(row.sequences) < min_seqs:
                reasons.append(f"sequences<{min_seqs}")

        is_eligible = len(reasons) == 0
        if is_eligible:
            # Ensure unique class key if two distinct categories normalize to the same text
            key = name if name not in eligible else f"{name}_{cid}"
            eligible[key] = [cid]

        report.append(
            {
                "category_id": cid,
                "category_name": str(row.category_name),
                "total_images": int(row.total_images),
                "usable_annotations": int(row.usable_annotations),
                "night_images": int(row.night_images),
                "camera_locations": int(row.camera_locations),
                "sequences": int(row.sequences),
                "eligible": is_eligible,
                "exclusion_reasons": ";".join(reasons),
            }
        )

    return eligible, report


def build_species_mapping(
    classes_cfg: dict[str, Any],
    profile_override: str | None = None,
    category_stats_df: pd.DataFrame | None = None,
) -> SpeciesMapping:
    """Build deterministic SpeciesMapping according to active profile."""
    profile = profile_override or classes_cfg.get("active_profile", "default")
    empty_ids = list(classes_cfg.get("empty_categories", [0]))
    rare_dict = dict(classes_cfg.get("rare_species", {}))

    if profile == "default":
        class_dict = dict(classes_cfg.get("classes", {}))
        return _build_mapping_from_dict(profile, class_dict, empty_ids, rare_dict)

    if profile == "custom":
        class_dict = dict(classes_cfg.get("custom_classes", {}))
        if not class_dict:
            raise ValueError("active_profile is 'custom' but 'custom_classes' in configs/classes.yaml is empty.")
        return _build_mapping_from_dict(profile, class_dict, empty_ids, rare_dict)

    if profile == "rare_analysis":
        class_dict = dict(classes_cfg.get("rare_species", {}))
        if not class_dict:
            raise ValueError("active_profile is 'rare_analysis' but 'rare_species' is empty.")
        return _build_mapping_from_dict(profile, class_dict, empty_ids, {})

    if profile == "all_eligible":
        if category_stats_df is None or category_stats_df.empty:
            raise ValueError("all_eligible profile requires computed per-category dataset statistics.")
        eligible_dict, report = evaluate_all_eligible_species(classes_cfg, category_stats_df)
        return _build_mapping_from_dict(profile, eligible_dict, empty_ids, rare_dict, report)

    raise ValueError(f"Unsupported species profile: {profile}")
