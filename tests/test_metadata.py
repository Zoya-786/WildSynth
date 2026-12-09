"""Unit tests for metadata parsing, species mapping, and config validation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from night_wildlife.common.config import load_project_config
from night_wildlife.common.species import build_species_mapping
from night_wildlife.preprocessing.metadata import parse_images_metadata
from tests.fixtures.mock_iwildcam import create_mock_iwildcam_dataset


class TestMetadataAndSpecies(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data_root = create_mock_iwildcam_dataset(self.root / "raw")
        self.cfg = load_project_config(
            data_root_override=self.data_root,
            outputs_root_override=self.root / "out",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_parse_images_metadata_handles_repeated_and_multi_annotations(self) -> None:
        df, audit = parse_images_metadata(
            self.cfg.train_annotations_path, self.cfg.train_images_dir
        )
        self.assertEqual(len(df), 25)
        self.assertEqual(audit["duplicate_image_category_pairs"], 1)  # img_02 has [378, 378]

        img02 = df[df["image_id"] == "img_02"].iloc[0]
        self.assertEqual(img02["original_category_ids"], "378")
        self.assertEqual(img02["num_raw_annotations"], 2)

        img16 = df[df["image_id"] == "img_16"].iloc[0]
        self.assertEqual(img16["original_category_ids"], "380;90")
        self.assertEqual(img16["num_unique_categories"], 2)

    def test_default_species_mapping_non_contiguous_ids(self) -> None:
        mapping = build_species_mapping(self.cfg.classes)
        self.assertEqual(mapping.class_to_name[0], "deer")
        self.assertEqual(mapping.class_to_name[5], "zebra")
        self.assertEqual(mapping.map_category_ids([380]), (0, "deer", "mapped"))
        self.assertEqual(mapping.map_category_ids([378]), (0, "deer", "mapped"))
        self.assertEqual(mapping.map_category_ids([90]), (1, "elephant", "mapped"))
        self.assertEqual(mapping.map_category_ids([0]), (None, "empty", "empty"))
        self.assertEqual(mapping.map_category_ids([154]), (None, "tiger", "rare_excluded"))
        self.assertEqual(mapping.map_category_ids([380, 90]), (None, None, "multi_class_ambiguous"))

    def test_all_eligible_species_profile(self) -> None:
        stats = pd.DataFrame(
            [
                {
                    "category_id": 10,
                    "category_name": "leopardus pardalis",
                    "total_images": 1000,
                    "usable_annotations": 800,
                    "night_images": 500,
                    "camera_locations": 12,
                    "sequences": 100,
                },
                {
                    "category_id": 154,
                    "category_name": "panthera tigris",
                    "total_images": 55,
                    "usable_annotations": 40,
                    "night_images": 15,
                    "camera_locations": 3,
                    "sequences": 10,
                },
            ]
        )
        mapping = build_species_mapping(
            self.cfg.classes, profile_override="all_eligible", category_stats_df=stats
        )
        self.assertEqual(list(mapping.class_to_name.values()), ["leopardus_pardalis"])
        self.assertEqual(len(mapping.eligibility_report), 2)
        self.assertFalse(mapping.eligibility_report[1]["eligible"])


if __name__ == "__main__":
    unittest.main()
