"""Unit tests for MegaDetector bbox conversion, pseudo-labeling, negatives, review, and masks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from night_wildlife.annotations.masks import inspect_and_associate_masks
from night_wildlife.annotations.megadetector import (
    load_train_megadetector_entries,
    process_megadetector_annotations,
    validate_and_convert_bbox,
)
from night_wildlife.annotations.review import export_review_batch, import_reviewed_annotations
from night_wildlife.common.config import load_project_config
from night_wildlife.preprocessing.pipeline import run_preprocessing
from tests.fixtures.mock_iwildcam import create_mock_iwildcam_dataset


class TestAnnotationsAndMasks(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data_root = create_mock_iwildcam_dataset(self.root / "raw")
        self.cfg = load_project_config(
            data_root_override=self.data_root,
            outputs_root_override=self.root / "out",
        )
        # Disable EDA plots/sheets during unit tests
        self.cfg.preprocessing["eda"]["generate_plots"] = False
        self.cfg.preprocessing["eda"]["generate_contact_sheets"] = False

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_bbox_validation_and_yolo_conversion(self) -> None:
        # Spec example: 0.534, 0.464, 0.091, 0.249 -> x_center=0.5795, y_center=0.5885
        conv, status = validate_and_convert_bbox(["0.534", "0.464", "0.091", "0.249"])
        self.assertEqual(status, "valid")
        assert conv is not None
        self.assertAlmostEqual(conv.x_center, 0.5795, places=4)
        self.assertAlmostEqual(conv.y_center, 0.5885, places=4)
        self.assertFalse(conv.clipped)

        # Partially out-of-bounds box clipping
        oob, status2 = validate_and_convert_bbox([0.85, 0.80, 0.30, 0.30])
        self.assertEqual(status2, "valid")
        assert oob is not None
        self.assertTrue(oob.clipped)
        self.assertTrue(oob.significant_clip)
        self.assertAlmostEqual(oob.width, 0.15, places=4)
        self.assertAlmostEqual(oob.height, 0.20, places=4)

        # Zero-area & non-finite rejections
        self.assertEqual(validate_and_convert_bbox([0.2, 0.2, 0.0, 0.3])[1], "non_positive_dimensions")
        self.assertEqual(validate_and_convert_bbox([float("nan"), 0.2, 0.2, 0.3])[1], "non_finite_bbox")
        self.assertEqual(validate_and_convert_bbox([1.2, 0.2, 0.2, 0.3])[1], "completely_out_of_bounds")

    def test_megadetector_filters_test_entries(self) -> None:
        matched, stats = load_train_megadetector_entries(
            self.cfg.megadetector_path, target_filenames={"img_01.jpg", "official_test_001.jpg"}
        )
        self.assertIn("img_01.jpg", matched)
        self.assertNotIn("official_test_001.jpg", matched)
        self.assertEqual(stats["non_train_entries_skipped"], 1)

    def test_conservative_vs_permissive_and_masks_and_review(self) -> None:
        run_preprocessing(self.cfg)
        summary = process_megadetector_annotations(self.cfg)
        mask_report = inspect_and_associate_masks(self.cfg)

        master = pd.read_csv(self.cfg.metadata_dir / "master_metadata.csv", dtype={"image_id": str})
        by_id = master.set_index("image_id")

        # img_05 has 2 valid animal boxes -> flagged in conservative mode
        self.assertEqual(by_id.loc["img_05", "eligibility_status"], "flagged_review")
        self.assertEqual(by_id.loc["img_05", "annotation_review_status"], "needs_review_multi_box")

        # img_07 has 1 animal + 1 person -> person excluded, animal kept
        self.assertEqual(by_id.loc["img_07", "eligibility_status"], "eligible_positive")
        self.assertEqual(int(by_id.loc["img_07", "num_valid_boxes"]), 1)

        # img_14 empty with conf 0.65 >= 0.20 -> rejected
        self.assertEqual(by_id.loc["img_14", "eligibility_status"], "excluded")
        # img_13 empty with conf 0.10 < 0.20 -> eligible_negative (subject to ratio cap)
        self.assertIn(
            by_id.loc["img_13", "eligibility_status"],
            {"eligible_negative", "excluded_negative_cap"},
        )
        # img_21 has zero-area + conf 0.40 -> missing valid box
        self.assertEqual(by_id.loc["img_21", "eligibility_status"], "excluded")

        # Masks matched
        self.assertEqual(mask_report["total_images_with_mask"], 2)
        self.assertTrue(bool(by_id.loc["img_01", "mask_available"]))

        # Test manual review export + import
        manifest_path = export_review_batch(self.cfg, max_samples=5)
        rev_df = pd.read_csv(manifest_path, dtype={"image_id": str})
        rev_df.loc[rev_df["image_id"] == "img_05", "new_review_status"] = "independently_verified"
        rev_df.to_csv(manifest_path, index=False)
        imp = import_reviewed_annotations(self.cfg, manifest_path)
        self.assertGreaterEqual(imp["updated_images"], 1)

        # Test permissive mode allows multi-box single-species img_05
        self.cfg.preprocessing["annotations"]["pseudo_label_mode"] = "permissive"
        summary_perm = process_megadetector_annotations(self.cfg)
        master_perm = pd.read_csv(self.cfg.metadata_dir / "master_metadata.csv", dtype={"image_id": str}).set_index("image_id")
        self.assertEqual(master_perm.loc["img_05", "eligibility_status"], "eligible_positive")
        self.assertGreater(summary_perm["eligible_object_annotations"], summary["eligible_object_annotations"])


if __name__ == "__main__":
    unittest.main()
