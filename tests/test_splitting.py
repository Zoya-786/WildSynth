"""Unit tests for deterministic location/sequence/duplicate-safe splitting & leakage audit."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from night_wildlife.annotations.megadetector import process_megadetector_annotations
from night_wildlife.common.config import load_project_config
from night_wildlife.preprocessing.pipeline import run_preprocessing
from night_wildlife.splitting.splitter import audit_split_leakage, run_splitting
from tests.fixtures.mock_iwildcam import create_mock_iwildcam_dataset


class TestSplittingAndLeakage(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data_root = create_mock_iwildcam_dataset(self.root / "raw")
        self.cfg = load_project_config(
            data_root_override=self.data_root,
            outputs_root_override=self.root / "out",
        )
        # Use permissive mode and higher negative ratio so mock dataset has rich split population
        self.cfg.preprocessing["annotations"]["pseudo_label_mode"] = "permissive"
        self.cfg.preprocessing["annotations"]["max_negative_to_positive_ratio"] = 1.0

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_deterministic_leakage_free_splitting(self) -> None:
        run_preprocessing(self.cfg)
        process_megadetector_annotations(self.cfg)
        res1 = run_splitting(self.cfg)
        self.assertTrue(res1["leakage_audit"]["leakage_free"])
        self.assertGreater(res1["counts"]["train"], 0)
        self.assertGreater(res1["counts"]["val"], 0)
        self.assertGreater(res1["counts"]["test"], 0)
        self.assertGreater(res1["counts"]["train"], res1["counts"]["val"])

        # Re-run with same seed -> identical fingerprint
        res2 = run_splitting(self.cfg)
        self.assertEqual(res1["split_fingerprint"], res2["split_fingerprint"])

        # Verify img_01 (loc 1) and img_20_dup (loc 13, exact duplicate of img_01) are in SAME split
        assign = pd.read_csv(self.cfg.splits_dir / "split_assignments.csv", dtype={"image_id": str})
        by_id = assign.set_index("image_id")
        self.assertEqual(by_id.loc["img_01", "split"], by_id.loc["img_20", "split"])
        # Verify img_01 and img_02 (same location & sequence) are in SAME split
        self.assertEqual(by_id.loc["img_01", "split"], by_id.loc["img_02", "split"])

    def test_leakage_audit_detects_cross_split_leakage(self) -> None:
        bad_df = pd.DataFrame(
            [
                {"image_id": "a", "location": "1", "sequence_id": "s1", "duplicate_group": "", "content_hash": "h1", "split": "train"},
                {"image_id": "b", "location": "1", "sequence_id": "s2", "duplicate_group": "", "content_hash": "h2", "split": "val"},
            ]
        )
        audit = audit_split_leakage(bad_df)
        self.assertFalse(audit["leakage_free"])
        self.assertIn("train_vs_val", audit["overlaps"]["location"])


if __name__ == "__main__":
    unittest.main()
