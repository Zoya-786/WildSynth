"""Unit tests for image integrity verification and exact duplicate detection."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from night_wildlife.preprocessing.duplicates import _bucketed_near_duplicates, assign_duplicate_groups, compute_file_hash
from night_wildlife.preprocessing.integrity import verify_single_image
from tests.fixtures.mock_iwildcam import create_mock_iwildcam_dataset


class TestIntegrityAndDuplicates(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data_root = create_mock_iwildcam_dataset(self.root / "raw")
        self.train_dir = self.data_root / "train"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_valid_missing_and_corrupt_images(self) -> None:
        valid_res = verify_single_image(self.train_dir / "img_01.jpg")
        self.assertTrue(valid_res.file_exists)
        self.assertEqual(valid_res.integrity_status, "valid")
        self.assertEqual((valid_res.width, valid_res.height), (64, 48))

        missing_res = verify_single_image(self.train_dir / "img_18_missing.jpg")
        self.assertFalse(missing_res.file_exists)
        self.assertEqual(missing_res.integrity_status, "missing")

        corrupt_res = verify_single_image(self.train_dir / "img_19_corrupt.jpg", strict_decode=True)
        self.assertTrue(corrupt_res.file_exists)
        self.assertEqual(corrupt_res.integrity_status, "corrupted")

        bad_ext = self.train_dir / "bad.txt"
        bad_ext.write_text("hello", encoding="utf-8")
        ext_res = verify_single_image(bad_ext)
        self.assertEqual(ext_res.integrity_status, "invalid_extension")

    def test_exact_duplicate_grouping(self) -> None:
        h1 = compute_file_hash(self.train_dir / "img_01.jpg")
        h2 = compute_file_hash(self.train_dir / "img_20_dup.jpg")
        h3 = compute_file_hash(self.train_dir / "img_03.jpg")
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)

        df = pd.DataFrame(
            [
                {"image_id": "img_01", "content_hash": h1},
                {"image_id": "img_20", "content_hash": h2},
                {"image_id": "img_03", "content_hash": h3},
            ]
        )
        grouped = assign_duplicate_groups(df)
        self.assertEqual(grouped.loc[0, "duplicate_group"], grouped.loc[1, "duplicate_group"])
        self.assertNotEqual(grouped.loc[0, "duplicate_group"], "")
        self.assertEqual(grouped.loc[2, "duplicate_group"], "")

    def test_near_duplicate_detected_when_all_old_prefixes_differ(self):
        groups = _bucketed_near_duplicates(["0000000000000000", "0001000100010001", "ffffffffffffffff"])
        self.assertTrue(groups[0])
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(groups[2], "")


if __name__ == "__main__":
    unittest.main()
