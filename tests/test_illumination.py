"""Unit tests for timestamp and pixel-level illumination classification."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from night_wildlife.preprocessing.illumination import (
    classify_brightness_level,
    classify_illumination,
    classify_timestamp_condition,
    compute_pixel_quality_stats,
)
from tests.fixtures.mock_iwildcam import create_mock_iwildcam_dataset


class TestIllumination(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.data_root = create_mock_iwildcam_dataset(Path(self.tmp.name) / "raw")
        self.train_dir = self.data_root / "train"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_timestamp_rules(self) -> None:
        self.assertEqual(classify_timestamp_condition("2020-05-01 10:15:00.000"), "day")
        self.assertEqual(classify_timestamp_condition("2020-05-01 23:10:00.000"), "night")
        self.assertEqual(classify_timestamp_condition("2020-05-02 01:30:00.000"), "night")
        self.assertEqual(classify_timestamp_condition("2020-05-05 18:30:00.000"), "twilight")
        self.assertEqual(classify_timestamp_condition("2020-05-05 05:30:00.000"), "twilight")
        self.assertEqual(classify_timestamp_condition("not-a-timestamp"), "uncertain")
        self.assertEqual(classify_timestamp_condition(""), "uncertain")

    def test_brightness_and_illumination_classification(self) -> None:
        self.assertEqual(classify_brightness_level(15.0), "extremely_dark")
        self.assertEqual(classify_brightness_level(45.0), "low_light")
        self.assertEqual(classify_brightness_level(80.0), "moderate")
        self.assertEqual(classify_brightness_level(140.0), "bright")

        # Grayscale-like night image (img_02: RGB (90,90,90))
        px_ir_like = compute_pixel_quality_stats(self.train_dir / "img_02.jpg")
        self.assertTrue(px_ir_like.is_grayscale_like)
        self.assertAlmostEqual(px_ir_like.color_difference, 0.0, places=2)
        res_ir = classify_illumination("night", px_ir_like.brightness_level, px_ir_like.is_grayscale_like)
        self.assertEqual(res_ir["illumination_type"], "night_ir_like")
        self.assertTrue(res_ir["is_night"])

        # Low-light RGB night image (img_03: RGB (20,35,15))
        px_rgb_night = compute_pixel_quality_stats(self.train_dir / "img_03.jpg")
        self.assertFalse(px_rgb_night.is_grayscale_like)
        self.assertGreater(px_rgb_night.color_difference, 5.0)
        res_rgb = classify_illumination("night", px_rgb_night.brightness_level, px_rgb_night.is_grayscale_like)
        self.assertEqual(res_rgb["illumination_type"], "night_rgb")
        self.assertEqual(px_rgb_night.brightness_level, "low_light")  # mean around ~35-45 with inner box

        # Uncertain timestamp must not be marked is_night=True automatically
        res_unc = classify_illumination("uncertain", "extremely_dark", True)
        self.assertEqual(res_unc["illumination_type"], "uncertain")
        self.assertFalse(res_unc["is_night"])


if __name__ == "__main__":
    unittest.main()
