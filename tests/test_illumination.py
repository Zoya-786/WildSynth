"""Unit tests for timestamp and pixel-level illumination classification."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from PIL import Image
import numpy as np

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
        res_ir = classify_illumination(px_ir_like, "night")
        self.assertEqual(res_ir["final_illumination_domain"], "uncertain")
        self.assertFalse(res_ir["is_night"])

        # Low-light RGB night image (img_03: RGB (20,35,15))
        px_rgb_night = compute_pixel_quality_stats(self.train_dir / "img_03.jpg")
        self.assertFalse(px_rgb_night.is_grayscale_like)
        self.assertGreater(px_rgb_night.color_difference, 5.0)
        res_rgb = classify_illumination(px_rgb_night, "night")
        self.assertEqual(res_rgb["final_illumination_domain"], "uncertain")
        self.assertEqual(px_rgb_night.brightness_level, "low_light")  # mean around ~35-45 with inner box

        dark_mono = compute_pixel_quality_stats(self.train_dir / "img_08.jpg")
        res_dark = classify_illumination(dark_mono, "uncertain")
        self.assertTrue(res_dark["is_night"])
        self.assertTrue(res_dark["ir_like"])
        day = compute_pixel_quality_stats(self.train_dir / "img_01.jpg")
        self.assertFalse(day.extra["exif_present"])
        self.assertEqual(classify_illumination(day)["final_illumination_domain"], "day")
        self.assertTrue(classify_illumination(day, "night")["timestamp_disagreement"])

    def test_spotlight_and_rgb_arithmetic(self) -> None:
        pixels = np.full((96, 96, 3), 12, dtype=np.uint8)
        pixels[:48, :48] = (200, 160, 100)
        stats = compute_pixel_quality_stats(Image.fromarray(pixels))
        result = classify_illumination(stats, "day")
        self.assertEqual(result["final_illumination_domain"], "night")
        self.assertTrue(result["artificial_lighting_evidence"])
        self.assertFalse(result["ir_like"])
        self.assertAlmostEqual(sum(stats.extra[f"brightness_hist_{i}"] for i in range(8)), 1.0)
        self.assertGreater(stats.brightness_p90, stats.brightness_p50)
        red = compute_pixel_quality_stats(Image.new("RGB", (10, 10), (255, 0, 0)))
        self.assertAlmostEqual(red.color_difference, 170)


if __name__ == "__main__":
    unittest.main()
