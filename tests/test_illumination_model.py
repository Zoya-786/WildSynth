"""Exercise review validation, grouped model fitting and visual-only abstention."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from night_wildlife.common.config import load_project_config
from night_wildlife.common.io_utils import write_json
from night_wildlife.preprocessing.illumination import compute_pixel_quality_stats
from night_wildlife.preprocessing.illumination_model import FEATURES, _predict, apply_illumination, train_illumination_classifier
from night_wildlife.preprocessing.illumination_review import export_illumination_review, import_illumination_review
from tests.fixtures.mock_iwildcam import create_mock_iwildcam_dataset


class TestIlluminationModel(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        raw = create_mock_iwildcam_dataset(self.root / "raw")
        self.cfg = load_project_config(data_root_override=raw, outputs_root_override=self.root / "out")
        self.cfg.ensure_output_dirs()
        self.cfg.preprocessing["illumination"]["classifier"].update(
            folds=3, min_per_class=3, n_estimators=12, min_samples_leaf=1, workers=1,
        )
        examples = {"day": "img_01.jpg", "night": "img_08.jpg", "twilight": "img_06.jpg"}
        rows, reviews = [], []
        for camera in range(8):
            partition = "train" if camera < 6 else ("val" if camera == 6 else "test")
            for label, filename in examples.items():
                path = raw / "train" / filename
                quality = compute_pixel_quality_stats(path)
                row = {key: value for key, value in vars(quality).items() if key != "extra"}
                row.update(quality.extra)
                image_id = f"{camera}-{label}"
                row.update(
                    image_id=image_id, location=f"cam{camera}", sequence_id=image_id,
                    effective_image_path=str(path), original_species_names="example", split=partition,
                    visual_condition="uncertain", timestamp_condition="night", grayscale_like=quality.is_grayscale_like,
                    illumination_confidence="weak", illumination_evidence="fixture", exif_camera_model="mock",
                    timestamp_disagreement=False, artificial_lighting_evidence=False, exif_flash_fired=False,
                    annotation_source="from_test_fixture",
                )
                rows.append(row)
                reviews.append(dict(image_id=image_id, reviewed_label=label, reviewer="fixture-reviewer",
                                    review_notes="", review_status="reviewed", reviewed_attributes="",
                                    review_mode="assisted" if partition == "train" else "blind"))
        self.frame = pd.DataFrame(rows)
        self.reviews = pd.DataFrame(reviews)
        self.frame.to_csv(self.cfg.metadata_dir / "master_metadata.csv", index=False)
        for partition, part in self.frame.groupby("split"):
            part.to_csv(self.cfg.splits_dir / f"{partition}_manifest.csv", index=False)
        write_json(self.cfg.splits_dir / "split_fingerprint.json", {"split_fingerprint": "fixture"})
        self.review_path = self.root / "input.csv"

    def save_reviews(self, frame=None):
        (self.reviews if frame is None else frame).to_csv(self.review_path, index=False)
        return import_illumination_review(self.cfg, self.review_path)

    def test_review_validation_and_blind_export(self):
        output = self.root / "review"
        result = export_illumination_review(self.cfg, output, "blind", "test")
        self.assertEqual(result["images"], 3)
        blind = pd.read_csv(output / "review.csv")
        self.assertNotIn("preliminary_label", blind)
        self.assertNotIn("timestamp_condition", blind)
        self.assertTrue((output / "sheet_001.jpg").is_file())
        for column, value, error in (
            ("reviewed_label", "dawn", "Invalid illumination label"),
            ("review_status", "done", "Invalid review status"),
            ("image_id", "missing", "Unknown or unreadable"),
        ):
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, error):
                invalid = self.reviews.copy()
                invalid.loc[0, column] = value
                self.save_reviews(invalid)
        self.save_reviews()
        conflicting = self.reviews.iloc[[0]].assign(reviewed_label="night")
        with self.assertRaisesRegex(ValueError, "Conflicting reviews"):
            self.save_reviews(conflicting)

    def test_grouped_training_manual_precedence_and_abstention(self):
        import joblib
        import numpy as np

        self.save_reviews()
        result = train_illumination_classifier(self.cfg, self.root / "models")
        self.assertEqual(result["samples"], 18)
        for fold in result["folds"]:
            used = set(fold["fit_locations"]) | set(fold["validation_locations"])
            self.assertTrue(set(fold["fit_locations"]).isdisjoint(fold["validation_locations"]))
            self.assertTrue(used.isdisjoint({"cam6", "cam7"}))
        self.assertTrue(set(result["features"]).isdisjoint({"timestamp", "location", "image_id"}))
        self.assertEqual(result["metrics"]["coverage"], 1.0)
        model_file = Path(result["artifact"])
        model = joblib.load(model_file)["model"]
        raw, _, accepted = _predict(model, self.frame[list(FEATURES)], 0.75)
        self.assertTrue(np.array_equal(raw, accepted))
        class MixedVotes:
            classes_ = np.array(["day", "night"])

            def predict_proba(self, features):
                return np.repeat([[0.51, 0.49]], len(features), axis=0)

        _, _, abstained = _predict(MixedVotes(), self.frame[list(FEATURES)], 0.75)
        self.assertTrue((abstained == "uncertain").all())
        apply_illumination(self.cfg, model_file)
        after = pd.read_csv(self.cfg.metadata_dir / "master_metadata.csv")
        self.assertTrue(after["illumination_source"].eq("manual_review").all())
        self.assertTrue(after["annotation_source"].eq("from_test_fixture").all())
        self.assertTrue(after["is_night"].eq(after["final_illumination_domain"].eq("night")).all())

    def test_insufficient_coverage_fails_without_random_image_split(self):
        self.save_reviews(self.reviews.iloc[:3])
        with self.assertRaisesRegex(ValueError, "Insufficient reviewed class or camera coverage"):
            train_illumination_classifier(self.cfg, self.root / "models")
