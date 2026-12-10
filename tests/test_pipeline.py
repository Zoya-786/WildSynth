"""End-to-end CPU integration test for the Phase 1 data pipeline via CLI."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import pandas as pd

from night_wildlife.cli import main as cli_main
from tests.fixtures.mock_iwildcam import create_mock_iwildcam_dataset


class TestEndToEndDataPipeline(unittest.TestCase):
    def test_full_cpu_data_pipeline_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            raw_root = create_mock_iwildcam_dataset(root / "raw")
            out_root = root / "out"

            base_args = ["--data-root", str(raw_root), "--outputs-root", str(out_root)]
            for cmd in (
                ["preprocess"],
                ["inspect"],
                ["prepare-annotations"],
                ["split"],
                ["export-illumination-review", "--output", str(root / "review"), "--max-samples", "5"],
            ):
                rc = cli_main([*base_args, *cmd])
                self.assertEqual(rc, 0, f"CLI command {cmd} failed with exit code {rc}")
            review = root / "review" / "review.csv"
            labels = pd.read_csv(review, keep_default_na=False)
            labels.loc[0, ["reviewed_label", "reviewer", "review_status"]] = ["uncertain", "fixture-human", "reviewed"]
            labels.to_csv(review, index=False)
            for cmd in (
                ["import-illumination-review", "--manifest", str(review)],
                ["apply-illumination"],
                ["split"],
                ["prepare-yolo"],
                ["prepare-gan-data"],
                ["validate-datasets"],
                ["illumination-report"],
            ):
                rc = cli_main([*base_args, *cmd])
                self.assertEqual(rc, 0, f"CLI command {cmd} failed with exit code {rc}")

            # Verify expected artifacts exist
            self.assertTrue((out_root / "data/processed/metadata/master_metadata.csv").exists())
            self.assertTrue((out_root / "data/processed/metadata/object_annotations.csv").exists())
            self.assertTrue((out_root / "data/processed/splits/leakage_audit.json").exists())
            self.assertTrue((out_root / "data/processed/yolo/dataset_all.yaml").exists())
            self.assertTrue((out_root / "data/processed/yolo/dataset_night_train.yaml").exists())
            self.assertTrue((out_root / "data/processed/gan_ready/manifests/gan_domain_comparison.json").exists())
            self.assertTrue((out_root / "reports/eda/eda_summary.json").exists())
            self.assertEqual(len(list((out_root / "reports/illumination").glob("*/summary.json"))), 1)
            primary = out_root / "data" / "processed"
            revised = root / "new-output"
            new_args = ["--data-root", str(raw_root), "--outputs-root", str(revised)]
            for cmd in (
                ["preprocess"],
                ["prepare-annotations", "--reuse-from", str(primary / "metadata")],
                ["split", "--reuse-from", str(primary / "splits")],
            ):
                self.assertEqual(cli_main([*new_args, *cmd]), 0)
            for part in ("train", "val", "test"):
                relative = Path("splits") / f"{part}_manifest.csv"
                original = pd.read_csv(primary / relative)
                migrated = pd.read_csv(revised / "data" / "processed" / relative)
                self.assertEqual(original["image_id"].tolist(), migrated["image_id"].tolist())
            objects = Path("metadata") / "object_annotations.csv"
            self.assertEqual((primary / objects).read_bytes(), (revised / "data" / "processed" / objects).read_bytes())


if __name__ == "__main__":
    unittest.main()
