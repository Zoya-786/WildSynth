"""End-to-end CPU integration test for the Phase 1 data pipeline via CLI."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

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
                ["prepare-yolo"],
                ["prepare-gan-data"],
                ["validate-datasets"],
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


if __name__ == "__main__":
    unittest.main()
