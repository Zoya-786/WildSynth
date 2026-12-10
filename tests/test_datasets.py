"""Unit tests for YOLO dataset builder, validation, and GAN-ready domain manifests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml

from night_wildlife.annotations.masks import inspect_and_associate_masks
from night_wildlife.annotations.megadetector import process_megadetector_annotations
from night_wildlife.common.config import load_project_config
from night_wildlife.datasets.gan_builder import build_gan_ready_dataset
from night_wildlife.datasets.yolo_builder import build_yolo_dataset, validate_yolo_dataset
from night_wildlife.preprocessing.pipeline import run_preprocessing
from night_wildlife.splitting.splitter import run_splitting
from tests.fixtures.mock_iwildcam import create_mock_iwildcam_dataset


class TestDatasets(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data_root = create_mock_iwildcam_dataset(self.root / "raw")
        self.cfg = load_project_config(
            data_root_override=self.data_root,
            outputs_root_override=self.root / "out",
        )
        self.cfg.preprocessing["annotations"]["pseudo_label_mode"] = "permissive"
        self.cfg.preprocessing["annotations"]["max_negative_to_positive_ratio"] = 1.0

        run_preprocessing(self.cfg)
        process_megadetector_annotations(self.cfg)
        inspect_and_associate_masks(self.cfg)
        run_splitting(self.cfg)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_yolo_dataset_and_validation(self) -> None:
        info = build_yolo_dataset(self.cfg)
        self.assertTrue(info["validation"]["valid"])

        # Verify YAML configurations exist and share contiguous 6-class mapping
        for yaml_name in ("dataset.yaml", "dataset_all.yaml", "dataset_night_train.yaml", "dataset_eval_night.yaml"):
            yp = self.cfg.yolo_dir / yaml_name
            self.assertTrue(yp.exists(), f"Missing {yaml_name}")
            loaded = yaml.safe_load(yp.read_text(encoding="utf-8"))
            self.assertEqual(loaded["nc"], 6)
            self.assertEqual(loaded["names"][0], "deer")

        # Verify negative image label is empty
        neg_lbl = self.cfg.yolo_dir / "labels" / "train" / "img_13.txt"
        val_neg_lbl = self.cfg.yolo_dir / "labels" / "val" / "img_13.txt"
        test_neg_lbl = self.cfg.yolo_dir / "labels" / "test" / "img_13.txt"
        found_neg = [p for p in (neg_lbl, val_neg_lbl, test_neg_lbl) if p.exists()]
        self.assertEqual(len(found_neg), 1)
        self.assertEqual(found_neg[0].read_text(encoding="utf-8").strip(), "")
        yolo = self.cfg.yolo_dir / "manifests"
        for part in ("train", "val", "test"):
            source = pd.read_csv(self.cfg.splits_dir / f"{part}_manifest.csv")
            uncertain = set(source.loc[source["final_illumination_domain"].eq("uncertain"), "filename"])
            accepted = {Path(line).name for line in (yolo / f"{part}_night.txt").read_text().splitlines()}
            self.assertTrue(uncertain.isdisjoint(accepted))
        self.assertTrue((yolo / "test_night_reviewed.txt").is_file())
        self.assertTrue((yolo / "test_night_inferred.txt").is_file())

        # Verify validation catches tampering (e.g., invalid class ID)
        lbl_files = list((self.cfg.yolo_dir / "labels" / "train").glob("*.txt"))
        pos_lbl = next(p for p in lbl_files if p.read_text(encoding="utf-8").strip())
        orig_text = pos_lbl.read_text(encoding="utf-8")
        pos_lbl.write_text("99 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            validate_yolo_dataset(self.cfg)
        pos_lbl.write_text(orig_text, encoding="utf-8")

    def test_gan_ready_strictly_uses_train_split(self) -> None:
        gan_report = build_gan_ready_dataset(self.cfg)
        self.assertTrue(gan_report["source_split_strictly_train"])

        val_df = pd.read_csv(self.cfg.splits_dir / "val_manifest.csv", dtype={"image_id": str})
        test_df = pd.read_csv(self.cfg.splits_dir / "test_manifest.csv", dtype={"image_id": str})
        forbidden_ids = set(val_df["image_id"]) | set(test_df["image_id"])

        for dom in ("trainA_manifest.csv", "trainB_manifest.csv"):
            dom_df = pd.read_csv(self.cfg.gan_ready_dir / "manifests" / dom, dtype={"image_id": str})
            self.assertTrue((dom_df["split"] == "train").all())
            self.assertEqual(len(set(dom_df["image_id"]) & forbidden_ids), 0)


if __name__ == "__main__":
    unittest.main()
