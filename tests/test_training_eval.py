"""CPU unit tests for baseline training plans, smoke-test prep, and evaluation reporting."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from night_wildlife.annotations.megadetector import process_megadetector_annotations
from night_wildlife.common.config import load_project_config
from night_wildlife.datasets.yolo_builder import build_yolo_dataset
from night_wildlife.evaluation.evaluator import (
    build_comparison_reports,
    compute_f1_score,
    inspect_test_ground_truth_provenance,
    summarize_subset_support,
)
from night_wildlife.preprocessing.pipeline import run_preprocessing
from night_wildlife.splitting.splitter import run_splitting
from night_wildlife.training.trainer import build_training_plan, train_baseline
from tests.fixtures.mock_iwildcam import create_mock_iwildcam_dataset


class TestTrainingAndEvaluation(unittest.TestCase):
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
        run_splitting(self.cfg)
        build_yolo_dataset(self.cfg)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_baseline_a_and_b_plans_are_independent_and_consistent(self) -> None:
        plan_a = build_training_plan(self.cfg, "baseline_A")
        plan_b = build_training_plan(self.cfg, "baseline_B")

        # Both must initialize independently from yolov8n.pt (never B from A)
        self.assertEqual(plan_a["model_source"], "yolov8n.pt")
        self.assertEqual(plan_b["model_source"], "yolov8n.pt")

        # Explicit optimizer and augmentation settings match
        self.assertEqual(plan_a["ultralytics_args"]["optimizer"], "AdamW")
        self.assertEqual(plan_b["ultralytics_args"]["optimizer"], "AdamW")
        self.assertEqual(plan_a["ultralytics_args"]["hsv_v"], 0.0)
        self.assertEqual(plan_b["ultralytics_args"]["hsv_v"], 0.0)

        # Experiment A uses all train images; Experiment B uses strictly fewer or equal (night-only)
        self.assertGreaterEqual(
            plan_a["training_budget"]["num_train_images"],
            plan_b["training_budget"]["num_train_images"],
        )

        # Dry-run writes snapshot without attempting GPU training
        dry = train_baseline(self.cfg, "baseline_A", smoke_test=True, dry_run=True)
        self.assertEqual(dry["status"], "dry_run")
        self.assertTrue((self.cfg.experiments_dir / "baseline_A" / "smoke_test_plan.json").exists())

        # Resume without existing checkpoint fails cleanly
        with self.assertRaises(FileNotFoundError):
            build_training_plan(self.cfg, "baseline_A", resume=True)

    def test_evaluation_support_provenance_and_comparison_tables(self) -> None:
        self.assertAlmostEqual(compute_f1_score(0.8, 0.4), 0.533333, places=4)
        self.assertEqual(compute_f1_score(0.0, 0.0), 0.0)

        prov = inspect_test_ground_truth_provenance(self.cfg)
        self.assertEqual(prov["gt_provenance"], "provisional_pseudo_label")

        sup_all = summarize_subset_support(self.cfg, self.cfg.yolo_dir / "dataset_eval_all.yaml")
        self.assertGreater(sup_all["num_images"], 0)
        self.assertEqual(len(sup_all["names"]), 6)

        # Verify comparison report generation using synthetic in-memory metric dicts (no GPU needed)
        mock_reports = {
            "baseline_A": {
                "gt_provenance": prov,
                "training_budget": {"num_train_images": 13, "epochs": 50, "total_optimization_steps": 50},
                "subsets": {
                    "night": {"status": "evaluated", "num_images": 2, "num_boxes": 2, "precision": 0.5, "recall": 0.5, "f1_score": 0.5, "mAP50": 0.4, "mAP50_95": 0.2, "per_class": []},
                    "all": {"status": "evaluated", "num_images": 3, "num_boxes": 3, "precision": 0.6, "recall": 0.6, "f1_score": 0.6, "mAP50": 0.5, "mAP50_95": 0.3, "per_class": []},
                },
            },
            "baseline_B": {
                "gt_provenance": prov,
                "training_budget": {"num_train_images": 5, "epochs": 50, "total_optimization_steps": 50},
                "subsets": {
                    "night": {"status": "evaluated", "num_images": 2, "num_boxes": 2, "precision": 0.55, "recall": 0.5, "f1_score": 0.5238, "mAP50": 0.45, "mAP50_95": 0.25, "per_class": []},
                    "all": {"status": "evaluated", "num_images": 3, "num_boxes": 3, "precision": 0.5, "recall": 0.4, "f1_score": 0.4444, "mAP50": 0.35, "mAP50_95": 0.2, "per_class": []},
                },
            },
        }
        comp = build_comparison_reports(self.cfg, mock_reports)
        self.assertEqual(len(comp["overall_comparison"]), 2)
        overall_csv = pd.read_csv(self.cfg.reports_dir / "evaluation" / "overall_comparison.csv")
        self.assertEqual(list(overall_csv["experiment"]), ["baseline_A", "baseline_B"])


if __name__ == "__main__":
    unittest.main()
