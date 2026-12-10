"""Central CLI entry point for night_wildlife."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from night_wildlife.annotations.masks import inspect_and_associate_masks
from night_wildlife.annotations.megadetector import process_megadetector_annotations
from night_wildlife.annotations.review import export_review_batch, import_reviewed_annotations, reuse_detection_annotations
from night_wildlife.common.config import load_project_config
from night_wildlife.common.logging_utils import close_file_handlers, setup_logger
from night_wildlife.datasets.gan_builder import build_gan_ready_dataset
from night_wildlife.datasets.yolo_builder import build_yolo_dataset, validate_yolo_dataset
from night_wildlife.evaluation.evaluator import run_evaluation
from night_wildlife.inspection.eda import run_inspection_and_eda
from night_wildlife.preprocessing.pipeline import run_preprocessing
from night_wildlife.preprocessing.illumination_review import export_illumination_review, import_illumination_review
from night_wildlife.preprocessing.illumination_model import apply_illumination, train_illumination_classifier
from night_wildlife.preprocessing.illumination_report import illumination_report
from night_wildlife.splitting.splitter import run_splitting
from night_wildlife.training.trainer import collect_environment_info, train_baseline, training_readiness


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m night_wildlife",
        description="Night-time wildlife detection research pipeline (Phase 1).",
    )
    parser.add_argument("--config-dir", type=Path, default=None, help="Path to YAML configs directory.")
    parser.add_argument("--data-root", type=Path, default=None, help="Override raw iWildCam dataset root.")
    parser.add_argument("--outputs-root", type=Path, default=None, help="Override output root directory.")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("verify-env", help="Inspect Python, PyTorch, CUDA, GPU, and Ultralytics availability.")

    p_inspect = sub.add_parser("inspect", help="Run dataset inspection and EDA.")
    p_inspect.add_argument("--limit", type=int, default=None, help="Optional max records for quick debug.")

    p_prep = sub.add_parser("preprocess", help="Run metadata, integrity, duplicate, and illumination preprocessing.")
    p_prep.add_argument("--limit", type=int, default=None, help="Optional max records for debugging.")
    p_prep.add_argument("--no-resume", action="store_true", help="Ignore existing chunk checkpoints.")

    p_ann = sub.add_parser("prepare-annotations", help="Process MegaDetector boxes and associate instance masks.")
    p_ann.add_argument("--skip-masks", action="store_true", help="Skip instance-masks inspection step.")
    p_ann.add_argument("--reuse-from", type=Path, help="Preserve detection and mask records from an archived metadata directory.")

    sub.add_parser("inspect-masks", help="Inspect and associate instance-masks/ only.")

    p_rev_exp = sub.add_parser("export-review", help="Export manual annotation review batch.")
    p_rev_exp.add_argument("--max-samples", type=int, default=100, help="Max images to export.")

    p_rev_imp = sub.add_parser("import-review", help="Import reviewed annotations manifest.")
    p_rev_imp.add_argument("--manifest", type=Path, required=True, help="Path to review_manifest.csv.")
    p_rev_imp.add_argument("--labels-dir", type=Path, default=None, help="Optional directory with corrected YOLO .txt files.")

    p_split = sub.add_parser("split", help="Create or refresh location/sequence/duplicate-safe frozen splits.")
    p_split.add_argument("--reuse-from", type=Path, help="Prior frozen splits directory to preserve in a new output root.")
    p_illum_exp = sub.add_parser("export-illumination-review", help="Export CSV and compact contact sheets.")
    p_illum_exp.add_argument("--output", type=Path, required=True)
    p_illum_exp.add_argument("--mode", choices=["assisted", "blind"], default="assisted")
    p_illum_exp.add_argument("--partition", choices=["train", "val", "test"], default="train")
    p_illum_exp.add_argument("--max-samples", type=int)
    p_illum_imp = sub.add_parser("import-illumination-review", help="Validate and store completed human reviews.")
    p_illum_imp.add_argument("--manifest", type=Path, required=True)
    p_illum_fit = sub.add_parser("train-illumination", help="Fit and validate a visual-only Random Forest.")
    p_illum_fit.add_argument("--output", type=Path, required=True)
    p_illum_apply = sub.add_parser("apply-illumination", help="Apply reviewed labels and optionally a trusted local classifier.")
    p_illum_apply.add_argument("--model", type=Path)
    sub.add_parser("illumination-report", help="Compare visual and timestamp labels and inspect EXIF coverage.")

    p_yolo = sub.add_parser("prepare-yolo", help="Build YOLO dataset, labels, and illumination manifests.")
    p_yolo.add_argument("--force-rebuild", action="store_true", help="Allow rebuilding over an existing fingerprint.")

    sub.add_parser("prepare-gan-data", help="Build GAN-ready day/night domains from frozen train split.")
    sub.add_parser("validate-datasets", help="Validate generated YOLO dataset and manifests.")

    p_smoke = sub.add_parser("smoke-test", help="Run a 1-epoch YOLOv8n GPU smoke test.")
    p_smoke.add_argument("--experiment", default="baseline_A", choices=["baseline_A", "baseline_B"])
    p_smoke.add_argument("--device", default=None, help="Override device (e.g. '0' or 'cpu').")
    p_smoke.add_argument("--dry-run", action="store_true", help="Build smoke-test plan without launching YOLO.")

    p_train = sub.add_parser("train", help="Run baseline YOLOv8n training.")
    p_train.add_argument("--experiment", required=True, choices=["baseline_A", "baseline_B"])
    p_train.add_argument("--resume", action="store_true", help="Resume from last.pt checkpoint.")
    p_train.add_argument("--epochs", type=int, default=None, help="Override configured epochs.")
    p_train.add_argument("--batch", type=int, default=None, help="Override configured batch size.")
    p_train.add_argument("--device", default=None, help="Override device (e.g. '0' or 'cpu').")
    p_train.add_argument("--dry-run", action="store_true", help="Validate plan and snapshot without launching training.")
    p_train.add_argument("--allow-provisional-illumination", action="store_true")
    p_ready = sub.add_parser("training-readiness", help="Check prepared data before baseline training.")
    p_ready.add_argument("--experiment", choices=["baseline_A", "baseline_B"], default="baseline_B")
    p_ready.add_argument("--allow-provisional-illumination", action="store_true")

    p_eval = sub.add_parser("evaluate", help="Evaluate baseline models and generate comparison reports.")
    p_eval.add_argument(
        "--experiments",
        nargs="+",
        default=["baseline_A", "baseline_B"],
        choices=["baseline_A", "baseline_B"],
        help="Experiments to evaluate.",
    )
    p_eval.add_argument("--device", default=None, help="Override device (e.g. '0' or 'cpu').")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = load_project_config(
        config_dir=args.config_dir,
        data_root_override=args.data_root,
        outputs_root_override=args.outputs_root,
    )
    cfg.ensure_output_dirs()
    logger = setup_logger("night_wildlife", log_file=cfg.logs_dir / f"{args.command}.log")

    try:
        if args.command == "verify-env":
            info = collect_environment_info()
            info["raw_data_root"] = str(cfg.raw_root)
            info["raw_data_root_exists"] = cfg.raw_root.exists()
            print(json.dumps(info, indent=2))
        elif args.command == "inspect":
            run_inspection_and_eda(cfg, limit=args.limit)
        elif args.command == "preprocess":
            run_preprocessing(cfg, limit=args.limit, resume=False if args.no_resume else None)
        elif args.command == "prepare-annotations":
            if args.reuse_from is not None:
                reuse_detection_annotations(cfg, args.reuse_from)
            else:
                process_megadetector_annotations(cfg)
                if not args.skip_masks:
                    inspect_and_associate_masks(cfg)
        elif args.command == "inspect-masks":
            inspect_and_associate_masks(cfg)
        elif args.command == "export-review":
            export_review_batch(cfg, max_samples=args.max_samples)
        elif args.command == "import-review":
            import_reviewed_annotations(cfg, args.manifest, corrected_labels_dir=args.labels_dir)
        elif args.command == "split":
            run_splitting(cfg, reuse_from=args.reuse_from)
        elif args.command == "export-illumination-review":
            print(json.dumps(export_illumination_review(cfg, args.output, args.mode, args.partition, args.max_samples)))
        elif args.command == "import-illumination-review":
            print(json.dumps(import_illumination_review(cfg, args.manifest)))
        elif args.command == "train-illumination":
            print(json.dumps(train_illumination_classifier(cfg, args.output), indent=2))
        elif args.command == "apply-illumination":
            print(json.dumps(apply_illumination(cfg, args.model)))
        elif args.command == "illumination-report":
            illumination_report(cfg)
        elif args.command == "prepare-yolo":
            build_yolo_dataset(cfg, force_rebuild=args.force_rebuild)
        elif args.command == "prepare-gan-data":
            build_gan_ready_dataset(cfg)
        elif args.command == "validate-datasets":
            validate_yolo_dataset(cfg)
        elif args.command == "smoke-test":
            train_baseline(
                cfg,
                experiment_name=args.experiment,
                smoke_test=True,
                dry_run=args.dry_run,
                device_override=args.device,
            )
        elif args.command == "train":
            train_baseline(
                cfg,
                experiment_name=args.experiment,
                smoke_test=False,
                resume=args.resume,
                dry_run=args.dry_run,
                epochs_override=args.epochs,
                batch_override=args.batch,
                device_override=args.device,
                allow_provisional_illumination=args.allow_provisional_illumination,
            )
        elif args.command == "training-readiness":
            print(json.dumps(training_readiness(cfg, args.experiment, args.allow_provisional_illumination)))
        elif args.command == "evaluate":
            run_evaluation(cfg, experiments=tuple(args.experiments), device=args.device)
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2
    except Exception as exc:
        logger.exception("Command '%s' failed: %s", args.command, exc)
        return 1
    finally:
        close_file_handlers(logger)
    return 0


if __name__ == "__main__":
    sys.exit(main())
