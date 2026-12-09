# Project Progress Tracker

## Current Status
- **Active Batch**: All Phase 1 Batches (1–5) Complete
- **Overall Phase**: Phase 1 — Ready for GitHub push and NVIDIA server execution

## Completed Batches
- **Batch 1: Data foundation** — Completed and unit-tested.
- **Batch 2: Annotation processing and splitting** — Completed and unit-tested.
- **Batch 3: Model-ready dataset preparation** — Completed and end-to-end tested.
- **Batch 4: Baseline training and evaluation** — Completed and CPU-tested (dry-run & reporting).
- **Batch 5: Final verification and handover** — Completed (scripts normalized to LF, docs written, 17/17 tests passing).

## Completed Functionality
- Configurations: `configs/dataset.yaml`, `classes.yaml`, `preprocessing.yaml`, `splitting.yaml`, `training.yaml`, `experiments/baseline_A.yaml`, `experiments/baseline_B.yaml`.
- Source package (`src/night_wildlife/`): `cli.py`, `common/`, `inspection/`, `preprocessing/`, `annotations/`, `splitting/`, `datasets/`, `training/`, `evaluation/`.
- NVIDIA Bash scripts (`scripts/`): `verify_environment.sh`, `setup_nvidia.sh`, `run_preprocessing.sh`, `run_dataset_preparation.sh`, `run_smoke_test.sh`, `run_baseline_A.sh`, `run_baseline_B.sh`, `run_evaluation.sh`, `run_pipeline.sh`.
- Documentation: `README.md`, `AGENTS.md`, `docs/PROJECT_SPEC.md`, `docs/PROGRESS.md`, `docs/NVIDIA_SETUP.md`, `docs/DATASET_AND_PREPROCESSING.md`, `docs/TRAINING_AND_EVALUATION.md`, `docs/TROUBLESHOOTING.md`.
- Tests (`tests/`): `fixtures/mock_iwildcam.py`, `test_metadata.py`, `test_integrity.py`, `test_illumination.py`, `test_annotations.py`, `test_splitting.py`, `test_datasets.py`, `test_pipeline.py`, `test_training_eval.py`.

## Pending Functionality (Phase 2 — Out of Scope for Phase 1)
- GAN / CycleGAN / diffusion training, synthetic image generation, synthetic quality evaluation, and hybrid detector training.

## Tests Executed & Results
- `python -m compileall -q src tests`: **Exit code 0**
- `python -m night_wildlife --help`: **Exit code 0**
- `python -m unittest discover -s tests -v`: **17 passed, 0 failed** (CPU mock fixtures).

## Remaining Items Requiring NVIDIA Server Verification
- Full 201,399-image preprocessing & EDA (`ijson` streaming + `matplotlib` plots).
- Runtime inspection of `instance-masks/` filename convention and `gps_locations.json` schema.
- Linux symlink creation inside `data/processed/yolo/` and `data/processed/gan_ready/`.
- 1-epoch YOLOv8n GPU smoke test, 50-epoch `baseline_A` & `baseline_B` training, and GPU evaluation on B200.

## Exact Next Task
Push repository to GitHub from Windows, clone on NVIDIA at `/home/labuser-AI-2/night-wildlife-full`, activate `/home/labuser-AI-2/wildlife_project/.venv`, and run `bash scripts/setup_nvidia.sh`.
