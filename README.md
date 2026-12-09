# Night-Time Wildlife Detection Research (Phase 1)

## Research Problem & Objective
Camera-trap wildlife monitoring often suffers from degraded detection accuracy at night and under low-light conditions, where training data for several species is scarce or dominated by daytime observations. This research project investigates whether generating realistic synthetic night-time wildlife images (planned for Phase 2) improves object detection performance on unseen real night-time wildlife imagery.

**Phase 1** establishes the complete data foundation, exploratory data analysis, illumination classification, MegaDetector pseudo-labeling, leakage-controlled dataset splitting, YOLO and GAN-ready dataset preparation, and two controlled YOLOv8n baseline detectors (**Experiment A**: real-all vs **Experiment B**: real night-only).

## Dataset
- **Source**: iWildCam 2022 FGVC9 (`201,399` annotated training images across `205` categories, `69,469` empty images, MegaDetector v4 detections, and `instance-masks/`).
- **Default Baseline Profile (6 Classes)**:
  - `0: deer` (category IDs `[380, 378, 384, 144, 370, 9, 150, 62, 571]`)
  - `1: elephant` (`[90]`)
  - `2: ocelot` (`[10]`)
  - `3: puma` (`[6]`)
  - `4: jaguar` (`[24]`)
  - `5: zebra` (`[111]`)
- Rare species (`tiger`, `leopard`, `wild_boar`) and unmapped species are preserved in the master metadata manifest for future synthetic augmentation experiments, without altering the baseline detector classes.
- Unlabeled competition `test/` images are not used for species-level evaluation; research `train`/`val`/`test` splits are constructed from the annotated training set grouped by camera location, sequence ID, and content hash.

## Current Scope
- **Implemented (Phase 1)**:
  - Full-dataset inspection, EDA reports, plots, and contact sheets.
  - Strict JPEG/PNG integrity checks, exact SHA-256 duplicate grouping, and optional perceptual hashing.
  - Timestamp heuristic + pixel-level brightness, contrast, blur, and float RGB channel-difference illumination analysis.
  - MegaDetector v4 bounding box validation, clipping, YOLO conversion, conservative/permissive pseudo-labeling, negative-image filtering, and file-based manual review export/import.
  - Runtime inspection and association of `instance-masks/`.
  - Deterministic ~70/15/15 splitting grouped across camera locations, sequences, and duplicate content with automated leakage audit.
  - YOLO dataset builder (Linux symlinks with Windows copy fallback, illumination-specific evaluation manifests, strict validator).
  - GAN-ready `trainA` (day) / `trainB` (night) builder strictly sourced from the frozen detector `train` split.
  - Baseline training (`baseline_A`, `baseline_B`), 1-epoch smoke testing, checkpoint resume, and multi-subset evaluation/comparison.
- **Not Implemented Yet (Phase 2)**:
  - GAN / CycleGAN / diffusion architectures, synthetic image generation, synthetic quality metrics, or hybrid real+synthetic detector training.

## Repository Structure
```text
night-wildlife-full/
├── README.md
├── AGENTS.md
├── pyproject.toml
├── requirements.txt
├── configs/
│   ├── dataset.yaml
│   ├── classes.yaml
│   ├── preprocessing.yaml
│   ├── splitting.yaml
│   ├── training.yaml
│   └── experiments/
│       ├── baseline_A.yaml
│       └── baseline_B.yaml
├── src/night_wildlife/
│   ├── cli.py
│   ├── common/
│   ├── inspection/
│   ├── preprocessing/
│   ├── annotations/
│   ├── splitting/
│   ├── datasets/
│   ├── training/
│   └── evaluation/
├── scripts/
└── tests/
```

## Installation
On the NVIDIA Linux server (reusing the verified virtual environment):
```bash
source /home/labuser-AI-2/wildlife_project/.venv/bin/activate
python -m pip install --no-user --no-deps -e .
```
For local CPU testing on Windows:
```powershell
pip install -e .
python -m unittest discover -s tests -v
```

## Quick-Start Commands
```bash
# 1. Verify NVIDIA environment and dataset paths
bash scripts/verify_environment.sh

# 2. Preprocess all records + generate EDA reports
bash scripts/run_preprocessing.sh

# 3. Process MegaDetector boxes, inspect masks, split, and build YOLO + GAN-ready datasets
bash scripts/run_dataset_preparation.sh

# 4. Run 1-epoch GPU smoke test
bash scripts/run_smoke_test.sh baseline_A

# 5. Train Baseline A (all real) and Baseline B (night-only real)
bash scripts/run_baseline_A.sh
bash scripts/run_baseline_B.sh

# 6. Evaluate both baselines across all illumination subsets
bash scripts/run_evaluation.sh
```

Direct CLI commands are also available via `python -m night_wildlife <command>`:
`verify-env`, `preprocess`, `inspect`, `prepare-annotations`, `inspect-masks`, `export-review`, `import-review`, `split`, `prepare-yolo`, `prepare-gan-data`, `validate-datasets`, `smoke-test`, `train`, `evaluate`.

## Baseline Experiments
- **Experiment A (`baseline_A`)**: YOLOv8n (`yolov8n.pt`, `AdamW`, `lr0=0.001`, `epochs=50`, `imgsz=640`, `batch=16`) trained on all eligible real training images (day, night, twilight, accepted negatives).
- **Experiment B (`baseline_B`)**: Independent YOLOv8n (`yolov8n.pt`) trained with identical optimization and validation/test sets, restricted to eligible real night-time training images and night negatives.

## Output Locations
- `data/processed/metadata/`: `master_metadata.csv`, `eligible_images.csv`, `rejected_images.csv`, `object_annotations.csv`, `species_mapping.json/.yaml`.
- `data/processed/splits/`: frozen `train_manifest.csv`, `val_manifest.csv`, `test_manifest.csv`, `leakage_audit.json`, `split_fingerprint.json`.
- `data/processed/yolo/`: `dataset_all.yaml`, `dataset_night_train.yaml`, `dataset_eval_*.yaml`, `manifests/`, `images/`, `labels/`.
- `data/processed/gan_ready/`: `trainA/`, `trainB/`, `manifests/`, `mask_metadata/`.
- `reports/`: `eda/`, `evaluation/`, `leakage_audit.json`, `gan_domain_comparison.json`.
- `experiments/` & `checkpoints/` & `logs/`: experiment snapshots, model weights (`best.pt`, `last.pt`), and execution logs.

## Status & Known Limitations
- Local CPU unit and mock-data integration tests have been verified on Windows.
- Full 201,399-image preprocessing, `instance-masks/` schema inspection, and B200 GPU training/evaluation have **not** yet been run (intended for execution on the NVIDIA server).
- Automatic MegaDetector + image-label outputs are **provisional pseudo-labels**, not human-verified ground truth; evaluation outputs explicitly record ground-truth provenance and support importing manually reviewed test labels (`import-review`).

## Additional Documentation
- [NVIDIA Setup & Execution Guide](docs/NVIDIA_SETUP.md)
- [Dataset & Preprocessing Methodology](docs/DATASET_AND_PREPROCESSING.md)
- [Baseline Training & Evaluation Guide](docs/TRAINING_AND_EVALUATION.md)
- [Troubleshooting Guide](docs/TROUBLESHOOTING.md)
- [Authoritative Project Specification](docs/PROJECT_SPEC.md)
- [Progress Tracker](docs/PROGRESS.md)
