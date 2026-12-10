# Project Specification: Synthetic Image Generation for Night-Time Wildlife Detection Using Deep Learning (Phase 1)

This document captures the authoritative project specification for Phase 1 of the research project.

## 1. Research Problem & Objective

- **Problem**. Future deep learning generation should vary species, animal counts, positions, scale, backgrounds and lighting, including multi-animal scenes with corresponding species and box annotations. Phase 1 prepares scene and instance data to support those controls and comparable detector experiments.
- **Primary Objective**: Experimentally establish whether synthetic night-time wildlife images improve object detection performance on unseen real night-time wildlife images.
- **Phase 1 Scope**: Complete data inspection/EDA, preprocessing & cleaning, species mapping, illumination analysis, MegaDetector bounding box processing, instance mask inspection/association, location-based splitting, YOLO-compatible dataset preparation, GAN-ready day/night domain preparation, Real-only baseline (Experiment A), Real night-only baseline (Experiment B), baseline evaluation & comparison, local mock-data testing, NVIDIA execution scripts, and documentation.
- **Out of Scope (Phase 1)**: GAN architecture, CycleGAN training, diffusion models, synthetic image generation, synthetic quality evaluation, hybrid real-synthetic detector training, synthetic augmentation experiments. The codebase must be designed so these can be integrated later without repeating preprocessing or modifying frozen evaluation splits.

## 2. Target Environments

### Local Development (Windows)
- No access to the full iWildCam 2022 dataset or CUDA GPU.
- Never download original dataset or large pretrained weights locally, and never launch full GPU training locally.
- All CPU-feasible functionality must be tested via small representative mock datasets.
- Python code must be portable between Windows and Linux (`pathlib`).

### Verified NVIDIA Server (Linux)
- **GPU**: NVIDIA B200 (Blackwell, compute capability 10.0, 183359 MiB VRAM), Driver 570.211.01, CUDA 12.8.
- **CPU / RAM**: 8 cores, 16 GB system RAM (critical constraint for preprocessing; use streaming JSON, bounded workers, incremental image processing, checkpoints).
- **Paths**:
  - Home: `/home/labuser-AI-2`
  - Repo target: `/home/labuser-AI-2/night-wildlife-full`
  - Existing venv: `/home/labuser-AI-2/wildlife_project/.venv` (Python 3.12.3, PyTorch 2.7.1+cu128, Ultralytics 8.4.230, numpy, pandas, Pillow, PyYAML, OpenCV, scikit-learn, ijson, tqdm, matplotlib).
  - Dataset root: `/home/labuser-AI-2/wildlife_project/data/iwildcam2022/iwildcam-2022`
  - Do not modify `/home/labuser-AI-2/wildlife_project` or `/home/labuser-AI-2/wildlife_15k`.
  - Pip convention inside venv: `python -m pip install --no-user <PKG>`.

## 3. Dataset: iWildCam 2022 FGVC9

- Verified stats: 201,399 annotated training images (`train/`), 60,029 competition test images (`test/` - unlabeled, do not use as primary species eval), 205 training categories, 69,469 empty-labelled images (category ID 0), `iwildcam2022_train_annotations.json` (~91 MB), `iwildcam2022_mdv4_detections.json` (~79 MB, 261,428 entries), `instance-masks/` (exact naming scheme to be inspected at runtime), `gps_locations.json` (optional).
- Process all 201,399 annotated training records (no 15k cap). Never modify original dataset files.
- Training annotations are image-level (`annotation.image_id == image.id`, non-contiguous `category_id`, multiple annotations per image possible).
- MegaDetector v4 detections have `file` (`train/...` or `test/...`), `max_detection_conf`, and `detections` (`category`: `"1"` animal, `"2"` person, `"3"` vehicle; `conf`; `bbox`: `[x_min, y_min, width, height]` normalized, often stored as strings).

## 4. Species Selection & Mapping

Default 6-class baseline profile (contiguous YOLO IDs 0..5):
- `0: deer` <- `[380, 378, 384, 144, 370, 9, 150, 62, 571]`
- `1: elephant` <- `[90]`
- `2: ocelot` <- `[10]`
- `3: puma` <- `[6]`
- `4: jaguar` <- `[24]`
- `5: zebra` <- `[111]`
- `empty_categories: [0]`
- `rare_species`: `tiger: [154]`, `leopard: [104]`, `wild_boar: [145]` (preserved in master manifest, excluded from primary detector).
- Also support `custom`, `all_eligible`, and `rare_analysis` profiles. Never merge biologically distinct species (jaguar != leopard, ocelot != leopard, peccary != wild boar, impala != deer).

## 5. Processing, Annotations, Masks & Splitting Requirements

- **Integrity**: File existence, extension, dimensions, Pillow `verify()`, full decode check (catching premature end of JPEG / truncated data), configurable handling (exclude/flag/optional copy repair without touching originals).
- **Duplicates**: Image ID, filename, exact content hash (SHA256/MD5), optional perceptual near-duplicate check. Preserve sequence frames; prevent exact duplicates & sequences from crossing splits.
- **Illumination**. Extract cached visual features during integrity decoding. Infer day, night, twilight or uncertainty using provisional rules, human reviews and a visual-only Random Forest when reviewed data supports grouped validation. Preserve clocks for comparison. Store separate brightness, grayscale, IR-like, extreme low-light and artificial-light attributes with evidence, source, confidence type and version. See the [illumination methodology](ILLUMINATION_CLASSIFICATION.md).
- **Illumination validation**. Freeze detector memberships before fitting and tuning. Use reviewed detector training images in camera-grouped development folds and use blind held-out reviews for auditing. Report raw and accepted predictions separately and preserve uncertain records.
- **MegaDetector Pseudo-Labels**: Match by relative `train/<filename>`, filter animal (`"1"`), conf >= 0.70 (configurable), validate & clip `[x_min, y_min, w, h]`, convert to YOLO `[class_id, x_c, y_c, w, h]`. Support `conservative` (default for research quality: single-species unambiguous associations; multi-species/ambiguous flagged) and `permissive` modes. Negative images (category 0) rejected/flagged if animal det conf >= 0.20; configurable negative-to-positive ratio. Support file-based manual review import/export (`pseudo_label`, `reviewed`, `corrected`, `independently_verified`, `rejected`).
- **Instance Masks**: Runtime inspection of `instance-masks/` naming convention and dimensions; safe association; pixel/instance analysis; optional mask-to-box comparison; missing masks do not block detection training.
- **Splitting**: Deterministic group-based split (~70/15/15 train/val/test, seed 42) grouped by `location`, `sequence_id`, and `duplicate_group` (connected components merged if needed so zero leakage). Frozen split manifests, fingerprint, leakage audit.
- **YOLO & GAN-Ready Datasets**: Symlinks on Linux (copy fallback on Windows) with verified label correspondence; illumination-specific evaluation manifests; `gan_ready/trainA` (day) and `trainB` (night) sourced strictly from frozen detector `train` split, with domain comparison reports.

## 6. Baseline Training & Evaluation (Experiments A & B)

- **Experiment A (Real-only baseline)**. All eligible real training images, including all illumination domains and accepted negatives.
- **Experiment B (Real night-only baseline)**. Accepted real night training images and night negatives. Require readiness verification or an explicit provisional override.
- Both start independently from pretrained `yolov8n.pt`, use identical class mapping, fixed validation set, fixed test set, comparable explicit optimizer config (`AdamW`, `lr0=0.001`, `epochs=50`, `imgsz=640`, `batch=16`, `workers=2`, `amp=true`, `seed=42`, `deterministic=true`, disabled unnecessary illumination/geometric augmentations).
- Evaluation on fixed real night-time test set (primary) + complete, day, twilight, low-light, extremely dark, IR-like subsets. Metrics: Precision, Recall, F1, mAP@50, mAP@50:95, per-class AP/P/R, confusion matrix, PR curves, FP/FN, inference speed, support counts. Distinguish pseudo-label vs reviewed GT evaluation clearly.

## 7. Research Integrity & Verification

- Zero leakage across splits; never use val/test in GAN training; never fabricate metrics or claim unverified GPU/full-dataset runs; keep code readable for a 3rd-year CS student; test everything feasible locally with mock fixtures.
