# Baseline Training and Evaluation Guide

This document explains the Phase 1 object detection training and evaluation methodology implemented in [trainer.py](../src/night_wildlife/training/trainer.py) and [evaluator.py](../src/night_wildlife/evaluation/evaluator.py).

---

## 1. Model Selection & Transfer Learning
- **Architecture**: **YOLOv8n** (Ultralytics nano single-stage detector), selected for fast iteration and previously verified compatibility on the NVIDIA B200 GPU.
- **Transfer Learning**: Both baseline experiments initialize independently from pretrained COCO weights (`yolov8n.pt`) rather than training from scratch, providing strong low-level edge and texture representations while adapting the detection head to the 6 wildlife classes.

## 2. Controlled Baseline Experiments
To isolate the effect of training illumination domain:
- **Experiment A (`baseline_A`)**: Trained on **all eligible real training images** (`dataset_all.yaml`: day + night + twilight + accepted negatives).
- **Experiment B (`baseline_B`)**: Trained on **eligible real night-time training images only** (`dataset_night_train.yaml`: `is_night == True` + night negatives).

Both experiments share:
- Identical architecture (`yolov8n.pt`, independent start—Experiment B is never initialized from Experiment A).
- Identical 6-class mapping (`0..5`).
- Identical fixed validation dataset (`manifests/val_all.txt`) and fixed test subsets.
- Identical explicit optimization settings (`AdamW`, `lr0=0.001`, `momentum=0.9`, `weight_decay=0.0005`, `epochs=50`, `imgsz=640`, `batch=16`, `workers=2`, `amp=true`, `seed=42`, `deterministic=true`) and consistent disabled illumination/geometric augmentations (`hsv_h/s/v=0.0`, `mosaic=0.0`, `mixup=0.0`).
- **Optimization Budget Note**: Because `baseline_B` has fewer training images than `baseline_A`, equal epoch counts yield fewer total gradient updates (`steps_per_epoch * epochs`). Both budgets are explicitly recorded in `training_summary.json` and `overall_comparison.csv`.

## 3. Training Features & Commands
- **1-Epoch Smoke Test**:
  ```bash
  python -m night_wildlife smoke-test --experiment baseline_A
  ```
  Creates a temporary capped manifest (`max_train_images=128`, `max_val_images=64`) to verify GPU allocation and dataloader workers in seconds.
- **Full Training**:
  ```bash
  python -m night_wildlife train --experiment baseline_A
  python -m night_wildlife train --experiment baseline_B
  ```
- **Checkpoints & Resume**: Ultralytics saves `best.pt`, `last.pt`, and periodic checkpoints every `save_period: 5` epochs under `experiments/<exp>/train/weights/` and copies `best.pt` / `last.pt` to `checkpoints/<exp>/`. Resume an interrupted run with:
  ```bash
  python -m night_wildlife train --experiment baseline_A --resume
  ```

## 4. Evaluation Metrics & Interpretation
Run evaluation across all test subsets:
```bash
python -m night_wildlife evaluate --experiments baseline_A baseline_B
```
Subsets evaluated:
- **Primary**: `night` (`dataset_eval_night.yaml`)
- **Secondary**: `all`, `day`, `twilight`, `low_light`, `extremely_dark`, `ir_like`

Metrics reported:
- **IoU (Intersection over Union)**: Overlap ratio between predicted and ground-truth boxes.
- **Precision & Recall**: Precision = `TP / (TP + FP)`; Recall = `TP / (TP + FN)`.
- **F1-score**: Harmonic mean `2 * P * R / (P + R)` computed from mean precision and mean recall.
- **AP & mAP@50 / mAP@50:95**: Average Precision at IoU=0.50 (`mAP50`) and averaged across IoU thresholds `0.50:0.05:0.95` (`mAP50-95`).
- **Support & Absent Classes**: Subsets with 0 images are explicitly skipped (`skipped_empty_subset`), and classes with `support_boxes == 0` are marked `absent_in_subset` instead of reporting misleading `0.0` AP.
- **Visual Audits**: Confusion matrices (`confusion_matrix_<subset>.csv`) and sample prediction overlays distinguishing false positives (`visual_samples_night/false_positives/`) and false negatives (`false_negatives/`).

## 5. Pseudo-Labels vs Independently Verified Ground Truth
Every evaluation report records `gt_provenance` from the test manifest:
- `provisional_pseudo_label` when test boxes come from MegaDetector + image species labels.
- `independently_verified` after manually reviewed test labels are imported via:
  ```bash
  python -m night_wildlife import-review --manifest reports/annotation_review/review_manifest.csv --labels-dir <corrected_labels>
  python -m night_wildlife prepare-yolo --force-rebuild
  python -m night_wildlife evaluate
  ```

## 6. Connection to Phase 2 (Future GAN Experiments)
In Phase 2, CycleGAN / diffusion models will train strictly on `data/processed/gan_ready/trainA` and `trainB` (derived solely from the frozen detector `train` split). Synthetic night images will be added only to the training split and evaluated against the exact same frozen `val` and `test` datasets, enabling a direct, leakage-free comparison against Experiment A and Experiment B.
