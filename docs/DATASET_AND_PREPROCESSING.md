# Dataset and Preprocessing Methodology

This document explains how raw iWildCam 2022 data is inspected, cleaned, annotated, split, and formatted for YOLO detection and future GAN training.

---

## 1. iWildCam 2022 Structure & Classification vs Detection
Camera traps are motion-triggered wildlife cameras that capture burst sequences (`seq_id`) at fixed camera sites (`location`).
- `iwildcam2022_train_annotations.json` provides **image-level species classification labels** (`category_id` per `image_id`), not bounding boxes.
- `iwildcam2022_mdv4_detections.json` provides **MegaDetector v4 object bounding boxes** for generic classes (`"1": animal`, `"2": person`, `"3": vehicle`), without species names.
- Combining both yields **species-specific pseudo-labels** for object detection.

## 2. Metadata Parsing & Species Mapping
- **Modules**: [metadata.py](../src/night_wildlife/preprocessing/metadata.py), [species.py](../src/night_wildlife/common/species.py)
- **Functions**: `parse_images_metadata()`, `parse_annotations()`, `build_species_mapping()`
- **Behavior**:
  - Streams JSON arrays via `ijson` (with `json` fallback for small fixtures) to respect the 16 GB system RAM limit.
  - Preserves multiple annotations per image without silent overwrites; flags duplicate `(image_id, category_id)` pairs and multi-species images.
  - Maps non-contiguous category IDs deterministically to contiguous YOLO IDs (`0..5`: `deer`, `elephant`, `ocelot`, `puma`, `jaguar`, `zebra`) while tracking `empty` (`0`) and `rare_species` (`tiger`, `leopard`, `wild_boar`) separately.
  - Supports `default`, `custom`, `all_eligible`, and `rare_analysis` profiles in [classes.yaml](../configs/classes.yaml). Never merges distinct species (e.g., jaguar != leopard, peccary != wild boar).
- **Outputs**: `data/processed/metadata/species_mapping.json`, `species_mapping.yaml`.

## 3. Image Integrity & Duplicate Detection
- **Modules**: [integrity.py](../src/night_wildlife/preprocessing/integrity.py), [duplicates.py](../src/night_wildlife/preprocessing/duplicates.py), [pipeline.py](../src/night_wildlife/preprocessing/pipeline.py)
- **Why OpenCV alone is insufficient**: `cv2.imread()` may silently decode truncated JPEGs with warnings (`premature end of data segment`).
- **Verification steps (`verify_single_image`)**:
  1. File existence & allowed extension check.
  2. Pillow `img.verify()` structural check.
  3. Pillow full `img.load()` with `LOAD_TRUNCATED_IMAGES = False`.
  4. JPEG End-of-Image marker (`0xFF 0xD9`) check and OpenCV decode check + Python warning capture.
  5. Original files are **never** modified or overwritten.
- **Duplicates (`assign_duplicate_groups`)**:
  - Computes SHA-256 content hashes (`compute_file_hash`) to group exact duplicate files, plus optional bucketed 64-bit dHash (`compute_dhash`).
  - Sequence frames are kept (not deleted) but strictly isolated to the same split.
- **Memory & Resumability (`run_preprocessing`)**: Processes records in chunks (default `2000`) with bounded `ThreadPoolExecutor` workers (`4`) and saves chunk CSV checkpoints under `data/processed/metadata/checkpoints/`.

## 4. Visual illumination

Preprocessing computes thumbnail features during Pillow decoding and saves them to `visual-features-v1.csv`. Provisional rules infer visual illumination and preserve ambiguous images as uncertain. Camera-clock labels are retained for comparison. Manual review and camera-grouped Random Forest development are described in the [illumination methodology](ILLUMINATION_CLASSIFICATION.md).

## 5. MegaDetector Processing, Negatives & Instance Masks
- **Modules**: [megadetector.py](../src/night_wildlife/annotations/megadetector.py), [masks.py](../src/night_wildlife/annotations/masks.py), [review.py](../src/night_wildlife/annotations/review.py)
- **Coordinate Conversion (`validate_and_convert_bbox`)**:
  - Filters `train/` entries only; keeps animal category `"1"` with `conf >= 0.70` (excludes person `"2"` and vehicle `"3"`).
  - Validates finite positive boxes, clips partially out-of-bounds boxes to `[0, 1]`, logs significant clipping (`>= 0.02`), and converts `[x_min, y_min, w, h]` to YOLO `[x_center, y_center, w, h]`.
- **Pseudo-label modes**:
  - `conservative` (default): accepts unambiguous single-species images with 1 valid animal box; flags multi-box images as `flagged_review` (`needs_review_multi_box`).
  - `permissive`: accepts single-species images with >=1 valid animal boxes as provisional pseudo-labels.
- **Negative images**: Category `0` images are accepted as `eligible_negative` only if max animal detection confidence is `< 0.20`, capped by `max_negative_to_positive_ratio` (`0.30`).
- **Instance Masks (`inspect_and_associate_masks`)**: Discovers naming convention inside `instance-masks/` at runtime, verifies readability and dimensions, counts foreground IDs, and optionally compares mask bounding boxes against MegaDetector boxes via IoU.
- **Manual Review**: `export-review` generates preview images + YOLO `.txt` files + `review_manifest.csv`; `import-review` imports corrected labels and updates `annotation_review_status` (`reviewed`, `corrected`, `independently_verified`, `rejected`).

## 6. Leakage-Free Dataset Splitting
- **Module**: [splitter.py](../src/night_wildlife/splitting/splitter.py)
- **Algorithm**: Uses Union-Find (`_build_leakage_free_groups`) to merge images sharing `location`, `sequence_id`, `duplicate_group`, or `content_hash` into atomic connected components. For a new split, components are assigned deterministically (`seed=42`) to `train` (70%), `val` (15%), `test` (15%) by minimizing the change in total Sum of Squared Errors (SSE) across image counts, night counts, and per-class counts.
- **Verification**: `audit_split_leakage()` asserts zero overlap of `image_id`, `location`, `sequence_id`, `duplicate_group`, and `content_hash` across splits, writing `leakage_audit.json` and `split_fingerprint.json`.

## 7. YOLO & GAN-Ready Datasets
- **Modules**: [yolo_builder.py](../src/night_wildlife/datasets/yolo_builder.py), [gan_builder.py](../src/night_wildlife/datasets/gan_builder.py)
- **YOLO builder** creates image links and matched labels and writes all-real, accepted-night, provenance, appearance and species manifests. The validator checks files, split membership, Ultralytics label paths, class IDs, coordinates and empty labels. Illumination-specific manifests are archived by build fingerprint.
- **Generation-ready builder** checks the three frozen partitions and sources all domains from `train_manifest.csv`. It exports accepted day/night domains, RGB and IR-like night subsets, extreme darkness, backgrounds, species manifests, box records, and mask references. These scene and instance records support future controls over species, counts, positions, scale, backgrounds and lighting.
- **Freeze**. Run `split` after illumination changes to refresh manifests and coverage while preserving frozen image membership. New eligibility without a frozen image assignment is reported as outside the frozen detector set.
