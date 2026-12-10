# Visual illumination classification

Camera clocks can be misconfigured, and actual daylight varies by location and season. Brightness measures the pixels, so a bright IR-like scene and a dim daytime forest can overlap in brightness. Grayscale describes channel similarity. Independent sensor evidence would be needed to establish infrared capture. The research target is visible day, night or transitional lighting, with `uncertain` for insufficient evidence.

## Features and provisional decisions

[illumination.py](../src/night_wildlife/preprocessing/illumination.py) extracts statistics from a thumbnail during Pillow integrity decoding. `compute_pixel_quality_stats` measures luminance mean, median, standard deviation, percentiles, threshold ratios, an eight-bin normalized histogram, HSV saturation, float RGB channel differences, spatial brightness and contrast. The center and surrounding brightness describe lighting patterns without making assumptions about where an animal appears. Configure thumbnail size, crop margins and thresholds in [preprocessing.yaml](../configs/preprocessing.yaml). Use margins only for known fixed overlays or borders. The original image is preserved.

`classify_illumination` provisionally accepts distributed bright color as day and strong localized lighting against dark surroundings as night when multiple cues agree. A dark monochrome image requires localized contrast as additional evidence. Bright monochrome, dark color and ambiguous transitions commonly remain uncertain. Explicit EXIF flash support can change a provisional bright-color day candidate to uncertain. Camera model, flash, exposure, ISO, light source, capture time and supported camera fields are recorded when present. Opaque manufacturer notes are left uninterpreted. The classifier operates with missing EXIF.

The original datetime and its fixed-hour heuristic are kept as `original_datetime` and `timestamp_condition`. The heuristic uses 06:00–18:00 for day, 20:00–05:00 for night, and the remaining valid hours for twilight. A missing or malformed timestamp becomes uncertain. `timestamp_disagreement` compares known timestamp and accepted visual domains. The timestamp never enters model features.

`visual_condition` keeps the preliminary rule prediction. `final_illumination_domain` uses the manual review, accepted forest prediction, or provisional rule prediction in that order. A forest abstention stays uncertain. `is_night` is true only for the final night domain. Descriptive types put `night_extreme_low_light` ahead of `night_ir_like` and `night_rgb`. Independent flags preserve grayscale, IR-like appearance, extreme darkness and evidence of artificial light. Brightness thresholds of 30, 60 and 100 separate extremely dark, low light, moderate and bright. They define description categories.

## Review

[illumination_review.py](../src/night_wildlife/preprocessing/illumination_review.py) exports numbered JPEG contact sheets and a CSV. The initial target is 750 images per requested batch, limited by eligible candidates and the sequence cap. Sampling draws from camera locations, camera models, species/background labels, appearance, brightness, predicted illumination and disagreements. Blind packages omit automatic and timestamp-derived labels. A timestamp printed inside the original pixels can still be visible.

On your PC, open the sheet named in `image_path` and find the cell after `#`. Fill `reviewed_label` with `day`, `night`, `twilight` or `uncertain`, enter your name in `reviewer`, and set `review_status` to `reviewed`. Use `review_notes` for the visual cue or ambiguity. Optional `reviewed_attributes` accepts semicolon-separated `ir_like`, `rgb`, `extreme_low_light`, and `artificial_lighting`. Preserve image IDs and review modes. Leave untouched rows pending or mark them skipped. Upload the edited CSV to the server. Import checks image IDs, statuses, labels and conflicts and retains human provenance. Use blind review on detector validation or test frames.

## Random Forest and leakage controls

[illumination_model.py](../src/night_wildlife/preprocessing/illumination_model.py) uses a fixed schema of image-derived features. The forest can model combinations of visual signals with a small reviewed dataset and without GPU training. Camera, sequence, image, filename, species, clock, and EXIF fields are excluded from model inputs. Only reviewed, frozen detector training images enter model fitting. Camera groups joined by sequences or duplicates stay together across development folds. The command stops when any class lacks the minimum sample/group coverage or cannot be represented in every fold.

The acceptance threshold is a configurable maximum forest vote, initially 0.75. Choose it using grouped development coverage and accepted error and record any development-based choice before inspecting held-out audits. Votes are uncalibrated. The development report includes raw and selective confusion matrices, accuracy, balanced accuracy, macro and per-class statistics, reliability bins, coverage and accepted error. Blind held-out reports compare automatic predictions before manual overrides. The model file uses joblib. Load only artifacts produced by this project on a trusted machine.

## Outputs and verification

- `data/processed/metadata/visual-features-v1.csv` stores reusable features. Feature changes use new checkpoint keys. Rule, review and forest updates use cached master features.
- `data/processed/metadata/illumination_reviews.csv` stores review provenance.
- `data/processed/metadata/illumination_versions/<version>/` stores label snapshots and classifier metadata when available.
- `reports/illumination/<version>/` stores CSV and JSON comparisons, EXIF and sequence coverage, plots when matplotlib is available, and contact sheets. Sequence inconsistencies are reported without smoothing labels.
- The full command sequence and transfer instructions are in the [NVIDIA guide](NVIDIA_SETUP.md). CPU mock fixtures verify mechanics. Representative human reviews and frozen-camera audits are needed to measure real classification performance.
