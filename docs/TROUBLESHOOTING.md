# Troubleshooting Guide

Practical fixes for common issues on Windows local development and the NVIDIA Linux server.

---

### 1. `python: command not found` or Virtual Environment Not Activated
- **Cause**: New SSH session or terminal restart resets the shell environment.
- **Fix**: Reactivate the existing virtualenv:
  ```bash
  source /home/labuser-AI-2/wildlife_project/.venv/bin/activate
  which python
  ```

### 2. `Can not perform a '--user' install`
- **Cause**: Server pip defaults to `--user`, which fails inside a virtualenv.
- **Fix**: Always add `--no-user`:
  ```bash
  python -m pip install --no-user <PACKAGE_NAME>
  ```

### 3. Missing `night_wildlife` Module (`ModuleNotFoundError: No module named 'night_wildlife'`)
- **Cause**: Package not installed in editable mode or running outside `src/`.
- **Fix**:
  ```bash
  python -m pip install --no-user --no-deps -e .
  ```
  Or temporarily set `PYTHONPATH=src`.

### 4. CUDA Unavailable or GPU Architecture Mismatch
- **Cause**: Wrong PyTorch wheel or GPU driver issue.
- **Fix**: Run `bash scripts/verify_environment.sh`. Do not modify system CUDA or drivers. If PyTorch inside the venv ever needs reinstallation:
  ```bash
  python -m pip install --no-user torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
  ```

### 5. GPU Out-of-Memory (`CUDA out of memory`)
- **Fix**: Lower `batch` in `configs/training.yaml` (e.g., `16` -> `8`) or pass `--batch 8` to `python -m night_wildlife train`.

### 6. System RAM Exhaustion (16 GB Host RAM Limit) or Dataloader Worker Errors
- **Cause**: Too many workers or `cache: true` in Ultralytics.
- **Fix**:
  - Keep `preprocessing.runtime.num_workers: 4` (or reduce to `2`) and `chunk_size: 2000` in `configs/preprocessing.yaml`.
  - Keep `training.cache: false` and `training.workers: 2` in `configs/training.yaml`.

### 7. Invalid Dataset Paths or Missing Metadata
- **Fix**: Check `dataset.raw_root` in `configs/dataset.yaml` or export `IWILDCAM_DATA_ROOT=/home/labuser-AI-2/wildlife_project/data/iwildcam2022/iwildcam-2022`. Run `bash scripts/verify_environment.sh` to verify exact file presence.

### 8. JSON Parsing Errors / High Memory During JSON Load
- **Fix**: Ensure `ijson` is installed in the NVIDIA venv (`python -c "import ijson"`). The pipeline automatically uses `ijson` streaming when installed.

### 9. Corrupt JPEG Warnings (`premature end of data segment`)
- **Behavior**: Expected on damaged iWildCam images. `integrity.py` checks Pillow `verify()`, full decode, and JPEG `0xFFD9` EOI markers, placing damaged images in `rejected_images.csv` without modifying original files.

### 10. Invalid Bounding Boxes or Incorrect Class Mapping
- **Fix**: Inspect `reports/annotation_summary.json` and `data/processed/metadata/species_mapping.json`. Adjust `annotations.min_confidence` or `pseudo_label_mode` in `configs/preprocessing.yaml` if needed.

### 11. Broken Symlinks or Incorrect YOLO Label Paths
- **Cause**: Moving `data/processed/yolo` or broken source path.
- **Fix**: Run `python -m night_wildlife validate-datasets`. Rebuild cleanly with `python -m night_wildlife prepare-yolo --force-rebuild`. Note: on Windows without Developer Mode symlink privileges, `link_mode: auto` automatically falls back to file copy.

### 12. Insufficient Night-Time Data or Impossible Location-Based Splits
- **Cause**: Strict `minimum_coverage` thresholds with a rare species or custom subset.
- **Fix**: Inspect `data/processed/splits/split_fingerprint.json` (`coverage_report.limitations`) and `class_distribution_report.csv`. Do **not** disable location/sequence isolation; instead adjust `classes.yaml` species selection or `all_eligible_requirements`.

### 13. Interrupted Preprocessing or Training
- **Preprocessing**: Rerun `bash scripts/run_preprocessing.sh` (resumes from `data/processed/metadata/checkpoints/`). Pass `--no-resume` only to force a clean restart.
- **Training**: Rerun with `--resume`:
  ```bash
  bash scripts/run_baseline_A.sh --resume
  ```

### 14. GitHub Authentication Problems
- **Cause**: GitHub no longer accepts account passwords for HTTPS `git push` / `git clone`.
- **Fix**: Generate a Personal Access Token (PAT) on GitHub (Settings -> Developer settings -> Personal access tokens) and enter it when prompted for a password, or set up an SSH key (`ssh-keygen -t ed25519`).
### Illumination review coverage and stale manifests

If `train-illumination` reports insufficient class or camera coverage, add manual reviews from additional frozen training cameras. An ambiguous image can remain `uncertain`. Keep detector validation and test labels out of model development.

After importing reviews, run `apply-illumination` and then `split` to refresh the frozen manifests. Build and validate YOLO again before training. A changed YOLO fingerprint requires an explicit rebuild or a separate output root. Preserve the original build for resuming or evaluating existing checkpoints. For legacy migrations, follow the archived annotation and split reuse commands in the [NVIDIA guide](NVIDIA_SETUP.md).
