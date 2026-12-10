# Project progress

## Current status

The visual-first Phase 1 revision is implemented and CPU-tested on Windows. The branch is `new-pipeline`. The first real-data run, manual reviews, classifier assessment on real images, and both B200 detector experiments are pending.

## Audit and completed batches

1. **Foundation**. The old preprocessing pipeline assigned `is_night` and `illumination_type` from fixed clock hours. Splitting balanced those labels, YOLO used them for subsets, and generation-ready domains used the single descriptive type. EDA, annotation reviews and mask reports also consumed the fields. The revised extraction stores visual features and independent attributes in the master manifest, runs alongside Pillow decoding, and resumes from feature-keyed checkpoints. The root experiment ignore rule now exposes both baseline YAMLs to Git.
2. **Illumination**. Added provisional visual rules with abstention, optional EXIF inspection, camera and sequence comparison reports, assisted and blind review packages, validated review imports, and a visual-only Random Forest with grouped development validation. The model records uncalibrated vote coverage and error. Only reviewed detector training images qualify for fitting.
3. **Integration**. Illumination refreshes preserve box, mask and eligibility fields. Archived annotation and split reuse support versioned migration. Frozen image memberships are fingerprinted and checked for camera, sequence and duplicate leakage. YOLO reports reviewed and inferred night subsets separately and checks image-to-label resolution. Uncertain images can remain in all-real YOLO but are excluded from accepted night and generation domains. Generation-ready manifests use the detector training split. Baseline B checks readiness or requires explicit acknowledgement of provisional labels. Evaluation records illumination and box provenance separately.
4. **Verification**. Replaced tests that accepted night timestamps or grayscale alone as ground truth. The revised fixtures check timestamps independently of visual decisions, manual precedence, grouped validation, abstention, archive migration, dataset membership and annotation preservation. Updated the specification, local guidance and NVIDIA runbook.

## Local verification

- Baseline suite before edits with `PYTHONPATH=src`: 17 passed.
- Revised suite with `python -B -m unittest discover -s tests -v`: 22 passed, including the end-to-end CLI workflow and grouped Random Forest fixture tests.
- All 42 Python source and test files parsed successfully. The module CLI help loaded and listed the implemented commands.
- Git confirmed both baseline configurations are trackable. Generated images, data, reports, checkpoint/model files, logs and credentials remain ignored.
- Local matplotlib was unavailable. Report CSV, JSON and contact sheets were exercised by the mock pipeline. Plot rendering remains to be verified in the NVIDIA environment.

## Exact next task

Review and commit the code on `new-pipeline`, including both baseline experiment YAMLs. On NVIDIA, use the versioned run root in the [execution guide](NVIDIA_SETUP.md). Preprocess the complete annotated dataset, preserve any archived detection annotations and detector splits, and export assisted training and blind test review packages. Complete the reviews before fitting and auditing the illumination classifier. Record real-data class coverage, EXIF availability, actual mask naming, Linux symlinks and the B200 smoke test before running the baselines.

Phase 2 synthetic generation, generator training and hybrid detector experiments remain outside this implementation.
