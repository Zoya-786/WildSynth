# AGENTS.md

Instructions for AI coding agents working on **night-wildlife-full** (Phase 1).

## Project Objective
Build a modular, reproducible Python codebase for night-time wildlife object detection research on iWildCam 2022 (Phase 1: data foundation, preprocessing, illumination analysis, MegaDetector pseudo-labels, location/sequence-safe splitting, YOLO & GAN-ready dataset preparation, and YOLOv8n real-only vs real-night-only baseline training/evaluation).

## Authoritative References
- Full specification: [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md)
- Live progress & next task: [docs/PROGRESS.md](docs/PROGRESS.md)

## Current Scope Boundaries
- **Implement in Phase 1**: Inspection/EDA, integrity & duplicate checks, species mapping, illumination analysis, MegaDetector bounding-box pseudo-labeling, instance mask inspection/association, leakage-free splitting, YOLO & GAN-ready datasets, Experiment A (real-all) & Experiment B (real-night) baseline training and evaluation, local mock-data tests, NVIDIA Bash scripts, documentation.
- **Do NOT implement yet**: GAN/CycleGAN/diffusion architectures, synthetic image generation, synthetic quality metrics, or hybrid real+synthetic training.

## Environment & Constraints
- **Local (Windows)**: No full iWildCam dataset, no CUDA GPU. Never download the dataset or large weights locally. Never launch full GPU training locally. Validate everything CPU-feasible using small mock fixtures (`tests/fixtures/`).
- **NVIDIA Server (Linux)**: B200 GPU, 8 CPU cores, **16 GB system RAM** (stream large JSONs with `ijson`, process images incrementally, bound worker counts, save checkpoints).
  - Repo location: `/home/labuser-AI-2/night-wildlife-full`
  - Existing venv: `/home/labuser-AI-2/wildlife_project/.venv`
  - Dataset root: `/home/labuser-AI-2/wildlife_project/data/iwildcam2022/iwildcam-2022`
  - Pip rule inside venv: `python -m pip install --no-user <PKG>`

## Mandatory Research Integrity Rules
1. Never mix `train`, `val`, `test` images, camera `location`s, `sequence_id`s, or duplicate content across splits.
2. `gan_ready` (`trainA`/`trainB`) must strictly use images from the frozen detector `train` split.
3. Never modify original dataset files or `wildlife_project` / `wildlife_15k` directories.
4. Never use unlabeled competition `test/` images as verified species evaluation ground truth.
5. Never present MegaDetector + image-label pseudo-labels as human-verified ground truth.
6. Never assume grayscale appearance proves infrared capture.
7. Never silently merge distinct species (e.g. jaguar != leopard) or silently drop rare species from master metadata.
8. Never fabricate metrics or claim local mock tests prove full-dataset / GPU results.
9. Treat illumination as a visual domain with an explicit uncertain state. Preserve clocks for comparison and keep annotation provenance separate for illumination and object boxes.
10. Fit and tune illumination models on reviewed detector training cameras only. Group development folds by camera and connected duplicates and sequences. Keep held-out reviews blind and use them for audit only.
11. Preserve frozen detector membership and version illumination changes. Keep uncertain images out of accepted night and generation domains.

## Coding & Testing Conventions
- Python package under `src/night_wildlife/` with CLI entry point `python -m night_wildlife <command>`.
- Use `pathlib.Path` for portability, type hints, concise docstrings, centralized YAML configs under `configs/`.
- Keep code simple, readable, and free of excessive abstractions (target audience: 3rd-year CS student).
- Tests live in `tests/` using `unittest` (pytest-compatible) and run on CPU without network or CUDA.

## Resuming Work
1. Read `AGENTS.md` and `docs/PROGRESS.md` first.
2. Check the "Exact Next Task" section in `docs/PROGRESS.md`.
3. Run existing tests (`python -m unittest discover -s tests -v`) to verify baseline state before editing.
4. Implement and test sequentially by batch, updating `docs/PROGRESS.md` after each milestone.
