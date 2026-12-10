# NVIDIA setup and execution

Run the CPU suite on Windows before committing. Verify both baseline YAMLs appear in Git status before staging. Use the server commands below after pushing your reviewed commit.

```powershell
$env:PYTHONPATH = 'src'
python -m unittest discover -s tests -v
git status --short --untracked-files=all
```

## Set up the server session

Substitute your repository URL and SSH host where shown. For an existing checkout on the correct branch, update with `git pull --ff-only` from the repo.

```bash
export REPO="$HOME/night-wildlife-full"
git clone --branch new-pipeline YOUR_GITHUB_REPOSITORY_URL "$REPO"
cd "$REPO"
source /home/labuser-AI-2/wildlife_project/.venv/bin/activate
python -m pip install --no-user --no-deps -e .
export IWILDCAM_DATA_ROOT=/home/labuser-AI-2/wildlife_project/data/iwildcam2022/iwildcam-2022
export RUN="$REPO/runs/visual-v1"
nw() { python -m night_wildlife --outputs-root "$RUN" "$@"; }
nw verify-env
python -m pip check
```

Use the existing PyTorch, CUDA, Torchvision and Ultralytics installation. Verify the dataset path and CUDA in `verify-env`; the working server should report the B200 and CUDA 12.8. Use a distinct run root to preserve earlier artifacts. The `nw` shell function and variables need to be recreated after reconnecting.

## Extract data and reserve detector partitions

```bash
nw inspect
nw preprocess
nw inspect
nw prepare-annotations
nw split
nw illumination-report
```

Preprocessing runs without a record cap and writes counts, pixel features and resumable checkpoints under `$RUN/data/processed/metadata/`. The second inspection uses those features. The split command writes three manifests, a fingerprint and coverage reports and checks for leakage. Review those counts and check `leakage_free` in `$RUN/data/processed/splits/leakage_audit.json`.

If prior detector partitions and archived box/mask metadata exist, replace the plain `prepare-annotations` and `split` commands with the following on the first run in the new root. The commands check the old image IDs, integrity, mappings and split safety before reuse.

```bash
export LEGACY="$REPO/data/processed"
nw prepare-annotations --reuse-from "$LEGACY/metadata"
nw split --reuse-from "$LEGACY/splits"
```

## Collect reviews on your PC

```bash
nw export-illumination-review --output "$RUN/reports/review_train" --partition train --mode assisted
nw export-illumination-review --output "$RUN/reports/review_test" --partition test --mode blind
```

In Windows PowerShell, download the contact sheets and CSV only. Use the actual SSH host and remote checkout path.

```powershell
scp -r labuser-AI-2@NVIDIA_HOST:~/night-wildlife-full/runs/visual-v1/reports/review_train .
scp -r labuser-AI-2@NVIDIA_HOST:~/night-wildlife-full/runs/visual-v1/reports/review_test .
```

Complete each local `review.csv` using the [review instructions](ILLUMINATION_CLASSIFICATION.md#review). Keep the blind judgments independent of automatic predictions. Upload the completed CSVs.

```powershell
scp .\review_train\review.csv labuser-AI-2@NVIDIA_HOST:~/night-wildlife-full/runs/visual-v1/reports/review_train/completed.csv
scp .\review_test\review.csv labuser-AI-2@NVIDIA_HOST:~/night-wildlife-full/runs/visual-v1/reports/review_test/completed.csv
```

## Fit, apply and check the illumination classifier

```bash
nw import-illumination-review --manifest "$RUN/reports/review_train/completed.csv"
nw import-illumination-review --manifest "$RUN/reports/review_test/completed.csv"
nw train-illumination --output "$RUN/data/processed/illumination_models"
```

The training command prints an `artifact` path and grouped metrics. Set `MODEL` to that exact printed path. If a class lacks independent camera coverage, collect more detector-training reviews. For a provisional technical run, use `nw apply-illumination` without a model.

```bash
export MODEL="/absolute/path/printed/in/artifact"
nw apply-illumination --model "$MODEL"
nw split
nw illumination-report
nw prepare-yolo
nw prepare-gan-data
nw validate-datasets
nw illumination-report
```

The second split refreshes illumination fields and preserves detector image IDs and camera assignments. The report under `$RUN/reports/illumination/<version>/summary.json` includes old/new counts, audited classification metrics where available, detector counts and generation domain counts. A successful validation exits with code 0. When intentionally changing an already-built YOLO illumination version in the same root before training, use `nw prepare-yolo --force-rebuild`. Use a separate run root to keep an existing trained detector build reproducible.

## Train and evaluate on NVIDIA

```bash
nw training-readiness --experiment baseline_A
nw smoke-test --experiment baseline_A
nw training-readiness --experiment baseline_B
nw train --experiment baseline_A
nw train --experiment baseline_B
nw evaluate --experiments baseline_A baseline_B
```

Run each job after the prior job completes. Baseline B requires reviewed or grouped-validated automatic night labels and independently reviewed night test coverage. For an explicit provisional run, pass `--allow-provisional-illumination` to both the Baseline B readiness and training commands. A smoke test can use provisional inputs. If shared GPU capacity is limited, lower `--batch` consistently for both baselines. Keep both runs on the same dataset build.

Monitor from a second session. Use `tmux` if available to keep a job active through an SSH disconnect. A full container restart can terminate a job.

```bash
nvidia-smi
tail -f "$RUN/logs/train.log"
ls -lh "$RUN"/experiments/baseline_*/train/weights
```

Resume only the interrupted experiment using the original run root and dataset build.

```bash
nw train --experiment baseline_A --resume
# Use baseline_B here if that was the interrupted experiment.
```

Checkpoints live under `$RUN/experiments/<experiment>/train/weights/`, with completed copies under `$RUN/checkpoints/`. Evaluation writes subset support, provenance, metrics and the comparison tables under `$RUN/reports/evaluation/`. Record full-dataset, mask naming, symlink, smoke-test and training results in the progress tracker after actual execution.
