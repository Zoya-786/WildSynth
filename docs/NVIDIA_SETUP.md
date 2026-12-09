# NVIDIA Server Setup and Execution Guide

This guide walks step-by-step from your local Windows PC to running the Phase 1 pipeline on the NVIDIA B200 Linux server.

---

## Part 1: Run Locally on Windows (Push Code to GitHub)

Open PowerShell in `e:\College\Nvidia`:

```powershell
# 1. Verify local tests pass before committing
$env:PYTHONPATH="e:\College\Nvidia\src"
python -m unittest discover -s tests -v

# 2. Initialize Git (if not already initialized) and inspect untracked files
git init
git status
```

Confirm `.gitignore` excludes data, weights, logs, and temporary files, then commit and push to your GitHub repository (replace `<YOUR_GITHUB_REPO_URL>` with your actual repo URL):

```powershell
git add .
git commit -m "Phase 1: data foundation, preprocessing, splitting, and baseline YOLO pipeline"
git branch -M main
git remote add origin <YOUR_GITHUB_REPO_URL>
git push -u origin main
```

---

## Part 2: Run on the NVIDIA Linux Server

### 1. Connect and Clone the Repository
Do not modify `/home/labuser-AI-2/wildlife_project` or `/home/labuser-AI-2/wildlife_15k`. Clone into a fresh directory:

```bash
cd /home/labuser-AI-2
git clone <YOUR_GITHUB_REPO_URL> night-wildlife-full
cd /home/labuser-AI-2/night-wildlife-full
```

If GitHub asks for authentication over HTTPS, use a GitHub Personal Access Token (PAT) as the password, or configure SSH keys (`ssh-keygen -t ed25519` and add `~/.ssh/id_ed25519.pub` to GitHub Settings).

### 2. Activate Virtual Environment & Verify Setup
```bash
source /home/labuser-AI-2/wildlife_project/.venv/bin/activate
bash scripts/setup_nvidia.sh
```

> **Note**: Always use `python -m pip install --no-user <PACKAGE>` if you ever install a missing package inside this virtualenv. Never run `pip install --user`.

If you want to verify or override the raw dataset path (default is already `/home/labuser-AI-2/wildlife_project/data/iwildcam2022/iwildcam-2022`), inspect [configs/dataset.yaml](../configs/dataset.yaml) or export:
```bash
export IWILDCAM_DATA_ROOT=/home/labuser-AI-2/wildlife_project/data/iwildcam2022/iwildcam-2022
```

### 3. Run Preprocessing & EDA (201,399 Images)
Preprocessing 201,399 images takes time and saves chunk checkpoints every 2,000 images so it can safely resume if interrupted. Run it with `nohup` so closing your terminal does not abort it:

```bash
mkdir -p logs
nohup bash scripts/run_preprocessing.sh > logs/nohup_preprocess.out 2>&1 &
```

Monitor progress:
```bash
tail -f logs/nohup_preprocess.out
```

Inspect generated EDA reports once finished:
```bash
cat reports/eda/eda_summary.json
head -n 20 reports/eda/species_distribution.csv
cat reports/preprocessing_summary.json
```

### 4. Prepare Annotations, Masks, Splits, YOLO, and GAN-Ready Datasets
```bash
nohup bash scripts/run_dataset_preparation.sh > logs/nohup_prepare.out 2>&1 &
tail -f logs/nohup_prepare.out
```

Verify outputs:
```bash
cat data/processed/splits/leakage_audit.json
cat data/processed/splits/split_fingerprint.json
cat reports/mask_inspection_report.json
cat reports/yolo_dataset_summary.json
cat reports/gan_domain_comparison.json
```

### 5. Run 1-Epoch GPU Smoke Test
Before launching 50-epoch training, verify GPU execution, memory, and dataloaders with a 1-epoch smoke test:

```bash
bash scripts/run_smoke_test.sh baseline_A
cat experiments/baseline_A/smoke_summary.json
```

### 6. Launch Baseline Training (One at a Time)
Do not run Experiment A and Experiment B concurrently on shared infrastructure.

**Experiment A (Real-only all illuminations):**
```bash
nohup bash scripts/run_baseline_A.sh > logs/nohup_baseline_A.out 2>&1 &
tail -f logs/nohup_baseline_A.out
```

**After Experiment A finishes, launch Experiment B (Real night-only):**
```bash
nohup bash scripts/run_baseline_B.sh > logs/nohup_baseline_B.out 2>&1 &
tail -f logs/nohup_baseline_B.out
```

> **Important `nohup` caveat**: `nohup` protects your process if your SSH/terminal connection drops, but it does **not** survive if the underlying server or GPU container is restarted.

### 7. Monitor GPU, Processes, and Checkpoints
```bash
nvidia-smi
ps aux | grep night_wildlife
ls -lh checkpoints/baseline_A/ checkpoints/baseline_B/
```

### 8. Resume Interrupted Jobs
- **Interrupted preprocessing**: Simply rerun `bash scripts/run_preprocessing.sh`; completed chunks under `data/processed/metadata/checkpoints/` are skipped automatically.
- **Interrupted training**: Pass `--resume` to continue from `last.pt`:
```bash
nohup bash scripts/run_baseline_A.sh --resume > logs/nohup_baseline_A_resume.out 2>&1 &
```

### 9. Evaluate Both Baselines
```bash
nohup bash scripts/run_evaluation.sh > logs/nohup_eval.out 2>&1 &
tail -f logs/nohup_eval.out
```
Inspect results:
```bash
cat reports/evaluation/overall_comparison.csv
cat reports/evaluation/illumination_comparison.csv
cat reports/evaluation/per_species_comparison.csv
```

### 10. Reconnecting After Terminal Restart & Pulling Updates
```bash
cd /home/labuser-AI-2/night-wildlife-full
source /home/labuser-AI-2/wildlife_project/.venv/bin/activate
git pull origin main
```
