#!/usr/bin/env bash
set -euo pipefail

VENV_PATH="/home/labuser-AI-2/wildlife_project/.venv"
DATA_ROOT="/home/labuser-AI-2/wildlife_project/data/iwildcam2022/iwildcam-2022"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "=== Verifying NVIDIA Environment ==="
if [ ! -f "${VENV_PATH}/bin/activate" ]; then
    echo "ERROR: Virtual environment not found at ${VENV_PATH}"
    exit 1
fi
# shellcheck disable=SC1091
source "${VENV_PATH}/bin/activate"

echo "Python: $(which python) ($(python --version))"
echo "Repo root: ${REPO_ROOT}"

python - <<'PY'
import importlib
required = ["numpy", "pandas", "PIL", "yaml", "cv2", "sklearn", "ijson", "tqdm", "matplotlib", "torch", "torchvision", "ultralytics"]
missing = []
for pkg in required:
    try:
        mod = importlib.import_module(pkg)
        ver = getattr(mod, "__version__", "installed")
        print(f"  [OK] {pkg}: {ver}")
    except ImportError:
        print(f"  [MISSING] {pkg}")
        missing.append(pkg)
import torch
print(f"  CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  GPU 0: {torch.cuda.get_device_name(0)} (capability {torch.cuda.get_device_capability(0)})")
    free_b, total_b = torch.cuda.mem_get_info(0)
    print(f"  VRAM: {free_b // (1024**2)} MiB free / {total_b // (1024**2)} MiB total")
if missing:
    raise SystemExit(f"Missing packages: {missing}")
PY

echo "Checking dataset files under ${DATA_ROOT}..."
for req in "train" "metadata/iwildcam2022_train_annotations.json" "metadata/iwildcam2022_mdv4_detections.json"; do
    if [ ! -e "${DATA_ROOT}/${req}" ]; then
        echo "ERROR: Required dataset path missing: ${DATA_ROOT}/${req}"
        exit 1
    fi
    echo "  [OK] ${DATA_ROOT}/${req}"
done

if [ -d "${DATA_ROOT}/instance-masks" ]; then
    echo "  [OK] ${DATA_ROOT}/instance-masks (files: $(find "${DATA_ROOT}/instance-masks" -maxdepth 1 -type f | wc -l))"
else
    echo "  [WARN] instance-masks directory not found at ${DATA_ROOT}/instance-masks"
fi

echo "Environment verification passed."
