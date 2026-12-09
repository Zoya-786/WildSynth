#!/usr/bin/env bash
set -euo pipefail

VENV_PATH="/home/labuser-AI-2/wildlife_project/.venv"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# shellcheck disable=SC1091
source "${VENV_PATH}/bin/activate"
cd "${REPO_ROOT}"

echo "[1/5] Processing MegaDetector bounding boxes & inspecting instance-masks..."
python -m night_wildlife prepare-annotations

echo "[2/5] Creating location/sequence/duplicate-safe frozen splits..."
python -m night_wildlife split

echo "[3/5] Building YOLO-compatible datasets & illumination manifests..."
python -m night_wildlife prepare-yolo "$@"

echo "[4/5] Building GAN-ready day/night domains strictly from train split..."
python -m night_wildlife prepare-gan-data

echo "[5/5] Validating generated YOLO datasets..."
python -m night_wildlife validate-datasets

echo "Dataset preparation finished cleanly."
