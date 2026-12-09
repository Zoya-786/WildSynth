#!/usr/bin/env bash
set -euo pipefail

VENV_PATH="/home/labuser-AI-2/wildlife_project/.venv"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# shellcheck disable=SC1091
source "${VENV_PATH}/bin/activate"
cd "${REPO_ROOT}"

mkdir -p logs

echo "[1/2] Running preprocessing (metadata, integrity, duplicates, illumination)..."
python -m night_wildlife preprocess "$@"

echo "[2/2] Running dataset inspection and EDA..."
python -m night_wildlife inspect

echo "Preprocessing and EDA finished. Check reports/eda/ and data/processed/metadata/."
