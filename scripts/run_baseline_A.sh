#!/usr/bin/env bash
set -euo pipefail

VENV_PATH="/home/labuser-AI-2/wildlife_project/.venv"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# shellcheck disable=SC1091
source "${VENV_PATH}/bin/activate"
cd "${REPO_ROOT}"

echo "Launching Experiment A: Real-only baseline (all illuminations)..."
python -m night_wildlife train --experiment baseline_A "$@"
