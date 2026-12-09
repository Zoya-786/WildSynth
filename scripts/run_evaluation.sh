#!/usr/bin/env bash
set -euo pipefail

VENV_PATH="/home/labuser-AI-2/wildlife_project/.venv"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# shellcheck disable=SC1091
source "${VENV_PATH}/bin/activate"
cd "${REPO_ROOT}"

echo "Evaluating baseline_A and baseline_B across all illumination subsets..."
python -m night_wildlife evaluate --experiments baseline_A baseline_B "$@"
echo "Evaluation reports saved under reports/evaluation/."
