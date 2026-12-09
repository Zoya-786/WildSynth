#!/usr/bin/env bash
set -euo pipefail

VENV_PATH="/home/labuser-AI-2/wildlife_project/.venv"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# shellcheck disable=SC1091
source "${VENV_PATH}/bin/activate"
cd "${REPO_ROOT}"

EXPERIMENT="${1:-baseline_A}"
echo "Running 1-epoch GPU smoke test for ${EXPERIMENT}..."
python -m night_wildlife smoke-test --experiment "${EXPERIMENT}"
echo "Smoke test finished. Inspect experiments/${EXPERIMENT}/smoke_summary.json."
