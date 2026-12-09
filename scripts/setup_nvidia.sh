#!/usr/bin/env bash
set -euo pipefail

VENV_PATH="/home/labuser-AI-2/wildlife_project/.venv"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "=== Setting up night-wildlife-full on NVIDIA server ==="
if [ ! -f "${VENV_PATH}/bin/activate" ]; then
    echo "ERROR: Expected venv not found at ${VENV_PATH}"
    exit 1
fi
# shellcheck disable=SC1091
source "${VENV_PATH}/bin/activate"

cd "${REPO_ROOT}"

# Install this package in editable mode without touching existing deps or triggering --user
python -m pip install --no-user --no-deps -e .

# Verify environment & dataset paths
bash "${SCRIPT_DIR}/verify_environment.sh"

echo "Running CPU unit tests inside NVIDIA venv..."
python -m unittest discover -s tests -v

echo "Setup complete."
