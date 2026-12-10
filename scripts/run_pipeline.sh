#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Default mode runs full data foundation & preparation ONLY (does not launch GPU training).
# Pass --with-training explicitly to run smoke test + baseline A + baseline B + evaluation sequentially.
WITH_TRAINING=false
if [ "${1:-}" = "--with-training" ]; then
    WITH_TRAINING=true
fi

echo "=== Phase 1 Full Data Pipeline ==="
bash "${SCRIPT_DIR}/verify_environment.sh"
bash "${SCRIPT_DIR}/run_preprocessing.sh"
bash "${SCRIPT_DIR}/run_dataset_preparation.sh"

if [ "${WITH_TRAINING}" = true ]; then
    echo "=== Explicit Training & Evaluation Requested ==="
    python -m night_wildlife training-readiness --experiment baseline_B
    bash "${SCRIPT_DIR}/run_smoke_test.sh" baseline_A
    bash "${SCRIPT_DIR}/run_baseline_A.sh"
    bash "${SCRIPT_DIR}/run_baseline_B.sh"
    bash "${SCRIPT_DIR}/run_evaluation.sh"
else
    echo "Data preparation complete. Full GPU training was NOT started automatically."
    echo "Next steps: bash scripts/run_smoke_test.sh baseline_A"
fi
