#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ "${RUN_REPRO:-0}" != "1" ]]; then
  cat <<'MSG'
This script rebuilds the unified action/cost grid from cached upstream score tables.
It is disabled by default because raw score caches are not included in the public artifact.

To run after preparing the required score tables:
  RUN_REPRO=1 ./scripts/reproduce_unified_grid.sh
MSG
  exit 0
fi

required=(
  "reports/diagnostic_score_distributions_cifar10_seed3407/tables/sample_scores_wide.csv"
  "reports/processalert_cifar10_calibration_reference_seed3407/tables/train_reference_scores.csv"
  "reports/diagnostic_score_distributions_cifar100_mnist_fallback_seed3407/tables/sample_scores_wide_with_mnist.csv"
  "reports/processalert_cifar100_calibration_reference_seed3407/tables/train_reference_scores.csv"
)

for file in "${required[@]}"; do
  if [[ ! -f "$file" ]]; then
    printf 'Missing required upstream table: %s\n' "$file" >&2
    exit 2
  fi
done

"$PYTHON_BIN" experiments/run_processalert_unified_protocol_grid.py \
  --report-dir reports/processalert_unified_protocol_grid_seed3407 \
  --seed 3407 \
  --tau 0.05 \
  --alpha 0.01 \
  --score-columns kNN

