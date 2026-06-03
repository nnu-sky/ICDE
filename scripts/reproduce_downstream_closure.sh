#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ "${RUN_REPRO:-0}" != "1" ]]; then
  cat <<'MSG'
This script rebuilds downstream closure summaries from existing downstream result tables.
It does not train models. Full fixed-update training requires datasets, model weights,
and run artifacts that are intentionally excluded from this public package.

To run after preparing the required upstream result directories:
  RUN_REPRO=1 ./scripts/reproduce_downstream_closure.sh

To launch the fixed-update runner after preparing data and a base model:
  RUN_FIXED_UPDATE_TRAINING=1 DATA_ROOT=<DATA_ROOT> BASE_CHECKPOINT=<CHECKPOINT> ./scripts/reproduce_downstream_closure.sh
MSG
  exit 0
fi

if [[ "${RUN_FIXED_UPDATE_TRAINING:-0}" == "1" ]]; then
  : "${DATA_ROOT:?Set DATA_ROOT to your local dataset root.}"
  : "${BASE_CHECKPOINT:?Set BASE_CHECKPOINT to the prepared CIFAR-100 base model.}"
  RUN_ROOT="${RUN_ROOT:-runs/processalert}"
  OUTPUT_DIR="${OUTPUT_DIR:-reports/processalert_temporal_focused_formal_cifar100_tiny_sourcefixed_seed3407}"
  DEVICE="${DEVICE:-cuda}"
  "$PYTHON_BIN" experiments/run_processalert_temporal_downstream.py \
    --id-dataset cifar100 \
    --cifar-root "$DATA_ROOT/cifarpy" \
    --data-root "$DATA_ROOT/patt_shared/data" \
    --split-manifest experiments/splits/cifar100_temporal_strict_v3_seed3407.json \
    --base-checkpoint "$BASE_CHECKPOINT" \
    --report-dir "$OUTPUT_DIR" \
    --run-root "$RUN_ROOT" \
    --ood-pools tinyimagenet \
    --protocols source_40pct_temporal \
    --strategies AcceptAll GlobalTopB ProcessAlert FullReview CleanOracle \
    --budget-modes same_steps \
    --seed 3407 \
    --lake-seed 0 \
    --update-steps 1000 \
    --incremental-lr 0.0005 \
    --replay-ratio 1.0 \
    --device "$DEVICE"
fi

if [[ -d reports/processalert_temporal_focused_formal_cifar100_tiny_sourcefixed_seed3407 ]]; then
  "$PYTHON_BIN" experiments/build_processalert_downstream_closure.py
else
  cat <<'MSG' >&2
Missing full downstream result directories. The public artifact includes the
paper-facing closure package, but not the full training outputs needed to rebuild it.
MSG
  exit 2
fi

if [[ -n "${SCORE_TABLE:-}" && -n "${REFERENCE_TABLE:-}" ]]; then
  "$PYTHON_BIN" experiments/build_processalert_downstream_matrix_and_mixed.py \
    --score-table "$SCORE_TABLE" \
    --reference-table "$REFERENCE_TABLE" \
    --closure-dir reports/processalert_downstream_closure_seed3407 \
    --report-dir reports/processalert_cifar100_downstream_matrix_mixed_seed3407
fi
