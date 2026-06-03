#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"

"$PYTHON_BIN" -m py_compile \
  experiments/src/*.py \
  experiments/run_processalert_experiment.py \
  experiments/run_processalert_unified_protocol_grid.py \
  experiments/run_processalert_cifar100_action_grid.py \
  experiments/run_processalert_supplemental_audits.py \
  experiments/run_imagenet100_processalert.py \
  experiments/run_processalert_temporal_downstream.py \
  experiments/build_processalert_downstream_closure.py \
  experiments/build_processalert_downstream_matrix_and_mixed.py \
  experiments/build_processalert_nature_figures.py \
  experiments/build_processalert_paper_figures.py

"$PYTHON_BIN" - <<'PY'
from pathlib import Path

required = [
    Path("README.md"),
    Path("docs/data_download.md"),
    Path("docs/experiment_protocols.md"),
    Path("docs/reports_index.md"),
    Path("reports/processalert_unified_protocol_grid_seed3407/first_report.md"),
    Path("reports/processalert_downstream_closure_seed3407/first_report.md"),
    Path("reports/processalert_nature_figures_seed3407/first_report.md"),
]
missing = [str(path) for path in required if not path.exists()]
if missing:
    raise SystemExit("Missing required files: " + ", ".join(missing))

large_files = []
for path in Path(".").rglob("*"):
    if ".git" in path.parts:
        continue
    if path.is_file() and path.stat().st_size > 5 * 1024 * 1024:
        large_files.append(f"{path} ({path.stat().st_size} bytes)")
if large_files:
    raise SystemExit("Unexpected large files: " + ", ".join(large_files))

print("smoke_test: ok")
PY
