# ProcessAlert ICDE 2027 Artifact

ProcessAlert is a cost-aware ingestion audit layer for visual training data
lakes. It takes image-level abnormality scores and source/batch provenance,
calibrates clean-tail evidence, tests whether abnormal burden is localized in
actionable provenance regions, and maps the evidence to ingestion actions:
admit, sample cleaning, batch delay, or source strict review.

This repository is a public, lightweight supplement package for the ICDE 2027
submission. It contains the action-layer code, paper-facing protocol summaries,
small CSV tables, and small figures. It intentionally excludes datasets, model
weights, raw score caches, and long-run logs.

## Contents

- `experiments/src/`: reusable audit, scoring, simulation, and metric helpers.
- `experiments/*.py`: paper-facing action-grid, downstream-summary, and figure
  builders.
- `scripts/`: safe entry points for smoke checks, table regeneration, downstream
  summary rebuilding, and figure rebuilding.
- `docs/`: public protocol, data, report, and privacy notes.
- `reports/`: selected paper-facing summaries, tables, and figures.
- `artifact_manifest.json`: file manifest, source commit metadata, included
  entry points, and excluded artifact classes.

## Quick Start

Create the environment:

```bash
conda env create -f environment.yml
conda activate processalert-artifact
```

Run the lightweight check:

```bash
./scripts/smoke_test.sh
```

Rebuild the figure pack from included summary tables:

```bash
./scripts/build_figures.sh
```

The smoke test does not import heavy ML libraries, download data, or train
models. Figure rebuilding uses the small CSV tables already included here.

## Data

No dataset files are included. See `docs/data_download.md` for the expected ID
and OOD datasets, split semantics, and directory placeholders. Use
`<DATA_ROOT>` for local dataset storage and keep generated caches outside the
repository unless they are small paper-facing summaries.

## Reproduction Entry Points

Action-grid reproduction from cached score tables:

```bash
RUN_REPRO=1 ./scripts/reproduce_unified_grid.sh
```

Downstream closure and mixed-scenario summary rebuilding:

```bash
RUN_REPRO=1 ./scripts/reproduce_downstream_closure.sh
```

Both commands check for required upstream tables before running. Full raw score
generation and fixed-update model training are intentionally not launched by
default because they require datasets, checkpoints, and GPU time.

## Expected Outputs

- `reports/processalert_unified_protocol_grid_seed3407/`: unified P0-P4 action
  and cost summaries.
- `reports/processalert_downstream_closure_seed3407/`: fixed-update downstream
  closure summaries and cost sensitivity tables.
- `reports/processalert_cifar100_downstream_matrix_mixed_seed3407/`: downstream
  scenario matrix and mixed temporal action/cost diagnostic.
- `reports/processalert_nature_figures_seed3407/figures/`: rebuilt SVG/PNG/PDF
  figure pack after `build_figures.sh`.

## Citation

If this artifact is used before publication, cite the submission as:

```bibtex
@misc{processalert2027artifact,
  title = {ProcessAlert: Cost-Aware Ingestion Auditing for Visual Training Data Lakes},
  year = {2027},
  note = {ICDE 2027 submission artifact}
}
```

## License

This package currently uses the MIT License. The source project did not contain
an explicit license file at packaging time; confirm the final license before
public submission.

## Public Release Checklist

- Confirm final paper title, author list, and citation metadata.
- Confirm the final repository license with all contributors.
- Re-run `./scripts/smoke_test.sh`.
- Re-run the privacy scan described in `docs/security_and_privacy.md`.
- Verify that no datasets, model weights, raw score caches, or long logs were
  added before upload.

