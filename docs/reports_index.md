# Reports Index

This repository keeps only paper-facing summaries, compact CSV/Markdown tables,
and small figure files.

## Included Reports

| Directory | Contents |
| --- | --- |
| `reports/processalert_unified_protocol_grid_seed3407/` | Unified P0-P4 action/cost summaries for CIFAR-10, CIFAR-100, and ImageNet-100; compact kNN summary tables and PNG previews. |
| `reports/processalert_supplemental_audit_grid_seed3407/` | P4 rate curves, two-layer audit ablations, and budget sensitivity summaries. |
| `reports/processalert_downstream_closure_seed3407/` | Fixed-update downstream closure reports, cost sensitivity tables, scenario matrix, and small figure exports. |
| `reports/processalert_cifar100_downstream_matrix_mixed_seed3407/` | CIFAR-100 downstream scenario matrix and a mixed temporal action/cost diagnostic. |
| `reports/processalert_nature_figures_seed3407/` | SVG/PNG figure pack generated from included summary tables. |
| `reports/imagenet100_processalert_unified_supplement_seed3407/` | Compact ImageNet-100 unified-grid supplement tables. |

## Excluded Report Classes

- Raw per-window action grids when they are only intermediate tables.
- Raw sample score caches.
- Feature caches and kNN reference arrays.
- Model checkpoints and training logs.
- Placeholder figures superseded by vector figures.
- Dataset files and extracted image trees.

## How To Rebuild Figures

Run:

```bash
./scripts/build_figures.sh
```

The script reads the included summary tables and writes figure files under
`reports/processalert_nature_figures_seed3407/figures/`.

