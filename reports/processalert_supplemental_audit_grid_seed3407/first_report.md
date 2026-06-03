# ProcessAlert Supplemental Audit Grid

## Scope

- This is an action/audit supplement only: no model training, no new detector, no multi-seed run.
- ID: CIFAR-10; scorer: corrected kNN; tau=0.05; alpha=0.01.
- OOD pools: CIFAR-100, TinyImageNet, MNIST, SVHN, Textures/DTD, Places365.
- Synthetic provenance: 5 sources x 10 batches, equal and unequal source-size modes.

## P4 Rate Curve

| p4_rate | size_mode | rows | source_strict_trigger_rate | mean_history_polluted | mean_history_tail_count | mean_history_abnormal_tail_burden | mean_future_polluted | mean_future_blocked_polluted | mean_future_accepted_polluted | mean_future_delayed_clean | mean_checked_images | mean_checked_polluted | mean_total_cost | future_block_rate | future_accept_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0500 | equal | 6 | 0.3333 | 50.0000 | 82.0000 | 32.0000 | 50.0000 | 23.6667 | 26.3333 | 316.6667 | 100.0000 | 24.5000 | 890.0000 | 0.4733 | 0.5267 |
| 0.0500 | unequal | 6 | 0.0000 | 50.0000 | 70.3333 | 20.3333 | 50.0000 | 10.3333 | 39.6667 | 0.0000 | 100.0000 | 18.5000 | 915.0000 | 0.2067 | 0.7933 |
| 0.1000 | equal | 6 | 1.0000 | 100.0000 | 101.0000 | 51.0000 | 100.0000 | 100.0000 | 0.0000 | 900.0000 | 100.0000 | 57.3333 | 1340.0000 | 1.0000 | 0.0000 |
| 0.1000 | unequal | 6 | 0.6667 | 100.0000 | 96.6667 | 46.6667 | 100.0000 | 70.8333 | 29.1667 | 600.0000 | 100.0000 | 42.5000 | 1508.3333 | 0.7083 | 0.2917 |
| 0.2000 | equal | 6 | 1.0000 | 200.0000 | 158.6667 | 108.6667 | 200.0000 | 200.0000 | 0.0000 | 800.0000 | 100.0000 | 77.3333 | 2330.0000 | 1.0000 | 0.0000 |
| 0.2000 | unequal | 6 | 1.0000 | 200.0000 | 146.1667 | 96.1667 | 200.0000 | 200.0000 | 0.0000 | 800.0000 | 100.0000 | 79.1667 | 2330.0000 | 1.0000 | 0.0000 |
| 0.4000 | equal | 6 | 1.0000 | 400.0000 | 257.6667 | 207.6667 | 400.0000 | 400.0000 | 0.0000 | 600.0000 | 100.0000 | 91.8333 | 4310.0000 | 1.0000 | 0.0000 |
| 0.4000 | unequal | 6 | 1.0000 | 400.0000 | 249.5000 | 199.5000 | 400.0000 | 400.0000 | 0.0000 | 600.0000 | 100.0000 | 90.3333 | 4310.0000 | 1.0000 | 0.0000 |

## Binomial/Hypergeometric Ablation

The ablation rows isolate process-test triggers. `ProcessAlert` adds the full fallback action policy and cost execution.

| method | protocol | rows | action_accuracy | target_accuracy | clean_false_action_rate | p1_false_process_alert_rate | source_strict_rate | batch_quarantine_rate | sample_cleaning_rate | accept_rate | mean_accepted_polluted | mean_blocked_polluted | mean_delayed_clean | mean_total_cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BinomialOnlyAudit | P0 | 12 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| DualAudit | P0 | 12 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| HypergeomOnlyAudit | P0 | 12 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ProcessAlert | P0 | 12 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| BinomialOnlyAudit | P1_scatter_400 | 12 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 357.3333 | 42.6667 | 1103.1667 | 3933.6500 |
| DualAudit | P1_scatter_400 | 12 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 400.0000 | 0.0000 | 0.0000 | 4000.0000 |
| HypergeomOnlyAudit | P1_scatter_400 | 12 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 400.0000 | 0.0000 | 0.0000 | 4000.0000 |
| ProcessAlert | P1_scatter_400 | 12 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 352.8333 | 47.1667 | 0.0000 | 3628.3333 |
| BinomialOnlyAudit | P2_source_20pct | 12 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 200.0000 | 200.0000 | 800.0000 | 2330.0000 |
| DualAudit | P2_source_20pct | 12 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 200.0000 | 200.0000 | 800.0000 | 2330.0000 |
| HypergeomOnlyAudit | P2_source_20pct | 12 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 200.0000 | 200.0000 | 800.0000 | 2330.0000 |
| ProcessAlert | P2_source_20pct | 12 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 200.0000 | 200.0000 | 800.0000 | 2330.0000 |
| BinomialOnlyAudit | P3_batch_40pct | 12 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 90.0000 | 135.0000 | 53.5000 |
| DualAudit | P3_batch_40pct | 12 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 90.0000 | 135.0000 | 53.5000 |
| HypergeomOnlyAudit | P3_batch_40pct | 12 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 90.0000 | 135.0000 | 53.5000 |
| ProcessAlert | P3_batch_40pct | 12 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 90.0000 | 135.0000 | 53.5000 |
| BinomialOnlyAudit | P4_persistent_10pct | 12 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 100.0000 | 100.0000 | 900.0000 | 1340.0000 |
| DualAudit | P4_persistent_10pct | 12 | 0.8333 | 0.8333 | 0.0000 | 0.0000 | 0.8333 | 0.0000 | 0.0000 | 0.1667 | 116.6667 | 83.3333 | 750.0000 | 1450.0000 |
| HypergeomOnlyAudit | P4_persistent_10pct | 12 | 0.8333 | 0.8333 | 0.0000 | 0.0000 | 0.8333 | 0.0000 | 0.0000 | 0.1667 | 116.6667 | 83.3333 | 750.0000 | 1450.0000 |
| ProcessAlert | P4_persistent_10pct | 12 | 0.8333 | 0.8333 | 0.0000 | 0.0000 | 0.8333 | 0.0000 | 0.1667 | 0.0000 | 112.4167 | 87.5833 | 750.0000 | 1424.1667 |
| BinomialOnlyAudit | P4_persistent_20pct | 12 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 200.0000 | 200.0000 | 800.0000 | 2330.0000 |
| DualAudit | P4_persistent_20pct | 12 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 200.0000 | 200.0000 | 800.0000 | 2330.0000 |
| HypergeomOnlyAudit | P4_persistent_20pct | 12 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 200.0000 | 200.0000 | 800.0000 | 2330.0000 |
| ProcessAlert | P4_persistent_20pct | 12 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 200.0000 | 200.0000 | 800.0000 | 2330.0000 |
| BinomialOnlyAudit | P4_persistent_40pct | 12 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 400.0000 | 400.0000 | 600.0000 | 4310.0000 |
| DualAudit | P4_persistent_40pct | 12 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 400.0000 | 400.0000 | 600.0000 | 4310.0000 |
| HypergeomOnlyAudit | P4_persistent_40pct | 12 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 400.0000 | 400.0000 | 600.0000 | 4310.0000 |
| ProcessAlert | P4_persistent_40pct | 12 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 400.0000 | 400.0000 | 600.0000 | 4310.0000 |
| BinomialOnlyAudit | P4_persistent_5pct | 12 | 0.6667 | 0.6667 | 0.0000 | 0.0000 | 0.6667 | 0.0000 | 0.0000 | 0.3333 | 66.6667 | 33.3333 | 633.3333 | 896.6667 |
| DualAudit | P4_persistent_5pct | 12 | 0.1667 | 0.1667 | 0.0000 | 0.0000 | 0.1667 | 0.0000 | 0.0000 | 0.8333 | 91.6667 | 8.3333 | 158.3333 | 974.1667 |
| HypergeomOnlyAudit | P4_persistent_5pct | 12 | 0.1667 | 0.1667 | 0.0000 | 0.0000 | 0.1667 | 0.0000 | 0.0000 | 0.8333 | 91.6667 | 8.3333 | 158.3333 | 974.1667 |
| ProcessAlert | P4_persistent_5pct | 12 | 0.1667 | 0.1667 | 0.0000 | 0.0000 | 0.1667 | 0.0000 | 0.8333 | 0.0000 | 76.1667 | 23.8333 | 158.3333 | 902.5000 |

## Audit Budget Sensitivity

| sample_budget | audit_budget | rows | action_accuracy | target_accuracy | clean_false_action_rate | p1_false_process_alert_rate | mean_checked_images | mean_checked_polluted | mean_quarantined_batches | mean_strict_sources | mean_accepted_polluted | mean_blocked_polluted | mean_delayed_clean | mean_total_cost | blocked_polluted_per_cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50.0000 | 10.0000 | 96.0000 | 0.8750 | 0.8750 | 0.0000 | 0.0000 | 38.7500 | 25.3229 | 2.6250 | 0.5000 | 171.6771 | 127.0729 | 405.4167 | 1873.5625 | 0.0678 |
| 50.0000 | 20.0000 | 96.0000 | 0.8750 | 0.8750 | 0.0000 | 0.0000 | 65.0000 | 43.8542 | 2.6250 | 0.5000 | 171.6771 | 127.0729 | 405.4167 | 1899.8125 | 0.0669 |
| 50.0000 | 50.0000 | 96.0000 | 0.8750 | 0.8750 | 0.0000 | 0.0000 | 143.7500 | 85.3646 | 2.6250 | 0.5000 | 171.6771 | 127.0729 | 405.4167 | 1978.5625 | 0.0642 |
| 100.0000 | 10.0000 | 96.0000 | 0.8750 | 0.8750 | 0.0000 | 0.0000 | 51.2500 | 29.3229 | 2.6250 | 0.5000 | 167.6771 | 131.0729 | 405.4167 | 1846.0625 | 0.0710 |
| 100.0000 | 20.0000 | 96.0000 | 0.8750 | 0.8750 | 0.0000 | 0.0000 | 77.5000 | 47.8542 | 2.6250 | 0.5000 | 167.6771 | 131.0729 | 405.4167 | 1872.3125 | 0.0700 |
| 100.0000 | 50.0000 | 96.0000 | 0.8750 | 0.8750 | 0.0000 | 0.0000 | 156.2500 | 89.3646 | 2.6250 | 0.5000 | 167.6771 | 131.0729 | 405.4167 | 1951.0625 | 0.0672 |
| 200.0000 | 10.0000 | 96.0000 | 0.8750 | 0.8750 | 0.0000 | 0.0000 | 76.2500 | 36.5521 | 2.6250 | 0.5000 | 160.4479 | 138.3021 | 405.4167 | 1798.7708 | 0.0769 |
| 200.0000 | 20.0000 | 96.0000 | 0.8750 | 0.8750 | 0.0000 | 0.0000 | 102.5000 | 55.0833 | 2.6250 | 0.5000 | 160.4479 | 138.3021 | 405.4167 | 1825.0208 | 0.0758 |
| 200.0000 | 50.0000 | 96.0000 | 0.8750 | 0.8750 | 0.0000 | 0.0000 | 181.2500 | 96.5938 | 2.6250 | 0.5000 | 160.4479 | 138.3021 | 405.4167 | 1903.7708 | 0.0726 |

## Interpretation Boundary

- The P4 curve measures whether source-history evidence plus future top-h review blocks future pollution; it is not a model-accuracy result.
- `BinomialOnlyAudit` tests abnormal burden only, while `HypergeomOnlyAudit` tests concentration given the global tail count. The dual rows require both.
- Budget sensitivity changes review execution (`B` and `h`), not the underlying sample scorer or thresholds.
- These results are controlled synthetic-provenance evidence and should not be written as production data-lake guarantees.

## Manifest

- script: `experiments/run_processalert_supplemental_audits.py`
- report_dir: `<SOURCE_PROJECT_ROOT>/reports/processalert_supplemental_audit_grid_seed3407`
- elapsed_seconds: `26.4`
