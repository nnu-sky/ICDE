# Cost Sensitivity Report

No model was retrained for this report. Costs are recomputed from existing
action tables and count components.

Cost regimes:

| regime | c_img | c_batch | c_source | c_clean | c_bad |
| --- | ---: | ---: | ---: | ---: | ---: |
| default | 1.0 | 20.0 | 50.0 | 0.1 | 10.0 |
| low_pollution_acceptance | 1.0 | 20.0 | 50.0 | 0.1 | 2.0 |
| high_pollution_acceptance | 1.0 | 20.0 | 50.0 | 0.1 | 50.0 |
| high_clean_delay | 1.0 | 20.0 | 50.0 | 1.0 | 10.0 |
| high_management | 1.0 | 100.0 | 250.0 | 0.1 | 10.0 |
| high_human_review | 5.0 | 20.0 | 50.0 | 0.1 | 10.0 |

Core comparison against AcceptAll:

```text
c_bad * blocked_polluted_by_ProcessAlert_vs_AcceptAll
>
c_img * checked_images
+ c_batch * quarantined_batches
+ c_source * strict_sources
+ c_clean * delayed_clean_images
```

When this inequality holds, the pollution acceptance cost avoided by
ProcessAlert is larger than its extra governance/review/delay cost.

## Main Scenario: CIFAR-100 + TinyImageNet Bad Source 40%

| cost_regime | acceptall_total_cost | globaltopb_total_cost | processalert_total_cost | fullreview_total_cost | processalert_below_fullreview | processalert_below_acceptall | pollution_cost_times_prevented | processalert_governance_cost_side | acceptall_condition_holds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | 4000.0000 | 3710.0000 | 310.0000 | 5000.0000 | True | True | 4000.0000 | 310.0000 | True |
| low_pollution_acceptance | 800.0000 | 822.0000 | 310.0000 | 5000.0000 | True | True | 800.0000 | 310.0000 | True |
| high_pollution_acceptance | 20000.0000 | 18150.0000 | 310.0000 | 5000.0000 | True | True | 20000.0000 | 310.0000 | True |
| high_clean_delay | 4000.0000 | 3710.0000 | 850.0000 | 5000.0000 | True | True | 4000.0000 | 850.0000 | True |
| high_management | 4000.0000 | 3710.0000 | 910.0000 | 5000.0000 | True | True | 4000.0000 | 910.0000 | True |
| high_human_review | 4000.0000 | 4110.0000 | 710.0000 | 25000.0000 | True | True | 4000.0000 | 710.0000 | True |

In the main row, ProcessAlert remains below FullReview in every tested cost
regime. It is below AcceptAll whenever avoided pollution cost exceeds its
governance side; this holds in all six tested regimes for the main bad-source
40% setting.

Full component tables are written to:

- `tables/cost_sensitivity_components.csv`
- `tables/cost_sensitivity_comparison.csv`
