# CIFAR-100 Downstream Matrix And Mixed Temporal Scenario

## Scope

- This package consolidates existing CIFAR-100 downstream scenario rows and adds one no-training mixed temporal action/cost scenario.
- The downstream matrix is copied from existing closure artifacts; no downstream model is retrained here.
- The mixed scenario uses existing CIFAR-100 corrected-kNN scores and calibration reference only.
- It does not edit paper text, add detectors, or run multi-seed experiments.

## Downstream Small Matrix

| scenario | role | processalert_action | score_visible | future_pollution_accepted_change | accepted_abnormal_burden_change | processalert_cost | fullreview_cost | cleanoracle_acc | acceptall_acc | processalert_acc | conclusion | paper_role_order |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CIFAR-100 + TinyImageNet bad source 40% | 主结果 | source_strict | 可见 | 400 -> 0 | 60.00 -> 4.00 | 310.0000 | 5000.0000 | 0.7313 | 0.7063 | 0.7283 | 坏来源 40% 主闭环：source_strict，未来污染 400 -> 0，固定更新预算下 ProcessAlert 接近 CleanOracle。 | 0 |
| CIFAR-100 + TinyImageNet bad source 20% | 边界 | source_strict | 可见 | 200 -> 0 | 12.00 -> 0.00 | 330.0000 | 5000.0000 | 0.7283 | 0.7233 | 0.7271 | 低污染坏来源仍可治理未来污染，但模型伤害 gap 较小，不能替代 40% 主结果。 | 1 |
| CIFAR-100 + TinyImageNet random scatter | 边界/支撑 | sample_cleaning | 可见 | 400 -> 371 | 61.00 -> 33.45 | 3810.0000 | 5000.0000 | 0.7270 | 0.7231 | 0.7231 | 随机散落不应升级为 source/batch 过程告警；ProcessAlert 做样本清理。 | 2 |
| CIFAR-100 + TinyImageNet bad batch 80% | 支撑/边界 | batch_quarantine | 不足 | 320 -> 0 | 30.00 -> 0.00 | 88.0000 | 5000.0000 | 0.7314 | 0.7214 | 0.7303 | batch_quarantine 动作和未来污染阻断成立；分数可见性不足，作为批次治理边界。 | 3 |
| CIFAR-100 + DTD bad source | 支撑 | source_strict | 可见 | 665 -> 0 | 125.25 -> 2.50 | 350.0000 | 4995.0000 | 0.7274 | 0.7120 | 0.7204 | 纹理污染压力测试：source_strict 可阻断未来污染，但不是主对象级场景。 | 4 |
| CIFAR-100 + Places365 bad source | 边界 | accept | 不足 | 400 -> 400 | 28.00 -> 28.00 | 4000.0000 | 5000.0000 | 0.7081 | 0.7026 | 0.7029 | score/action 边界：ProcessAlert 接收该窗口，不能作为正向下游主结果。 | 5 |

## Mixed Temporal Contamination Components

| component | pool_key | ood_pool | positions | history_polluted | future_polluted | source_ids | cell_ids | size_mode |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bad_source_source3_40pct | tinyimagenet | TinyImageNet | 800 | 400 | 400 | source_3 | source_3_batch_1,source_3_batch_10,source_3_batch_2,source_3_batch_3,source_3_batch_4,source_3_batch_5,source_3_batch_6,source_3_batch_7 | equal |
| bad_batch_source4_batch7_80pct | dtd | Textures/DTD | 160 | 0 | 160 | source_4 | source_4_batch_7 | equal |
| low_rate_persistent_source5_5pct | cifar10 | CIFAR-10 | 100 | 50 | 50 | source_5 | source_5_batch_1,source_5_batch_10,source_5_batch_2,source_5_batch_3,source_5_batch_4,source_5_batch_5,source_5_batch_6,source_5_batch_7 | equal |
| future_random_scatter_80 | places365 | Places365 | 80 | 0 | 80 | source_1,source_2 | source_1_batch_10,source_1_batch_6,source_1_batch_7,source_1_batch_8,source_1_batch_9,source_2_batch_10,source_2_batch_6,source_2_batch_7 | equal |
| bad_source_source3_40pct | tinyimagenet | TinyImageNet | 800 | 400 | 400 | source_3 | source_3_batch_1,source_3_batch_10,source_3_batch_2,source_3_batch_3,source_3_batch_4,source_3_batch_5,source_3_batch_6,source_3_batch_7 | unequal |
| bad_batch_source4_batch7_80pct | dtd | Textures/DTD | 200 | 0 | 200 | source_4 | source_4_batch_7 | unequal |
| low_rate_persistent_source5_5pct | cifar10 | CIFAR-10 | 150 | 75 | 75 | source_5 | source_5_batch_1,source_5_batch_10,source_5_batch_2,source_5_batch_3,source_5_batch_4,source_5_batch_5,source_5_batch_6,source_5_batch_7 | unequal |
| future_random_scatter_80 | places365 | Places365 | 80 | 0 | 80 | source_1,source_2 | source_1_batch_10,source_1_batch_6,source_1_batch_7,source_1_batch_8,source_1_batch_9,source_2_batch_10,source_2_batch_6,source_2_batch_7 | unequal |

## Mixed Temporal Main Comparison (equal source sizes)

| method | decision_action | selected_sources | selected_cells | checked_images | accepted_polluted_images | blocked_polluted_images | delayed_clean_images | accepted_abnormal_burden | total_cost | detects_bad_source3 | detects_bad_batch_source4_batch7 | false_process_sources | false_process_cells |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AcceptAll | accept |  |  | 0 | 690 | 0 | 0 | 135.0000 | 6900.0000 | False | False |  |  |
| GlobalTopB | sample_cleaning |  |  | 100 | 628 | 62 | 0 | 76.1000 | 6380.0000 | False | False |  |  |
| BinomialBurden | source_strict+batch_quarantine | source_3 | source_4_batch_7 | 120 | 130 | 560 | 640 | 2.0000 | 1654.0000 | True | True |  |  |
| HypergeomConcentration | source_strict+batch_quarantine | source_3 | source_4_batch_7 | 120 | 130 | 560 | 640 | 2.0000 | 1654.0000 | True | True |  |  |
| DualAudit | source_strict+batch_quarantine | source_3 | source_4_batch_7 | 120 | 130 | 560 | 640 | 2.0000 | 1654.0000 | True | True |  |  |
| ProcessAlert | source_strict+batch_quarantine+sample_cleaning | source_3 | source_4_batch_7 | 220 | 122 | 568 | 640 | 0.0000 | 1674.0000 | True | True |  |  |
| FullReview | full_review |  |  | 5000 | 0 | 690 | 0 | 0.5000 | 5000.0000 | False | False |  |  |

## Interpretation Boundary

- P0-P4 remain controlled mechanism protocols; the mixed scenario is a system-level action/cost diagnostic.
- The mixed scenario permits composite actions because multiple process problems are present in one window.
- The mixed scenario is not a model-training result; it should be paired with the downstream small matrix rather than replacing it.
- Source and batch metadata remain synthetic provenance.

## Manifest

- script: `experiments/build_processalert_downstream_matrix_and_mixed.py`
- report_dir: `<SOURCE_PROJECT_ROOT>/reports/processalert_cifar100_downstream_matrix_mixed_seed3407`
- elapsed_seconds: `2.0`
