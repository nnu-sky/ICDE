# Downstream Scenario Matrix

This matrix is prepared for paper-table selection. It does not add new datasets
or tune training budgets.

| scenario | role | processalert_action | score_visible | future_pollution_accepted_change | accepted_abnormal_burden_change | processalert_cost | fullreview_cost | cleanoracle_acc | acceptall_acc | processalert_acc | conclusion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CIFAR-100 + TinyImageNet bad source 40% | 主结果 | source_strict | 可见 | 400 -> 0 | 60.00 -> 4.00 | 310.00 | 5000.00 | 0.7313 | 0.7063 | 0.7283 | 坏来源 40% 主闭环：source_strict，未来污染 400 -> 0，固定更新预算下 ProcessAlert 接近 CleanOracle。 |
| CIFAR-100 + TinyImageNet random scatter | 边界/支撑 | sample_cleaning | 可见 | 400 -> 371 | 61.00 -> 33.45 | 3810.00 | 5000.00 | 0.7270 | 0.7231 | 0.7231 | 随机散落不应升级为 source/batch 过程告警；ProcessAlert 做样本清理。 |
| CIFAR-100 + TinyImageNet bad source 20% | 边界 | source_strict | 可见 | 200 -> 0 | 12.00 -> 0.00 | 330.00 | 5000.00 | 0.7283 | 0.7233 | 0.7271 | 低污染坏来源仍可治理未来污染，但模型伤害 gap 较小，不能替代 40% 主结果。 |
| CIFAR-100 + TinyImageNet bad batch 80% | 支撑/边界 | batch_quarantine | 不足 | 320 -> 0 | 30.00 -> 0.00 | 88.00 | 5000.00 | 0.7314 | 0.7214 | 0.7303 | batch_quarantine 动作和未来污染阻断成立；分数可见性不足，作为批次治理边界。 |
| CIFAR-100 + DTD bad source | 支撑 | source_strict | 可见 | 665 -> 0 | 125.25 -> 2.50 | 350.00 | 4995.00 | 0.7274 | 0.7120 | 0.7204 | 纹理污染压力测试：source_strict 可阻断未来污染，但不是主对象级场景。 |
| CIFAR-100 + Places365 bad source | 边界 | accept | 不足 | 400 -> 400 | 28.00 -> 28.00 | 4000.00 | 5000.00 | 0.7081 | 0.7026 | 0.7029 | score/action 边界：ProcessAlert 接收该窗口，不能作为正向下游主结果。 |
| CIFAR-10 complete protocol summary | 支撑 | mixed protocol actions | 完整动作/成本覆盖，非下游主结果 | 290.0 -> 181.8 | 178.60 -> 115.71 | 1986.00 | 5000.00 | 0.9317 | 0.9304 | 0.9307 | CIFAR-10 提供 5 个 OOD pool x 4 个协议的动作/成本覆盖；模型准确率不是主证据。 |

Main interpretation:

- Bad source 40% is the main controlled downstream closure row.
- Random scatter shows ProcessAlert does not escalate diffuse pollution into a process alert.
- Bad source 20% shows lower-contamination governance but a weaker model-harm gap.
- Bad batch 80% supports the batch-quarantine action while remaining a score-visibility boundary.
- DTD/Textures is a secondary stress row.
- Places365 is a negative scorer/action boundary.
- CIFAR-10 provides broad action/cost coverage, not the main downstream model metric claim.
