| scenario | role | processalert_action | score_visible | future_pollution_accepted_change | accepted_abnormal_burden_change | processalert_cost | fullreview_cost | cleanoracle_acc | acceptall_acc | processalert_acc | conclusion | paper_role_order |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CIFAR-100 + TinyImageNet bad source 40% | 主结果 | source_strict | 可见 | 400 -> 0 | 60.00 -> 4.00 | 310.0000 | 5000.0000 | 0.7313 | 0.7063 | 0.7283 | 坏来源 40% 主闭环：source_strict，未来污染 400 -> 0，固定更新预算下 ProcessAlert 接近 CleanOracle。 | 0 |
| CIFAR-100 + TinyImageNet bad source 20% | 边界 | source_strict | 可见 | 200 -> 0 | 12.00 -> 0.00 | 330.0000 | 5000.0000 | 0.7283 | 0.7233 | 0.7271 | 低污染坏来源仍可治理未来污染，但模型伤害 gap 较小，不能替代 40% 主结果。 | 1 |
| CIFAR-100 + TinyImageNet random scatter | 边界/支撑 | sample_cleaning | 可见 | 400 -> 371 | 61.00 -> 33.45 | 3810.0000 | 5000.0000 | 0.7270 | 0.7231 | 0.7231 | 随机散落不应升级为 source/batch 过程告警；ProcessAlert 做样本清理。 | 2 |
| CIFAR-100 + TinyImageNet bad batch 80% | 支撑/边界 | batch_quarantine | 不足 | 320 -> 0 | 30.00 -> 0.00 | 88.0000 | 5000.0000 | 0.7314 | 0.7214 | 0.7303 | batch_quarantine 动作和未来污染阻断成立；分数可见性不足，作为批次治理边界。 | 3 |
| CIFAR-100 + DTD bad source | 支撑 | source_strict | 可见 | 665 -> 0 | 125.25 -> 2.50 | 350.0000 | 4995.0000 | 0.7274 | 0.7120 | 0.7204 | 纹理污染压力测试：source_strict 可阻断未来污染，但不是主对象级场景。 | 4 |
| CIFAR-100 + Places365 bad source | 边界 | accept | 不足 | 400 -> 400 | 28.00 -> 28.00 | 4000.0000 | 5000.0000 | 0.7081 | 0.7026 | 0.7029 | score/action 边界：ProcessAlert 接收该窗口，不能作为正向下游主结果。 | 5 |
