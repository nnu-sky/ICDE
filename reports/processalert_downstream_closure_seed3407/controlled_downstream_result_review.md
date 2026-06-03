# Controlled Downstream Evidence Review

This is a read-only review of whether the current downstream evidence package can
be used as controlled downstream evidence for the ProcessAlert paper.

## Requirement Check

| requirement | status | evidence |
| --- | --- | --- |
| 严格数据划分无重叠 | pass | tables/split_integrity.csv: 10/10 pairwise overlaps are 0 |
| 使用强基础模型 | pass | ResNet-34 100 epochs, held-out accuracy 0.7313 |
| ProcessAlert 决策不使用污染标签 | pass | processalert_label_leakage_audit.md and verifier static checks separate action selection from simulated review labels |
| 动作到训练集合转换正确 | pass | action_to_training_set.csv is checked by the downstream verifier |
| 成本公式正确 | pass | verifier recomputes image/batch/source/clean-delay/pollution-acceptance cost components |
| 使用 held-out 测试集 | pass | strict v3 split uses CIFAR-100 train partitions for base/calibration/incoming/replay and official test for heldout_eval |
| 1000 步预算固定 | pass | downstream_evidence_manifest.json primary_budget.same_steps=1000 |
| 没有根据污染结果调步数或学习率 | pass | temporal_setting_selection_audit.md records clean-first budget selection and no polluted-result retuning |

Verifier status:

```text
status: focused_confirmed_controlled_evidence
checks: 108 / 108
goal_status: active
fixed main candidate: CIFAR-100 + TinyImageNet source-fixed
```

## Conclusion

当前 CIFAR-100 + TinyImageNet bad source 40% 主行可以作为论文的受控下游实验结果；它仍然不是通用模型恢复保证。CIFAR-10 完整协议、random scatter、20% bad source、bad batch、DTD 和 Places365 行应作为支撑或边界，而不是全部并列为主结果。

Allowed paper-facing wording:

```text
Under a fixed 1000-step update budget in a controlled CIFAR-100/TinyImageNet
bad-source setting, ProcessAlert turns existing anomaly scores and synthetic
source/batch metadata into a source-strict access action, blocks future accepted
pollution, reduces accepted abnormal burden, and approaches the clean-admission
upper bound at much lower cost than FullReview.
```

Forbidden wording:

```text
Do not claim universal model recovery, multi-seed robustness, production-lake
validation, complete OOD benchmark coverage, pollution-rate estimation, or that
all OOD contaminants harm training.
```
