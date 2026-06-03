# Fixed-Update Budget Note

This note uses the current paper-facing terminology:

- fixed-update downstream experiment;
- frozen-protocol confirmation;
- controlled downstream evidence.

The current `same_steps=1000` budget is a fixed compute budget, not a
ProcessAlert parameter and not a theoretically optimal number. It was selected
as the frozen comparison budget before using polluted-run outcomes for paper
evidence.

## Why 1000 Optimizer Steps

`same_steps=1000` makes every strategy start from the same CIFAR-100 base model
and receive the same number of optimizer updates. This avoids giving strategies
that admit more incoming data more optimization steps merely because their
training set is larger.

Frozen setting:

```text
ID dataset: CIFAR-100
base model: ResNet-34, 100 epochs
base held-out accuracy: 0.7313
budget mode: same_steps
update steps: 1000
incremental lr: 0.0005
replay ratio: 1.0
seed: 3407
lake_seed: 0
```

The 1000-step budget was not adjusted after seeing polluted-run results. Future
longer budgets, if any, must be proposed first and pass clean-only calibration
before any polluted scenario is evaluated.

## Clean-Only Calibration Evidence

Clean-only calibration at the same budget supports using this fixed-update
setting as stable controlled downstream evidence:

| strategy | accuracy | NLL | ECE |
| --- | ---: | ---: | ---: |
| BaseOnly | 0.7181 | 1.1908 | 0.0962 |
| CleanOracle | 0.7264 | 1.1156 | 0.0993 |
| AcceptAll | 0.7266 | 1.1163 | 0.0977 |
| ProcessAlert | 0.7267 | 1.1074 | 0.0955 |

In the clean-only row, ProcessAlert has no polluted samples to govern and its
action is direct accept. The row is used only to confirm that the fixed update
budget itself is not unstable under clean incoming data.
