# Experiment Protocols

## Main Scope

ProcessAlert is evaluated as an ingestion audit layer, not as a new OOD
detector. The upstream scorer supplies sample-level abnormality evidence; the
audit layer converts that evidence plus source/batch metadata into an ingestion
action.

## Fixed Operational Settings

- Seed: `3407`.
- Lake seed: `0` where lake construction is used.
- Clean-tail level: `tau = 0.05`.
- Audit significance: `alpha = 0.01`.
- Synthetic provenance: 5 sources, 10 batches.
- Main score: corrected kNN, defined as squared distance to the k-th nearest
  L2-normalized clean-reference feature.
- k values: CIFAR-10 `50`, CIFAR-100 `300`, ImageNet-100 `1000`.

## Unified P0-P4 Protocol Grid

| Family | Levels | Contamination pattern | Target action |
| --- | --- | --- | --- |
| P0 | clean | all incoming samples are clean ID | Admit |
| P1 | 0.8%, 2%, 4% | polluted samples are uniformly scattered over sources and batches | Sample cleaning |
| P2 | 10%, 20%, 40% | source 3 carries contamination in each batch | Source strict review |
| P3 | 20%, 40%, 80% | source 4, batch 7 carries contamination | Batch delay |
| P4 | 5%, 10%, 20% | source 3 carries persistent contamination across history and future batches | Source strict review |

The CIFAR windows use 10,000 images. The ImageNet-100 extension uses 5,000
images. Source and batch fields are synthetic provenance attributes used for
controlled evaluation; they are not real suppliers, crawlers, websites, or
production channels.

## Statistical Tests

ProcessAlert uses two tests over admissible regions:

- Binomial clean-tail burden test: asks whether a region has more clean-tail
  events than expected under calibrated clean behavior.
- Hypergeometric concentration test: asks whether the observed tail events are
  disproportionately concentrated in a source or source-batch region.

A process action requires evidence from both burden and concentration gates.
The observable excess tail burden is not a true pollution-rate estimate.

## Downstream Evidence Boundary

The downstream study is a fixed-update use case, not a general model-recovery
guarantee. The main row uses CIFAR-100 as ID and TinyImageNet as the
contaminant under a bad-source 40% temporal protocol with a fixed 1000-step
update budget. It evaluates the training set produced by each ingestion policy.

The public command entry point is:

```bash
RUN_FIXED_UPDATE_TRAINING=1 \
DATA_ROOT=<DATA_ROOT> \
BASE_CHECKPOINT=<CHECKPOINT> \
./scripts/reproduce_downstream_closure.sh
```

This requires local data, a prepared CIFAR-100 base model, and an explicit
training opt-in. The default artifact workflow does not run this command.

Do not describe the current downstream evidence as multi-seed robustness,
production validation, or long-training recovery.
