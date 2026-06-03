# Data Download And Split Notes

This artifact does not include image data, model checkpoints, raw score tables,
or long-run records. Store local datasets outside the repository under
`<DATA_ROOT>`.

## ID Datasets

| ID dataset | Backbone in paper | Split semantics |
| --- | --- | --- |
| CIFAR-10 | ResNet-18 | 45,000 train-clean, 5,000 clean calibration, official test for clean incoming/eval pools |
| CIFAR-100 | ResNet-34 | 45,000 train-clean, 5,000 clean calibration, official test for clean incoming/eval pools |
| ImageNet-100 | ResNet-50 | local ImageNet-100 train split with 50 calibration images per class; local validation split for evaluation |

The public split manifests are under `experiments/splits/`. They contain
indices and split metadata, not image files.

## OOD Pools

The controlled visual-lake experiments use OpenOOD-style pairings where
available:

| ID dataset | Near OOD | Far OOD |
| --- | --- | --- |
| CIFAR-10 | CIFAR-100, TinyImageNet | MNIST, SVHN, Textures, Places365 |
| CIFAR-100 | CIFAR-10, TinyImageNet | MNIST, SVHN, Textures, Places365 |
| ImageNet-100 extension | SSB-hard, NINCO | iNaturalist, Textures, OpenImage-O |

For standard sample-level sanity checks, use the protocol-defined test/eval
split. For controlled-lake contamination, use train or dedicated contamination
splits when available; if only an eval split is available, record that status in
the run manifest and avoid calling the result a complete OpenOOD benchmark.

## Directory Placeholders

- `<DATA_ROOT>`: local dataset storage.
- `<RUN_ROOT>`: local long-run output storage for checkpoints, raw records, and
  score caches.
- `<OUTPUT_DIR>`: selected report output path.

Do not commit generated datasets, raw score caches, model weights, or long logs
to this repository.

