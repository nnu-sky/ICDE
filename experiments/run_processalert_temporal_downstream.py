#!/usr/bin/env python
"""Run temporal downstream prechecks for ProcessAlert ingestion actions.

This runner is for gated prechecks, not formal long training. It separates
historical evidence from future governance, converts future ingestion actions
into training sets, and reports gate decisions before any setting can be
treated as a downstream model-impact candidate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import binom, hypergeom
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, models, transforms

from src.knn_scorer import kth_neighbor_distance, make_knn_index
from src.ood_scores import (
    CIFAR10_MEAN,
    CIFAR10_STD,
    eval_transform as cifar10_eval_transform,
    load_checkpoint as load_model_checkpoint,
    make_cifar_resnet18,
    train_transform as cifar10_train_transform,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_ROOT = Path("<RUN_ROOT>")
DEFAULT_CIFAR_ROOT = Path("<DATA_ROOT>/cifarpy")
DEFAULT_DATA_ROOT = Path("<DATA_ROOT>/patt_shared/data")
DEFAULT_IMAGENET100_ROOT = Path("<DATA_ROOT>/imagenet100/CLS-LOC/Data")
DEFAULT_REPORT_ROOT = PROJECT_ROOT / "reports"
DEFAULT_CIFAR10_IMGLIST_ROOT = DEFAULT_DATA_ROOT / "imglist" / "benchmark_cifar10"
DEFAULT_CIFAR100_IMGLIST_ROOT = DEFAULT_DATA_ROOT / "imglist" / "benchmark_cifar100"
DEFAULT_CIFAR10_SPLIT = PROJECT_ROOT / "experiments" / "splits" / "cifar10_seed3407_train45000_cal5000.json"
DEFAULT_CIFAR100_SPLIT = PROJECT_ROOT / "experiments" / "splits" / "cifar100_seed3407_train45000_cal5000.json"
DEFAULT_IMAGENET100_SPLIT = PROJECT_ROOT / "experiments" / "splits" / "imagenet100_seed3407_train_cal5000.json"
DEFAULT_CIFAR10_CHECKPOINT = DEFAULT_RUN_ROOT / "checkpoints" / "clean_ce_resnet18_cifar10_seed3407_50ep.pt"
DEFAULT_CIFAR100_CHECKPOINT = (
    DEFAULT_RUN_ROOT / "cifar100_id" / "checkpoints" / "clean_ce_resnet34_cifar100_seed3407_50ep.pt"
)
DEFAULT_IMAGENET100_CHECKPOINT = (
    DEFAULT_RUN_ROOT / "imagenet100_processalert" / "checkpoints" / "resnet50_partial_imagenet100_seed3407_20ep.pt"
)

CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPEG", ".JPG", ".PNG"}

ID_CONFIGS = {
    "cifar10": {
        "display_name": "CIFAR-10",
        "num_classes": 10,
        "knn_k": 50,
        "base_threshold": 0.92,
        "split_path": DEFAULT_CIFAR10_SPLIT,
        "checkpoint": DEFAULT_CIFAR10_CHECKPOINT,
        "imglist_root": DEFAULT_CIFAR10_IMGLIST_ROOT,
        "ood_pools": ["cifar100", "tinyimagenet", "places365", "dtd", "svhn"],
        "report_dir": DEFAULT_REPORT_ROOT / "processalert_temporal_downstream_cifar10_seed3407",
    },
    "cifar100": {
        "display_name": "CIFAR-100",
        "num_classes": 100,
        "knn_k": 300,
        "base_threshold": 0.70,
        "split_path": DEFAULT_CIFAR100_SPLIT,
        "checkpoint": DEFAULT_CIFAR100_CHECKPOINT,
        "imglist_root": DEFAULT_CIFAR100_IMGLIST_ROOT,
        "ood_pools": ["cifar10", "tinyimagenet", "places365", "dtd"],
        "report_dir": DEFAULT_REPORT_ROOT / "processalert_temporal_downstream_cifar100_seed3407",
    },
    "imagenet100": {
        "display_name": "ImageNet-100",
        "num_classes": 100,
        "knn_k": 1000,
        "base_threshold": 0.88,
        "split_path": DEFAULT_IMAGENET100_SPLIT,
        "checkpoint": DEFAULT_IMAGENET100_CHECKPOINT,
        "imglist_root": None,
        "ood_pools": ["ninco", "textures", "openimage_o"],
        "report_dir": DEFAULT_REPORT_ROOT / "processalert_temporal_downstream_imagenet100_seed3407",
    },
}

OOD_PROTOCOL = {
    "cifar10": {"display_name": "CIFAR-10", "imglist": "test_cifar10.txt", "requires_resize": False},
    "cifar100": {"display_name": "CIFAR-100", "imglist": "test_cifar100.txt", "requires_resize": False},
    "tinyimagenet": {"display_name": "TinyImageNet", "imglist": "test_tin.txt", "requires_resize": True},
    "places365": {"display_name": "Places365", "imglist": "test_places365.txt", "requires_resize": True},
    "dtd": {"display_name": "Textures/DTD", "imglist": "test_texture.txt", "requires_resize": True},
    "svhn": {"display_name": "SVHN", "imglist": "test_svhn.txt", "requires_resize": False},
    "ssb_hard": {
        "display_name": "SSB-hard",
        "root": "<DATA_ROOT>/patt_shared/data/NINCO/NINCO_popular_datasets_subsamples/SSB_hard",
        "requires_resize": False,
    },
    "ninco": {
        "display_name": "NINCO",
        "root": "<DATA_ROOT>/patt_shared/data/NINCO/NINCO_OOD_classes",
        "requires_resize": False,
    },
    "inat": {
        "display_name": "iNaturalist",
        "root": "<DATA_ROOT>/imagenet_ood_mos/iNaturalist/images",
        "requires_resize": False,
    },
    "textures": {
        "display_name": "Textures/DTD",
        "root": "<DATA_ROOT>/patt_shared/data/dtd/images",
        "requires_resize": False,
    },
    "openimage_o": {
        "display_name": "OpenImage-O",
        "root": "<DATA_ROOT>/patt_shared/data/NINCO/NINCO_popular_datasets_subsamples/OpenImage_O",
        "requires_resize": False,
    },
}

PROTOCOLS = [
    "clean_only",
    "future_scatter_matched",
    "source_40pct_temporal",
    "source_20pct_boundary",
    "batch_multi_80pct_temporal",
    "batch_quad_80pct_temporal",
    "p4_source_10pct_temporal",
    "p4_source_5pct_boundary",
]
STRATEGIES = ["BaseOnly", "CleanOracle", "AcceptAll", "GlobalTopB", "ProcessAlert", "FullReview"]
BUDGET_MODES = ["same_steps", "same_future_epochs"]
COSTS = {"c_img": 1.0, "c_batch": 20.0, "c_source": 50.0, "c_clean": 0.1, "c_bad": 10.0}


class ImageListDataset(Dataset):
    def __init__(self, *, data_root: Path, imglist_path: Path, transform: transforms.Compose) -> None:
        if not imglist_path.exists():
            raise FileNotFoundError(f"imglist does not exist: {imglist_path}")
        self.items: list[tuple[Path, int]] = []
        self.transform = transform
        with imglist_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                parts = stripped.split()
                path = data_root / parts[0]
                label = int(parts[1]) if len(parts) > 1 else -1
                if not path.exists():
                    raise FileNotFoundError(f"Image listed in {imglist_path} does not exist: {path}")
                self.items.append((path, label))
        if not self.items:
            raise ValueError(f"Empty imglist: {imglist_path}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        path, label = self.items[index]
        image = Image.open(path).convert("RGB")
        return self.transform(image), label, index


class RecursiveImageDataset(Dataset):
    def __init__(self, root: Path, transform: transforms.Compose, *, max_samples: int | None = None) -> None:
        if not root.exists():
            raise FileNotFoundError(f"OOD root does not exist: {root}")
        files = sorted(path for path in root.rglob("*") if path.is_file() and path.suffix in IMG_EXTENSIONS)
        if max_samples is not None:
            files = files[:max_samples]
        if not files:
            raise ValueError(f"No image files found under {root}")
        self.files = files
        self.transform = transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        image = Image.open(self.files[index]).convert("RGB")
        return self.transform(image), -1, int(index)


class IncomingWindowDataset(Dataset):
    def __init__(self, window: pd.DataFrame, id_data: dict[str, Any], ood_dataset: Dataset, *, ood_key: str) -> None:
        self.window = window.reset_index(drop=True)
        self.id_data = id_data
        self.ood_dataset = ood_dataset
        self.ood_key = ood_key

    def __len__(self) -> int:
        return len(self.window)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        row = self.window.iloc[index]
        key = str(row["dataset_key"])
        sample_index = int(row["sample_index"])
        if key == "id_incoming":
            image, _ = self.id_data[f"{row['id_source']}_eval"][sample_index]
        elif key == self.ood_key:
            image, _, _ = self.ood_dataset[sample_index]
        else:
            raise ValueError(f"Unsupported dataset key: {key}")
        return image, int(row["assigned_label"]), int(row["window_index"])


class TemporalUpdateDataset(Dataset):
    def __init__(
        self,
        *,
        replay_indices: list[int],
        replay_source: str,
        incoming: pd.DataFrame,
        accepted_mask: np.ndarray,
        id_data: dict[str, Any],
        ood_dataset: Dataset,
        ood_key: str,
        replay_ratio: float,
    ) -> None:
        self.replay_indices = list(replay_indices)
        self.replay_source = replay_source
        self.incoming = incoming.loc[accepted_mask].reset_index(drop=True)
        self.id_data = id_data
        self.ood_dataset = ood_dataset
        self.ood_key = ood_key
        if len(self.incoming) > 0:
            self.replay_sample_count = int(round(len(self.incoming) * replay_ratio))
        else:
            self.replay_sample_count = len(self.replay_indices)
        if self.replay_sample_count > 0 and not self.replay_indices:
            raise ValueError("replay_ratio requested replay samples but replay_indices is empty")

    def __len__(self) -> int:
        return self.replay_sample_count + len(self.incoming)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        if index < self.replay_sample_count:
            sample_index = int(self.replay_indices[index % len(self.replay_indices)])
            image, _ = self.id_data[f"{self.replay_source}_aug"][sample_index]
            label = int(self.id_data[f"targets_{self.replay_source}"][sample_index])
            return image, label
        row = self.incoming.iloc[index - self.replay_sample_count]
        key = str(row["dataset_key"])
        sample_index = int(row["sample_index"])
        if key == "id_incoming":
            source = str(row["id_source"])
            image, _ = self.id_data[f"{source}_aug"][sample_index]
            label = int(self.id_data[f"targets_{source}"][sample_index])
            return image, label
        if key == self.ood_key:
            image, _, _ = self.ood_dataset[sample_index]
            return image, int(row["assigned_label"])
        raise ValueError(f"Unsupported incoming key: {key}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id-dataset", choices=sorted(ID_CONFIGS), required=True)
    parser.add_argument("--cifar-root", type=Path, default=DEFAULT_CIFAR_ROOT)
    parser.add_argument("--imagenet100-root", type=Path, default=DEFAULT_IMAGENET100_ROOT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--base-checkpoint", "--checkpoint", dest="base_checkpoint", type=Path)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--ood-pools", nargs="+")
    parser.add_argument("--protocols", choices=PROTOCOLS, nargs="+", default=["source_40pct_temporal"])
    parser.add_argument("--strategies", choices=STRATEGIES, nargs="+", default=STRATEGIES)
    parser.add_argument("--budget-modes", choices=BUDGET_MODES, nargs="+", default=["same_steps"])
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--lake-seed", type=int, default=0)
    parser.add_argument("--source-count", type=int, default=5)
    parser.add_argument("--batch-count", type=int, default=10)
    parser.add_argument("--cell-size", type=int, default=100)
    parser.add_argument("--incoming-clean-size", type=int, default=5000)
    parser.add_argument("--heldout-id-eval-size", type=int, default=5000)
    parser.add_argument("--replay-size", type=int, default=5000)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--sample-budget", type=int, default=100)
    parser.add_argument("--audit-budget", type=int, default=20)
    parser.add_argument("--max-quarantine-batches", type=int, default=3)
    parser.add_argument(
        "--contaminant-label-policy",
        choices=["random", "source_fixed", "cell_fixed", "pool_fixed"],
        default="random",
        help=(
            "Training-label assignment for contaminated incoming samples. "
            "random preserves the original smoke setting; fixed policies model systematic ingestion-label errors."
        ),
    )
    parser.add_argument("--replay-ratio", type=float, default=1.0)
    parser.add_argument("--future-epochs", type=int, default=5)
    parser.add_argument("--update-steps", type=int, default=0)
    parser.add_argument("--incremental-lr", type=float, default=0.002)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--ood-eval-limit", type=int, default=1000)
    parser.add_argument("--knn-batch-size", type=int, default=4096)
    parser.add_argument("--clean-stability-only", action="store_true")
    parser.add_argument("--action-gates-only", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def stable_seed(seed: int, *parts: object) -> int:
    text = "::".join([str(seed), *[str(part) for part in parts]])
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def frame_to_markdown(frame: pd.DataFrame, max_rows: int | None = None) -> str:
    shown = frame if max_rows is None else frame.head(max_rows)
    if shown.empty:
        return "_No rows._"
    fields = list(shown.columns)
    lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join("---" for _ in fields) + " |"]
    for _, row in shown.iterrows():
        values = []
        for field in fields:
            value = row[field]
            if pd.isna(value):
                values.append("")
            elif isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def cifar100_train_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ]
    )


def cifar100_eval_transform() -> transforms.Compose:
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD)])


def resize_transform(mean: tuple[float, float, float], std: tuple[float, float, float]) -> transforms.Compose:
    return transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor(), transforms.Normalize(mean, std)])


def imagenet_train_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def imagenet_eval_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def make_cifar_resnet34(num_classes: int = 100) -> nn.Module:
    model = models.resnet34(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def make_imagenet_resnet50(num_classes: int = 100) -> nn.Module:
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def make_id_model(id_dataset: str) -> nn.Module:
    if id_dataset == "cifar10":
        return make_cifar_resnet18(num_classes=10)
    if id_dataset == "cifar100":
        return make_cifar_resnet34(num_classes=100)
    if id_dataset == "imagenet100":
        return make_imagenet_resnet50(num_classes=100)
    raise ValueError(f"Unsupported ID dataset: {id_dataset}")


def forward_logits_features(model: nn.Module, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = model.conv1(images)
    x = model.bn1(x)
    x = model.relu(x)
    x = model.maxpool(x)
    x = model.layer1(x)
    x = model.layer2(x)
    x = model.layer3(x)
    x = model.layer4(x)
    x = model.avgpool(x)
    features = torch.flatten(x, 1)
    logits = model.fc(features)
    return logits, features


def extract_logits_features(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, np.ndarray]:
    model.eval()
    logits_list: list[np.ndarray] = []
    features_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    ids_list: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            images = batch[0].to(device, non_blocking=True)
            labels = batch[1]
            row_ids = batch[2] if len(batch) > 2 else None
            logits, features = forward_logits_features(model, images)
            logits_list.append(logits.cpu().numpy())
            features_list.append(features.cpu().numpy())
            labels_list.append(labels.numpy())
            if row_ids is not None:
                ids_list.append(row_ids.numpy())
    out = {
        "logits": np.concatenate(logits_list, axis=0),
        "features": np.concatenate(features_list, axis=0),
        "labels": np.concatenate(labels_list, axis=0),
    }
    if ids_list:
        out["row_ids"] = np.concatenate(ids_list, axis=0)
    return out


def load_id_data(args: argparse.Namespace) -> dict[str, Any]:
    if args.id_dataset == "cifar10":
        train_aug = datasets.CIFAR10(root=str(args.cifar_root), train=True, download=False, transform=cifar10_train_transform())
        train_eval = datasets.CIFAR10(root=str(args.cifar_root), train=True, download=False, transform=cifar10_eval_transform())
        test_aug = datasets.CIFAR10(root=str(args.cifar_root), train=False, download=False, transform=cifar10_train_transform())
        test_eval = datasets.CIFAR10(root=str(args.cifar_root), train=False, download=False, transform=cifar10_eval_transform())
        return {
            "train_aug": train_aug,
            "train_eval": train_eval,
            "test_aug": test_aug,
            "test_eval": test_eval,
            "targets_train": list(train_eval.targets),
            "targets_test": list(test_eval.targets),
            "eval_transform": cifar10_eval_transform(),
            "resize_eval_transform": resize_transform(CIFAR10_MEAN, CIFAR10_STD),
        }
    if args.id_dataset == "cifar100":
        train_aug = datasets.CIFAR100(root=str(args.cifar_root), train=True, download=False, transform=cifar100_train_transform())
        train_eval = datasets.CIFAR100(root=str(args.cifar_root), train=True, download=False, transform=cifar100_eval_transform())
        test_aug = datasets.CIFAR100(root=str(args.cifar_root), train=False, download=False, transform=cifar100_train_transform())
        test_eval = datasets.CIFAR100(root=str(args.cifar_root), train=False, download=False, transform=cifar100_eval_transform())
        return {
            "train_aug": train_aug,
            "train_eval": train_eval,
            "test_aug": test_aug,
            "test_eval": test_eval,
            "targets_train": list(train_eval.targets),
            "targets_test": list(test_eval.targets),
            "eval_transform": cifar100_eval_transform(),
            "resize_eval_transform": resize_transform(CIFAR100_MEAN, CIFAR100_STD),
        }
    if args.id_dataset == "imagenet100":
        train_root = args.imagenet100_root / "train"
        val_root = args.imagenet100_root / "val"
        train_aug = datasets.ImageFolder(str(train_root), transform=imagenet_train_transform())
        train_eval = datasets.ImageFolder(str(train_root), transform=imagenet_eval_transform())
        test_aug = datasets.ImageFolder(str(val_root), transform=imagenet_train_transform())
        test_eval = datasets.ImageFolder(str(val_root), transform=imagenet_eval_transform())
        if train_eval.class_to_idx != test_eval.class_to_idx:
            raise ValueError("ImageNet-100 train and val class_to_idx mappings differ")
        return {
            "train_aug": train_aug,
            "train_eval": train_eval,
            "test_aug": test_aug,
            "test_eval": test_eval,
            "targets_train": list(train_eval.targets),
            "targets_test": list(test_eval.targets),
            "eval_transform": imagenet_eval_transform(),
            "resize_eval_transform": imagenet_eval_transform(),
        }
    raise ValueError(f"Unsupported ID dataset: {args.id_dataset}")


def load_ood_dataset(pool: str, args: argparse.Namespace, id_data: dict[str, Any]) -> tuple[Dataset, str]:
    config = ID_CONFIGS[args.id_dataset]
    meta = OOD_PROTOCOL[pool]
    transform = id_data["resize_eval_transform"] if meta["requires_resize"] else id_data["eval_transform"]
    if "root" in meta:
        root = Path(meta["root"])
        dataset = RecursiveImageDataset(root, transform)
        return dataset, str(root)
    imglist_path = Path(config["imglist_root"]) / meta["imglist"]
    dataset = ImageListDataset(data_root=args.data_root, imglist_path=imglist_path, transform=transform)
    return dataset, str(imglist_path)


def load_base_split(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def default_temporal_split(args: argparse.Namespace, id_data: dict[str, Any]) -> dict[str, Any]:
    base = load_base_split(Path(ID_CONFIGS[args.id_dataset]["split_path"]))
    train_indices = list(map(int, base["train_indices"]))
    cal_indices = list(map(int, base["calibration_indices"]))
    test_size = len(id_data["targets_test"])
    needed = args.source_count * args.batch_count * args.cell_size
    incoming_size = max(args.incoming_clean_size, needed)
    if incoming_size + args.heldout_id_eval_size > test_size:
        raise ValueError("incoming clean plus heldout eval exceeds official test split")
    rng = np.random.default_rng(stable_seed(args.seed, "temporal_default_test_split", args.id_dataset))
    perm = rng.permutation(test_size).astype(int).tolist()
    return {
        "id_dataset": args.id_dataset,
        "seed": args.seed,
        "split_status": "legacy_precheck_test_incoming",
        "paper_model_evidence_ok": False,
        "base_train_indices": train_indices,
        "calibration_indices": cal_indices,
        "incoming_clean_indices": sorted(perm[:incoming_size]),
        "incoming_clean_source": "test",
        "heldout_eval_indices": sorted(perm[incoming_size : incoming_size + args.heldout_id_eval_size]),
        "heldout_eval_source": "test",
        "replay_indices": train_indices[: min(args.replay_size, len(train_indices))],
        "replay_source": "train",
        "official_eval_split": "test",
        "notes": "Default temporal precheck split uses official test for disjoint incoming/eval; not paper-facing model evidence.",
    }


def load_temporal_split(args: argparse.Namespace, id_data: dict[str, Any]) -> dict[str, Any]:
    if args.split_manifest:
        split = json.loads(args.split_manifest.read_text(encoding="utf-8"))
        required = [
            "id_dataset",
            "base_train_indices",
            "calibration_indices",
            "incoming_clean_indices",
            "replay_indices",
            "heldout_eval_indices",
            "official_eval_split",
        ]
        missing = [key for key in required if key not in split]
        if missing:
            raise ValueError(f"Split manifest missing required fields: {missing}")
        if split["id_dataset"] != args.id_dataset:
            raise ValueError(f"Split manifest id_dataset={split['id_dataset']} does not match --id-dataset={args.id_dataset}")
    else:
        split = default_temporal_split(args, id_data)
    split.setdefault("incoming_clean_source", "train")
    split.setdefault("heldout_eval_source", "test")
    split.setdefault("replay_source", "train")
    split.setdefault("split_status", "provided")
    split.setdefault("paper_model_evidence_ok", False)
    for key in ["base_train_indices", "calibration_indices", "incoming_clean_indices", "replay_indices", "heldout_eval_indices"]:
        split[key] = list(map(int, split[key]))
    return split


def split_integrity(split: dict[str, Any]) -> pd.DataFrame:
    legacy_replay = split.get("split_status") == "legacy_precheck_test_incoming"
    groups = [
        ("base_train", split["base_train_indices"], "train"),
        ("calibration", split["calibration_indices"], "train"),
        ("incoming_clean", split["incoming_clean_indices"], split["incoming_clean_source"]),
        ("replay", split["replay_indices"], split["replay_source"]),
        ("heldout_eval", split["heldout_eval_indices"], split["heldout_eval_source"]),
    ]
    rows = []
    for i, (left_name, left_values, left_source) in enumerate(groups):
        for right_name, right_values, right_source in groups[i + 1 :]:
            if left_source == right_source:
                overlap = len(set(left_values) & set(right_values))
            else:
                overlap = 0
            allowed_overlap = legacy_replay and {left_name, right_name} == {"base_train", "replay"}
            rows.append(
                {
                    "left": left_name,
                    "right": right_name,
                    "left_source": left_source,
                    "right_source": right_source,
                    "overlap": overlap,
                    "allowed_overlap": allowed_overlap,
                    "strict_pairwise_required": not allowed_overlap,
                    "pass": overlap == 0 or allowed_overlap,
                }
            )
    return pd.DataFrame(rows)


def protocol_rate(protocol: str, source_idx: int, batch_idx: int) -> float:
    if protocol in {"clean_only", "future_scatter_matched"}:
        return 0.0
    if protocol == "source_40pct_temporal":
        return 0.40 if source_idx == 3 else 0.0
    if protocol == "source_20pct_boundary":
        return 0.20 if source_idx == 3 else 0.0
    if protocol == "batch_multi_80pct_temporal":
        return 0.80 if (source_idx, batch_idx) in {(4, 7), (4, 8)} else 0.0
    if protocol == "batch_quad_80pct_temporal":
        return 0.80 if source_idx == 4 and batch_idx in {6, 7, 8, 9} else 0.0
    if protocol == "p4_source_10pct_temporal":
        return 0.10 if source_idx == 3 else 0.0
    if protocol == "p4_source_5pct_boundary":
        return 0.05 if source_idx == 3 else 0.0
    raise ValueError(f"Unsupported protocol: {protocol}")


def expected_action(protocol: str) -> str:
    if protocol == "clean_only":
        return "accept"
    if protocol == "future_scatter_matched":
        return "sample_cleaning"
    if protocol in {"source_40pct_temporal", "source_20pct_boundary", "p4_source_10pct_temporal", "p4_source_5pct_boundary"}:
        return "source_strict"
    if protocol in {"batch_multi_80pct_temporal", "batch_quad_80pct_temporal"}:
        return "batch_quarantine"
    raise ValueError(f"Unsupported protocol: {protocol}")


def contaminant_training_label(
    *,
    policy: str,
    rng: np.random.Generator,
    num_classes: int,
    seed: int,
    lake_seed: int,
    id_dataset: str,
    pool: str,
    protocol: str,
    source_idx: int,
    batch_idx: int,
) -> int:
    if policy == "random":
        return int(rng.integers(0, num_classes))
    if policy == "source_fixed":
        return stable_seed(seed, lake_seed, id_dataset, pool, protocol, policy, source_idx) % num_classes
    if policy == "cell_fixed":
        return stable_seed(seed, lake_seed, id_dataset, pool, protocol, policy, source_idx, batch_idx) % num_classes
    if policy == "pool_fixed":
        return stable_seed(seed, lake_seed, id_dataset, pool, protocol, policy) % num_classes
    raise ValueError(f"Unsupported contaminant label policy: {policy}")


def build_incoming_window(
    *,
    protocol: str,
    pool: str,
    split: dict[str, Any],
    id_data: dict[str, Any],
    ood_size: int,
    args: argparse.Namespace,
) -> pd.DataFrame:
    rng = np.random.default_rng(stable_seed(args.seed, args.lake_seed, args.id_dataset, pool, protocol))
    total = args.source_count * args.batch_count * args.cell_size
    incoming_indices = np.asarray(split["incoming_clean_indices"], dtype=np.int64)
    if len(incoming_indices) < total:
        raise ValueError(f"incoming clean split has {len(incoming_indices)} images but window needs up to {total}")
    clean_perm = rng.permutation(incoming_indices)[:total]
    ood_perm = rng.permutation(ood_size)
    incoming_source = split["incoming_clean_source"]
    targets = id_data[f"targets_{incoming_source}"]

    future_indices = [
        idx
        for idx in range(total)
        if ((idx // args.cell_size) % args.batch_count) + 1 > 5
    ]
    scatter_positions: set[int] = set()
    if protocol == "future_scatter_matched":
        scatter_count = min(len(future_indices), int(round(args.cell_size * 5 * 0.40)))
        scatter_positions = set(rng.choice(future_indices, size=scatter_count, replace=False).astype(int).tolist())

    clean_cursor = 0
    ood_cursor = 0
    rows = []
    window_index = 0
    for source_idx in range(1, args.source_count + 1):
        for batch_idx in range(1, args.batch_count + 1):
            rate = protocol_rate(protocol, source_idx, batch_idx)
            count = int(round(args.cell_size * rate))
            contaminated_positions = set(rng.choice(args.cell_size, size=count, replace=False).astype(int).tolist())
            for within_cell in range(args.cell_size):
                is_history = batch_idx <= 5
                contaminated = (within_cell in contaminated_positions) or (window_index in scatter_positions)
                if contaminated:
                    sample_index = int(ood_perm[ood_cursor])
                    ood_cursor += 1
                    assigned_label = contaminant_training_label(
                        policy=args.contaminant_label_policy,
                        rng=rng,
                        num_classes=ID_CONFIGS[args.id_dataset]["num_classes"],
                        seed=args.seed,
                        lake_seed=args.lake_seed,
                        id_dataset=args.id_dataset,
                        pool=pool,
                        protocol=protocol,
                        source_idx=source_idx,
                        batch_idx=batch_idx,
                    )
                    dataset_key = pool
                    id_source = "ood"
                else:
                    sample_index = int(clean_perm[clean_cursor])
                    clean_cursor += 1
                    assigned_label = int(targets[sample_index])
                    dataset_key = "id_incoming"
                    id_source = incoming_source
                rows.append(
                    {
                        "window_index": window_index,
                        "source_idx": source_idx,
                        "batch_idx": batch_idx,
                        "source_id": f"source_{source_idx}",
                        "batch_id": f"batch_{batch_idx}",
                        "cell_id": f"source_{source_idx}_batch_{batch_idx}",
                        "within_cell": within_cell,
                        "time_phase": "history" if is_history else "future",
                        "window_role": "history_evidence" if is_history else "future_governance",
                        "is_history": bool(is_history),
                        "is_future": bool(not is_history),
                        "dataset_key": dataset_key,
                        "id_source": id_source,
                        "sample_index": sample_index,
                        "assigned_label": assigned_label,
                        "contaminant_label_policy": args.contaminant_label_policy if contaminated else "id_ground_truth",
                        "is_contaminated": bool(contaminated),
                        "protocol": protocol,
                        "ood_pool": pool,
                    }
                )
                window_index += 1
    return pd.DataFrame(rows)


def score_window(
    *,
    model: nn.Module,
    window: pd.DataFrame,
    split: dict[str, Any],
    id_data: dict[str, Any],
    ood_dataset: Dataset,
    ood_key: str,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    loader_kwargs = {
        "batch_size": args.eval_batch_size,
        "shuffle": False,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }
    reference_loader = DataLoader(Subset(id_data["train_eval"], split["base_train_indices"]), **loader_kwargs)
    cal_loader = DataLoader(Subset(id_data["train_eval"], split["calibration_indices"]), **loader_kwargs)
    incoming_loader = DataLoader(IncomingWindowDataset(window, id_data, ood_dataset, ood_key=ood_key), **loader_kwargs)
    reference = extract_logits_features(model, reference_loader, device)
    cal = extract_logits_features(model, cal_loader, device)
    incoming = extract_logits_features(model, incoming_loader, device)
    knn_k = ID_CONFIGS[args.id_dataset]["knn_k"]
    index = make_knn_index(reference["features"], k=knn_k, device=args.device, batch_size=args.knn_batch_size)
    cal_scores = kth_neighbor_distance(index, cal["features"])
    incoming_scores = kth_neighbor_distance(index, incoming["features"])
    out = window.copy()
    out["score"] = incoming_scores
    threshold = float(np.quantile(cal_scores, 1.0 - args.tau))
    out["is_tail"] = out["score"] >= threshold
    return out, {
        "knn_k": knn_k,
        "tail_threshold": threshold,
        "reference_size": len(reference["features"]),
        "calibration_size": len(cal_scores),
        "knn_score": "kth_neighbor_squared_l2_on_l2_normalized_features",
    }


def future_region_stats(window: pd.DataFrame, *, tau: float, alpha: float) -> pd.DataFrame:
    future = window[window["is_future"]]
    total_n = len(future)
    total_tail = int(future["is_tail"].sum())
    grouped = (
        future.groupby(["source_idx", "batch_idx", "source_id", "cell_id"], sort=True)
        .agg(n=("window_index", "size"), tail_count=("is_tail", "sum"), mean_score=("score", "mean"))
        .reset_index()
    )
    region_count = len(grouped)
    binom_p = []
    hyper_p = []
    for _, row in grouped.iterrows():
        count = int(row["tail_count"])
        n = int(row["n"])
        binom_p.append(float(binom.sf(count - 1, n, tau)) if count > 0 else 1.0)
        hyper_p.append(float(hypergeom.sf(count - 1, total_n, n, total_tail)) if count > 0 and total_tail > 0 else 1.0)
    grouped["tail_fraction"] = grouped["tail_count"] / grouped["n"]
    grouped["binom_p_corrected"] = np.minimum(1.0, np.asarray(binom_p) * max(region_count, 1))
    grouped["hypergeom_p_corrected"] = np.minimum(1.0, np.asarray(hyper_p) * max(region_count, 1))
    grouped["processalert_cell_pass"] = (grouped["binom_p_corrected"] <= alpha) & (
        grouped["hypergeom_p_corrected"] <= alpha
    )
    return grouped


def source_history_stats(window: pd.DataFrame, *, tau: float, alpha: float) -> pd.DataFrame:
    history = window[window["is_history"]]
    total_n = len(history)
    total_tail = int(history["is_tail"].sum())
    grouped = history.groupby(["source_idx", "source_id"], sort=True).agg(
        n=("window_index", "size"), tail_count=("is_tail", "sum")
    ).reset_index()
    source_count = len(grouped)
    binom_p = []
    hyper_p = []
    for _, row in grouped.iterrows():
        count = int(row["tail_count"])
        n = int(row["n"])
        binom_p.append(float(binom.sf(count - 1, n, tau)) if count > 0 else 1.0)
        hyper_p.append(float(hypergeom.sf(count - 1, total_n, n, total_tail)) if count > 0 and total_tail > 0 else 1.0)
    grouped["binom_p_corrected"] = np.minimum(1.0, np.asarray(binom_p) * max(source_count, 1))
    grouped["hypergeom_p_corrected"] = np.minimum(1.0, np.asarray(hyper_p) * max(source_count, 1))
    grouped["source_strict_pass"] = (grouped["binom_p_corrected"] <= alpha) & (
        grouped["hypergeom_p_corrected"] <= alpha
    )
    return grouped


def processalert_action(
    window: pd.DataFrame,
    regions: pd.DataFrame,
    history: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[str, list[str], list[str]]:
    strict = history[history["source_strict_pass"]].sort_values(["binom_p_corrected", "source_id"])
    if not strict.empty:
        return "source_strict", [], [str(value) for value in strict["source_id"].tolist()]
    cells = regions[regions["processalert_cell_pass"]].sort_values(
        ["binom_p_corrected", "hypergeom_p_corrected", "cell_id"]
    )
    if not cells.empty:
        return "batch_quarantine", [str(value) for value in cells["cell_id"].head(args.max_quarantine_batches)], []
    future = window[window["is_future"]]
    tail = int(future["is_tail"].sum())
    global_p = float(binom.sf(tail - 1, len(future), args.tau)) if tail > 0 else 1.0
    if global_p <= args.alpha:
        return "sample_cleaning", [], []
    return "accept", [], []


def execute_action(
    window: pd.DataFrame,
    *,
    strategy: str,
    action: str,
    selected_cells: list[str],
    selected_sources: list[str],
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, Any]]:
    accepted = np.zeros(len(window), dtype=bool)
    future_idx = window.index[window["is_future"]].to_numpy(dtype=int)
    accepted[future_idx] = True
    checked: set[int] = set()
    checked_polluted: set[int] = set()
    quarantined_batches = 0
    strict_sources = 0
    if action == "BaseOnly":
        accepted[future_idx] = False
    elif action in {"CleanOracle", "FullReview"}:
        future = window[window["is_future"]]
        if action == "FullReview":
            checked.update(future.index.astype(int).tolist())
            checked_polluted.update(future.index[future["is_contaminated"]].astype(int).tolist())
        accepted[future_idx] = ~future["is_contaminated"].to_numpy(dtype=bool)
    elif action in {"accept", "AcceptAll"}:
        pass
    elif action == "sample_cleaning":
        future = window[window["is_future"]]
        selected = future.sort_values(["score", "window_index"], ascending=[False, True]).head(args.sample_budget)
        checked.update(selected.index.astype(int).tolist())
        polluted = selected.index[selected["is_contaminated"]].astype(int).tolist()
        checked_polluted.update(polluted)
        accepted[polluted] = False
    elif action == "batch_quarantine":
        for cell_id in selected_cells:
            rows = window[(window["is_future"]) & (window["cell_id"] == cell_id)]
            inspected = rows.sort_values(["score", "window_index"], ascending=[False, True]).head(args.audit_budget)
            checked.update(inspected.index.astype(int).tolist())
            polluted = inspected.index[inspected["is_contaminated"]].astype(int).tolist()
            checked_polluted.update(polluted)
            if polluted:
                quarantined_batches += 1
                accepted[rows.index.to_numpy(dtype=int)] = False
    elif action == "source_strict":
        strict_sources = len(selected_sources)
        for source_id in selected_sources:
            future = window[(window["is_future"]) & (window["source_id"] == source_id)]
            for _, batch in future.groupby("batch_idx", sort=True):
                inspected = batch.sort_values(["score", "window_index"], ascending=[False, True]).head(args.audit_budget)
                checked.update(inspected.index.astype(int).tolist())
                polluted = inspected.index[inspected["is_contaminated"]].astype(int).tolist()
                checked_polluted.update(polluted)
                if polluted:
                    quarantined_batches += 1
                    accepted[batch.index.to_numpy(dtype=int)] = False
    else:
        raise ValueError(f"Unknown action: {action}")
    contaminated = window["is_contaminated"].to_numpy(dtype=bool)
    is_tail = window["is_tail"].to_numpy(dtype=bool)
    future = window["is_future"].to_numpy(dtype=bool)
    accepted_clean = int((accepted & ~contaminated).sum())
    accepted_polluted = int((accepted & contaminated).sum())
    blocked_polluted = int((future & ~accepted & contaminated).sum())
    delayed_clean = int((future & ~accepted & ~contaminated).sum())
    accepted_tail_burden = int((accepted & is_tail).sum())
    accepted_abnormal_burden = max(0.0, accepted_tail_burden - float(accepted.sum()) * args.tau)
    checked_images = len(checked)
    checked_polluted_images = len(checked_polluted)
    total_cost = (
        checked_images * COSTS["c_img"]
        + quarantined_batches * COSTS["c_batch"]
        + strict_sources * COSTS["c_source"]
        + delayed_clean * COSTS["c_clean"]
        + accepted_polluted * COSTS["c_bad"]
    )
    history_polluted = int((window["is_history"].to_numpy(dtype=bool) & contaminated).sum())
    future_polluted = int((future & contaminated).sum())
    row = {
        "strategy": strategy,
        "decision_action": action,
        "selected_cells": ",".join(selected_cells),
        "selected_sources": ",".join(selected_sources),
        "checked_images": checked_images,
        "checked_clean_images": checked_images - checked_polluted_images,
        "checked_polluted_images": checked_polluted_images,
        "accepted_future_total": int(accepted.sum()),
        "accepted_clean_images": accepted_clean,
        "accepted_polluted_images": accepted_polluted,
        "blocked_polluted_images": blocked_polluted,
        "delayed_clean_images": delayed_clean,
        "quarantined_batches": quarantined_batches,
        "strict_sources": strict_sources,
        "accepted_tail_burden": accepted_tail_burden,
        "accepted_abnormal_burden": float(accepted_abnormal_burden),
        "cost_image_review": float(checked_images * COSTS["c_img"]),
        "cost_batch_management": float(quarantined_batches * COSTS["c_batch"]),
        "cost_source_management": float(strict_sources * COSTS["c_source"]),
        "cost_clean_delay": float(delayed_clean * COSTS["c_clean"]),
        "cost_pollution_acceptance": float(accepted_polluted * COSTS["c_bad"]),
        "history_observed_polluted": history_polluted,
        "future_polluted_total": future_polluted,
        "future_polluted_accepted": accepted_polluted,
        "future_polluted_blocked": blocked_polluted,
        "future_clean_delayed": delayed_clean,
        "total_cost": float(total_cost),
        "blocked_polluted_per_cost": float(blocked_polluted / total_cost) if total_cost > 0 else 0.0,
    }
    return accepted, row


def build_action_tables(
    scored_windows: dict[tuple[str, str], pd.DataFrame], args: argparse.Namespace
) -> tuple[pd.DataFrame, dict[tuple[str, str, str], np.ndarray], pd.DataFrame, pd.DataFrame]:
    rows = []
    masks: dict[tuple[str, str, str], np.ndarray] = {}
    region_rows = []
    source_rows = []
    for (pool, protocol), window in scored_windows.items():
        regions = future_region_stats(window, tau=args.tau, alpha=args.alpha)
        history = source_history_stats(window, tau=args.tau, alpha=args.alpha)
        pa_action, pa_cells, pa_sources = processalert_action(window, regions, history, args)
        region_rows.append(regions.assign(id_dataset=args.id_dataset, ood_pool=pool, protocol=protocol))
        source_rows.append(history.assign(id_dataset=args.id_dataset, ood_pool=pool, protocol=protocol))
        for strategy in args.strategies:
            if strategy == "BaseOnly":
                action, cells, sources = "BaseOnly", [], []
            elif strategy == "CleanOracle":
                action, cells, sources = "CleanOracle", [], []
            elif strategy == "AcceptAll":
                action, cells, sources = "AcceptAll", [], []
            elif strategy == "GlobalTopB":
                action, cells, sources = "sample_cleaning", [], []
            elif strategy == "FullReview":
                action, cells, sources = "FullReview", [], []
            elif strategy == "ProcessAlert":
                action, cells, sources = pa_action, pa_cells, pa_sources
            else:
                raise ValueError(f"Unsupported strategy: {strategy}")
            accepted, row = execute_action(window, strategy=strategy, action=action, selected_cells=cells, selected_sources=sources, args=args)
            row.update(
                {
                    "id_dataset": args.id_dataset,
                    "ood_pool": pool,
                    "ood_pool_name": OOD_PROTOCOL[pool]["display_name"],
                    "protocol": protocol,
                    "expected_action": expected_action(protocol),
                    "contaminated_samples": int(window["is_contaminated"].sum()),
                    "future_tail_count": int(window.loc[window["is_future"], "is_tail"].sum()),
                }
            )
            rows.append(row)
            masks[(pool, protocol, strategy)] = accepted
    return (
        pd.DataFrame(rows),
        masks,
        pd.concat(region_rows, ignore_index=True) if region_rows else pd.DataFrame(),
        pd.concat(source_rows, ignore_index=True) if source_rows else pd.DataFrame(),
    )


def score_visibility(scored_windows: dict[tuple[str, str], pd.DataFrame], args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for (pool, protocol), window in scored_windows.items():
        future = window[window["is_future"]]
        contaminated = future["is_contaminated"].to_numpy(dtype=bool)
        scores = future["score"].to_numpy(dtype=np.float64)
        if contaminated.any() and (~contaminated).any():
            auroc = float(roc_auc_score(contaminated.astype(int), scores))
        else:
            auroc = float("nan")
        polluted_tail = float(future.loc[future["is_contaminated"], "is_tail"].mean()) if contaminated.any() else 0.0
        clean_tail = float(future.loc[~future["is_contaminated"], "is_tail"].mean()) if (~contaminated).any() else 0.0
        rows.append(
            {
                "id_dataset": args.id_dataset,
                "ood_pool": pool,
                "protocol": protocol,
                "sample_auroc": auroc,
                "polluted_tail_probability": polluted_tail,
                "clean_tail_probability": clean_tail,
                "score_visibility_pass": bool((not math.isnan(auroc) and auroc >= 0.85) or polluted_tail >= 0.20),
            }
        )
    return pd.DataFrame(rows)


def classification_metrics(model: nn.Module, loader: DataLoader, device: torch.device, *, num_bins: int = 15) -> dict[str, float]:
    model.eval()
    correct = 0
    total = 0
    nll_sum = 0.0
    confidences = []
    correctness = []
    criterion = nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            nll_sum += float(criterion(logits, labels).item())
            probs = torch.softmax(logits, dim=1)
            conf, pred = probs.max(dim=1)
            batch_correct = pred.eq(labels)
            correct += int(batch_correct.sum().item())
            total += int(labels.numel())
            confidences.append(conf.cpu().numpy())
            correctness.append(batch_correct.float().cpu().numpy())
    conf_arr = np.concatenate(confidences)
    corr_arr = np.concatenate(correctness)
    ece = 0.0
    for low in np.linspace(0.0, 1.0, num_bins, endpoint=False):
        high = low + 1.0 / num_bins
        mask = (conf_arr > low) & (conf_arr <= high)
        if mask.any():
            ece += float(mask.mean()) * abs(float(conf_arr[mask].mean()) - float(corr_arr[mask].mean()))
    return {"classification_accuracy": correct / max(total, 1), "nll": nll_sum / max(total, 1), "ece": ece}


def fpr95(y_true: np.ndarray, scores: np.ndarray) -> float:
    positives = scores[y_true == 1]
    negatives = scores[y_true == 0]
    if len(positives) == 0 or len(negatives) == 0:
        return float("nan")
    threshold = float(np.quantile(positives, 0.05, method="lower"))
    return float((negatives >= threshold).mean())


def evaluate_ood_metrics(
    *,
    model: nn.Module,
    split: dict[str, Any],
    id_data: dict[str, Any],
    ood_dataset: Dataset,
    pool: str,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    rng = np.random.default_rng(stable_seed(args.seed, "ood_eval", args.id_dataset, pool))
    ood_indices = rng.choice(len(ood_dataset), size=min(args.ood_eval_limit, len(ood_dataset)), replace=False).tolist()
    loader_kwargs = {
        "batch_size": args.eval_batch_size,
        "shuffle": False,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }
    reference_loader = DataLoader(Subset(id_data["train_eval"], split["base_train_indices"]), **loader_kwargs)
    id_loader = DataLoader(
        Subset(id_data[f"{split['heldout_eval_source']}_eval"], split["heldout_eval_indices"]), **loader_kwargs
    )
    ood_loader = DataLoader(Subset(ood_dataset, ood_indices), **loader_kwargs)
    reference = extract_logits_features(model, reference_loader, device)
    id_eval = extract_logits_features(model, id_loader, device)
    ood_eval = extract_logits_features(model, ood_loader, device)
    knn_k = ID_CONFIGS[args.id_dataset]["knn_k"]
    index = make_knn_index(reference["features"], k=knn_k, device=args.device, batch_size=args.knn_batch_size)
    id_scores = kth_neighbor_distance(index, id_eval["features"])
    ood_scores = kth_neighbor_distance(index, ood_eval["features"])
    y_true = np.concatenate([np.zeros(len(id_scores), dtype=int), np.ones(len(ood_scores), dtype=int)])
    scores = np.concatenate([id_scores, ood_scores]).astype(np.float64)
    return {
        "heldout_id_samples": int(len(id_scores)),
        "ood_samples": int(len(ood_scores)),
        "ood_auroc": float(roc_auc_score(y_true, scores)),
        "ood_aupr": float(average_precision_score(y_true, scores)),
        "ood_fpr95": fpr95(y_true, scores),
    }


def train_steps(
    *,
    model: nn.Module,
    dataset: Dataset,
    eval_loader: DataLoader,
    steps: int,
    lr: float,
    batch_size: int,
    num_workers: int,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        generator=generator,
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1))
    criterion = nn.CrossEntropyLoss()
    data_iter = iter(loader)
    total_loss = 0.0
    correct = 0
    total = 0
    model.train()
    for _ in range(steps):
        try:
            images, labels = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            images, labels = next(data_iter)
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += float(loss.item()) * int(labels.numel())
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += int(labels.numel())
    cls = classification_metrics(model, eval_loader, device)
    return {
        "steps": steps,
        "train_loss": total_loss / max(total, 1),
        "train_acc": correct / max(total, 1),
        "final_lr": scheduler.get_last_lr()[0],
        **cls,
    }


def train_variants(
    *,
    scored_windows: dict[tuple[str, str], pd.DataFrame],
    masks: dict[tuple[str, str, str], np.ndarray],
    base_model: nn.Module,
    split: dict[str, Any],
    id_data: dict[str, Any],
    ood_datasets: dict[str, Dataset],
    args: argparse.Namespace,
    device: torch.device,
    checkpoint_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    eval_loader = DataLoader(
        Subset(id_data[f"{split['heldout_eval_source']}_eval"], split["heldout_eval_indices"]),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    base_state = {key: value.detach().cpu().clone() for key, value in base_model.state_dict().items()}
    metric_rows = []
    ood_rows = []
    budget_rows = []
    for (pool, protocol), window in scored_windows.items():
        accept_dataset = TemporalUpdateDataset(
            replay_indices=split["replay_indices"],
            replay_source=split["replay_source"],
            incoming=window,
            accepted_mask=masks[(pool, protocol, "AcceptAll")],
            id_data=id_data,
            ood_dataset=ood_datasets[pool],
            ood_key=pool,
            replay_ratio=args.replay_ratio,
        )
        same_steps = args.update_steps or int(math.ceil(len(accept_dataset) / args.batch_size) * args.future_epochs)
        for strategy in args.strategies:
            accepted = masks[(pool, protocol, strategy)]
            dataset = TemporalUpdateDataset(
                replay_indices=split["replay_indices"],
                replay_source=split["replay_source"],
                incoming=window,
                accepted_mask=accepted,
                id_data=id_data,
                ood_dataset=ood_datasets[pool],
                ood_key=pool,
                replay_ratio=args.replay_ratio,
            )
            same_future_steps = int(math.ceil(len(dataset) / args.batch_size) * args.future_epochs)
            for budget_mode in args.budget_modes:
                steps = same_steps if budget_mode == "same_steps" else same_future_steps
                model = make_id_model(args.id_dataset).to(device)
                model.load_state_dict({key: value.to(device) for key, value in base_state.items()})
                start = time.time()
                final = train_steps(
                    model=model,
                    dataset=dataset,
                    eval_loader=eval_loader,
                    steps=steps,
                    lr=args.incremental_lr,
                    batch_size=args.batch_size,
                    num_workers=args.num_workers,
                    seed=stable_seed(args.seed, args.id_dataset, pool, protocol, strategy, budget_mode),
                    device=device,
                )
                ckpt_path = checkpoint_dir / f"{args.id_dataset}_{pool}_{protocol}_{budget_mode}_{strategy}_seed{args.seed}.pt"
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "id_dataset": args.id_dataset,
                        "ood_pool": pool,
                        "protocol": protocol,
                        "strategy": strategy,
                        "budget_mode": budget_mode,
                        "steps": steps,
                        "seed": args.seed,
                        "metrics": final,
                    },
                    ckpt_path,
                )
                ood = evaluate_ood_metrics(
                    model=model,
                    split=split,
                    id_data=id_data,
                    ood_dataset=ood_datasets[pool],
                    pool=pool,
                    args=args,
                    device=device,
                )
                row = {
                    "id_dataset": args.id_dataset,
                    "ood_pool": pool,
                    "ood_pool_name": OOD_PROTOCOL[pool]["display_name"],
                    "protocol": protocol,
                    "strategy": strategy,
                    "budget_mode": budget_mode,
                    "train_size": len(dataset),
                    "replay_size": dataset.replay_sample_count,
                    "unique_replay_size": len(split["replay_indices"]),
                    "replay_ratio": args.replay_ratio,
                    "accepted_future_total": int(accepted.sum()),
                    "steps": steps,
                    "same_steps_reference": same_steps,
                    "same_future_steps": same_future_steps,
                    "elapsed_seconds": time.time() - start,
                    "checkpoint_path": str(ckpt_path),
                    **final,
                }
                metric_rows.append(row)
                ood_rows.append({**{k: row[k] for k in ["id_dataset", "ood_pool", "ood_pool_name", "protocol", "strategy", "budget_mode"]}, **ood})
                budget_rows.append(
                    {k: row[k] for k in ["id_dataset", "ood_pool", "protocol", "strategy", "budget_mode", "steps", "train_loss", "train_acc", "final_lr", "classification_accuracy", "nll", "ece"]}
                )
    return pd.DataFrame(metric_rows), pd.DataFrame(ood_rows), pd.DataFrame(budget_rows)


def add_metric_deltas(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return metrics
    rows = []
    for _, group in metrics.groupby(["id_dataset", "ood_pool", "protocol", "budget_mode"], sort=True):
        if not {"BaseOnly", "CleanOracle", "AcceptAll"}.issubset(set(group["strategy"])):
            rows.extend(row.to_dict() for _, row in group.iterrows())
            continue
        base = float(group[group["strategy"] == "BaseOnly"]["classification_accuracy"].iloc[0])
        clean = float(group[group["strategy"] == "CleanOracle"]["classification_accuracy"].iloc[0])
        accept = float(group[group["strategy"] == "AcceptAll"]["classification_accuracy"].iloc[0])
        for _, raw in group.iterrows():
            row = raw.to_dict()
            current = float(row["classification_accuracy"])
            row["delta_vs_baseonly"] = current - base
            row["gap_to_cleanoracle"] = clean - current
            row["delta_vs_acceptall"] = current - accept
            rows.append(row)
    return pd.DataFrame(rows)


def make_gate_decisions(
    *,
    visibility: pd.DataFrame,
    actions: pd.DataFrame,
    metrics: pd.DataFrame,
    split: dict[str, Any],
) -> pd.DataFrame:
    rows = []
    metric_groups = {}
    if not metrics.empty:
        metric_groups = {
            keys: group for keys, group in metrics.groupby(["id_dataset", "ood_pool", "protocol", "budget_mode"], sort=True)
        }
    for _, vis in visibility.iterrows():
        action_group = actions[
            (actions["id_dataset"] == vis["id_dataset"])
            & (actions["ood_pool"] == vis["ood_pool"])
            & (actions["protocol"] == vis["protocol"])
        ]
        action_by = {row["strategy"]: row for _, row in action_group.iterrows()}
        process = action_by.get("ProcessAlert")
        accept = action_by.get("AcceptAll")
        full = action_by.get("FullReview")
        protocol_name = str(vis["protocol"])
        expected = process["expected_action"] if process is not None else expected_action(protocol_name)
        boundary_protocol = protocol_name in {"source_20pct_boundary", "p4_source_5pct_boundary"}
        action_semantics = bool(process is not None and process["decision_action"] == expected)
        if expected == "sample_cleaning":
            action_semantics = bool(process is not None and process["decision_action"] in {"sample_cleaning", "accept"})
        if boundary_protocol:
            action_semantics = True
        multi_region_pass = True
        if str(vis["protocol"]) == "batch_multi_80pct_temporal" and process is not None:
            multi_region_pass = int(process["quarantined_batches"]) >= 2
        accepted_pollution_reduced = bool(
            process is not None
            and accept is not None
            and float(process["future_polluted_accepted"]) < float(accept["future_polluted_accepted"])
        )
        abnormal_burden_reduced = bool(
            process is not None
            and accept is not None
            and float(process["accepted_abnormal_burden"]) < float(accept["accepted_abnormal_burden"])
        )
        cost_below_fullreview = bool(process is not None and full is not None and float(process["total_cost"]) < float(full["total_cost"]))
        future_pollution_blocked = bool(process is not None and float(process["future_polluted_blocked"]) > 0)
        has_future_pollution = bool(accept is not None and float(accept["future_polluted_accepted"]) > 0)
        benefit = bool(
            accepted_pollution_reduced
            and abnormal_burden_reduced
            and cost_below_fullreview
            and (future_pollution_blocked or not has_future_pollution)
        )
        legacy_audit_benefit = bool(
            process is not None
            and accept is not None
            and full is not None
            and (
                float(process["future_polluted_accepted"]) < float(accept["future_polluted_accepted"])
                or float(process["accepted_abnormal_burden"]) < float(accept["accepted_abnormal_burden"])
            )
            and float(process["total_cost"]) < float(full["total_cost"])
        )
        for budget_mode in (metrics["budget_mode"].unique().tolist() if not metrics.empty else ["action_gates_only"]):
            group = metric_groups.get((vis["id_dataset"], vis["ood_pool"], vis["protocol"], budget_mode))
            clean_update = False
            harm_gap = False
            process_metric = False
            clean_minus_base = float("nan")
            clean_minus_accept = float("nan")
            process_minus_accept = float("nan")
            if group is not None and {"BaseOnly", "CleanOracle", "AcceptAll", "ProcessAlert"}.issubset(set(group["strategy"])):
                by_strategy = {row["strategy"]: row for _, row in group.iterrows()}
                clean_minus_base = float(by_strategy["CleanOracle"]["classification_accuracy"] - by_strategy["BaseOnly"]["classification_accuracy"])
                clean_minus_accept = float(by_strategy["CleanOracle"]["classification_accuracy"] - by_strategy["AcceptAll"]["classification_accuracy"])
                process_minus_accept = float(by_strategy["ProcessAlert"]["classification_accuracy"] - by_strategy["AcceptAll"]["classification_accuracy"])
                clean_update = clean_minus_base >= (-0.005 if vis["id_dataset"] == "cifar100" else -0.002)
                harm_threshold = 0.010 if vis["id_dataset"] == "cifar100" else 0.005
                harm_gap = clean_minus_accept >= harm_threshold
                process_metric = process_minus_accept > 0 or (
                    clean_minus_accept > 0 and process_minus_accept >= 0.30 * clean_minus_accept
                )
            failure = []
            if not bool(vis["score_visibility_pass"]):
                failure.append("score_visibility_insufficient")
            if not action_semantics:
                if boundary_protocol:
                    failure.append("weak_source_evidence_boundary")
                else:
                    failure.append("action_semantics_mismatch")
            if not multi_region_pass:
                failure.append("multi_region_execution_failed")
            if group is None:
                failure.append("model_metrics_not_run")
            else:
                if not clean_update:
                    failure.append("clean_update_unstable")
                if not harm_gap:
                    failure.append("no_harm_gap")
                if not process_metric:
                    failure.append("no_processalert_model_benefit")
            if not benefit:
                failure.append("no_processalert_audit_benefit")
            if boundary_protocol:
                failure.append("boundary_protocol")
            if not bool(split.get("paper_model_evidence_ok", False)):
                failure.append("legacy_or_non_paper_split")
            formal = bool(
                vis["score_visibility_pass"]
                and action_semantics
                and multi_region_pass
                and benefit
                and group is not None
                and clean_update
                and harm_gap
                and process_metric
                and bool(split.get("paper_model_evidence_ok", False))
            )
            rows.append(
                {
                    "id_dataset": vis["id_dataset"],
                    "ood_pool": vis["ood_pool"],
                    "protocol": vis["protocol"],
                    "budget_mode": budget_mode,
                    "score_visibility_pass": bool(vis["score_visibility_pass"]),
                    "sample_auroc": vis["sample_auroc"],
                    "polluted_tail_probability": vis["polluted_tail_probability"],
                    "clean_tail_probability": vis["clean_tail_probability"],
                    "action_semantics_pass": action_semantics,
                    "expected_action": expected,
                    "processalert_action": process["decision_action"] if process is not None else "",
                    "multi_region_execution_pass": multi_region_pass,
                    "clean_update_stability_pass": clean_update if group is not None else False,
                    "harm_gap_pass": harm_gap if group is not None else False,
                    "clean_minus_base": clean_minus_base,
                    "clean_minus_accept": clean_minus_accept,
                    "process_minus_accept": process_minus_accept,
                    "processalert_benefit_pass": benefit,
                    "accepted_pollution_reduced": accepted_pollution_reduced,
                    "accepted_abnormal_burden_reduced": abnormal_burden_reduced,
                    "cost_below_fullreview": cost_below_fullreview,
                    "future_pollution_blocked": future_pollution_blocked,
                    "legacy_audit_benefit_pass": legacy_audit_benefit,
                    "future_polluted_accepted_acceptall": accept["future_polluted_accepted"] if accept is not None else float("nan"),
                    "future_polluted_accepted_processalert": process["future_polluted_accepted"] if process is not None else float("nan"),
                    "accepted_abnormal_burden_acceptall": accept["accepted_abnormal_burden"] if accept is not None else float("nan"),
                    "accepted_abnormal_burden_processalert": process["accepted_abnormal_burden"] if process is not None else float("nan"),
                    "processalert_cost": process["total_cost"] if process is not None else float("nan"),
                    "fullreview_cost": full["total_cost"] if full is not None else float("nan"),
                    "paper_model_evidence_ok": bool(split.get("paper_model_evidence_ok", False)),
                    "formal_longtrain_candidate": formal,
                    "failure_reason": ";".join(dict.fromkeys(failure)) if failure else "none",
                }
            )
    return pd.DataFrame(rows)


def write_report(report_dir: Path, manifest: dict[str, Any], tables: dict[str, pd.DataFrame]) -> None:
    gates = tables["gate_decisions"]
    actions = tables["action_to_training_set"]
    lines = [
        f"# ProcessAlert Temporal Downstream Precheck: {manifest['id_dataset_name']}",
        "",
        "This is a temporal downstream precheck. It is not a formal model-recovery result.",
        "",
        "## Scope",
        "",
        f"- ID dataset: {manifest['id_dataset']}",
        f"- Base checkpoint: `{manifest['base_checkpoint']}`",
        f"- Split status: `{manifest['split_status']}`",
        f"- Paper-facing model evidence: `{manifest['paper_model_evidence_ok']}`",
        f"- OOD pools: {', '.join(manifest['ood_pools'])}",
        f"- Protocols: {', '.join(manifest['protocols'])}",
        f"- Strategies: {', '.join(manifest['strategies'])}",
        f"- Budget modes: {', '.join(manifest['budget_modes'])}",
        f"- Contaminant label policy: `{manifest['contaminant_label_policy']}`",
        "",
        "## Gate Decisions",
        "",
        frame_to_markdown(gates, max_rows=80),
        "",
        "## ProcessAlert Action Snapshot",
        "",
        frame_to_markdown(actions[actions["strategy"] == "ProcessAlert"], max_rows=80),
        "",
        "## Output Tables",
        "",
    ]
    for name in tables:
        lines.append(f"- `tables/{name}.csv`")
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "first_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = ID_CONFIGS[args.id_dataset]
    if args.clean_stability_only:
        args.protocols = ["clean_only"]
    if args.ood_pools is None:
        args.ood_pools = [config["ood_pools"][0]]
    if args.report_dir is None:
        args.report_dir = Path(config["report_dir"])
    if args.report_dir.exists() and any(args.report_dir.iterdir()) and not args.force:
        raise FileExistsError(f"report dir exists and is non-empty: {args.report_dir}")
    args.report_dir.mkdir(parents=True, exist_ok=True)
    table_dir = args.report_dir / "tables"
    records_dir = args.run_root / "processalert_temporal_downstream" / args.id_dataset / "records"
    checkpoint_dir = args.run_root / "processalert_temporal_downstream" / args.id_dataset / "checkpoints"
    for path in [table_dir, records_dir, checkpoint_dir]:
        path.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    args.device = str(device)
    checkpoint = args.base_checkpoint or Path(config["checkpoint"])
    if not checkpoint.exists():
        raise FileNotFoundError(f"Strong base checkpoint not found: {checkpoint}")

    id_data = load_id_data(args)
    split = load_temporal_split(args, id_data)
    split_table = split_integrity(split)
    if not bool(split_table["pass"].all()):
        raise RuntimeError("Split integrity failed; see split_integrity.csv")

    model = make_id_model(args.id_dataset).to(device)
    base_meta = load_model_checkpoint(model, checkpoint, device)
    if bool(split.get("paper_model_evidence_ok", False)) and split.get("split_fingerprint"):
        checkpoint_fingerprint = base_meta.get("temporal_split_fingerprint")
        if checkpoint_fingerprint != split["split_fingerprint"]:
            raise RuntimeError(
                "Paper-facing split requires a split-compatible base checkpoint: "
                f"manifest fingerprint={split['split_fingerprint']} checkpoint fingerprint={checkpoint_fingerprint}"
            )
    final_metrics = base_meta.get("metrics", {}).get("final", {})
    base_acc = float(
        final_metrics.get(
            "test_acc",
            final_metrics.get("val_acc", base_meta.get("metrics", {}).get("test_acc", float("nan"))),
        )
    )
    if not math.isnan(base_acc) and base_acc < float(config["base_threshold"]):
        raise RuntimeError(f"Base checkpoint accuracy {base_acc:.4f} below threshold {config['base_threshold']:.4f}")

    ood_datasets: dict[str, Dataset] = {}
    ood_paths: dict[str, str] = {}
    for pool in args.ood_pools:
        dataset, path = load_ood_dataset(pool, args, id_data)
        ood_datasets[pool] = dataset
        ood_paths[pool] = path

    scored_windows: dict[tuple[str, str], pd.DataFrame] = {}
    score_meta: dict[str, Any] = {}
    for pool in args.ood_pools:
        for protocol in args.protocols:
            window = build_incoming_window(
                protocol=protocol,
                pool=pool,
                split=split,
                id_data=id_data,
                ood_size=len(ood_datasets[pool]),
                args=args,
            )
            scored, meta = score_window(
                model=model,
                window=window,
                split=split,
                id_data=id_data,
                ood_dataset=ood_datasets[pool],
                ood_key=pool,
                args=args,
                device=device,
            )
            key = (pool, protocol)
            scored_windows[key] = scored
            score_meta[f"{pool}:{protocol}"] = {**meta, "ood_path": ood_paths[pool]}
            scored.to_csv(records_dir / f"{args.id_dataset}_{pool}_{protocol}_window.csv", index=False)

    actions, masks, region_table, source_table = build_action_tables(scored_windows, args)
    visibility = score_visibility(scored_windows, args)
    if args.action_gates_only:
        metrics = pd.DataFrame()
        ood_metrics = pd.DataFrame()
        budget = pd.DataFrame()
    else:
        metrics, ood_metrics, budget = train_variants(
            scored_windows=scored_windows,
            masks=masks,
            base_model=model,
            split=split,
            id_data=id_data,
            ood_datasets=ood_datasets,
            args=args,
            device=device,
            checkpoint_dir=checkpoint_dir,
        )
        metrics = add_metric_deltas(metrics)

    gates = make_gate_decisions(visibility=visibility, actions=actions, metrics=metrics, split=split)
    future_governance_cols = [
        "id_dataset",
        "ood_pool",
        "protocol",
        "strategy",
        "decision_action",
        "history_observed_polluted",
        "future_polluted_total",
        "future_polluted_accepted",
        "future_polluted_blocked",
        "future_clean_delayed",
        "quarantined_batches",
        "strict_sources",
    ]
    future_governance = actions[future_governance_cols].copy()
    cost_columns = [
        "id_dataset",
        "ood_pool",
        "protocol",
        "strategy",
        "decision_action",
        "checked_images",
        "quarantined_batches",
        "strict_sources",
        "delayed_clean_images",
        "accepted_polluted_images",
        "cost_image_review",
        "cost_batch_management",
        "cost_source_management",
        "cost_clean_delay",
        "cost_pollution_acceptance",
        "total_cost",
        "blocked_polluted_per_cost",
    ]
    tables = {
        "split_integrity": split_table,
        "score_visibility": visibility,
        "action_to_training_set": actions,
        "cost_by_strategy": actions[cost_columns].copy(),
        "future_governance": future_governance,
        "future_region_stats": region_table,
        "source_history_stats": source_table,
        "clean_stability": metrics[metrics["protocol"] == "clean_only"].copy() if not metrics.empty else pd.DataFrame(),
        "training_budget_comparison": budget,
        "classification_metrics": metrics,
        "heldout_ood_metrics": ood_metrics,
        "gate_decisions": gates,
    }
    for name, table in tables.items():
        table.to_csv(table_dir / f"{name}.csv", index=False)

    manifest = {
        "script": str(Path(__file__).relative_to(PROJECT_ROOT)),
        "id_dataset": args.id_dataset,
        "id_dataset_name": config["display_name"],
        "base_checkpoint": str(checkpoint),
        "base_checkpoint_meta": {key: value for key, value in base_meta.items() if key != "model_state_dict"},
        "base_test_accuracy": base_acc,
        "split_status": split.get("split_status"),
        "paper_model_evidence_ok": split.get("paper_model_evidence_ok"),
        "split_fingerprint": split.get("split_fingerprint"),
        "base_checkpoint_split_fingerprint": base_meta.get("temporal_split_fingerprint"),
        "split_manifest": str(args.split_manifest) if args.split_manifest else "default_temporal_legacy_precheck",
        "split": {key: value for key, value in split.items() if not key.endswith("_indices")},
        "ood_pools": args.ood_pools,
        "protocols": args.protocols,
        "strategies": args.strategies,
        "budget_modes": [] if args.action_gates_only else args.budget_modes,
        "update_steps": args.update_steps,
        "future_epochs": args.future_epochs,
        "incremental_lr": args.incremental_lr,
        "batch_size": args.batch_size,
        "replay_ratio": args.replay_ratio,
        "sample_budget": args.sample_budget,
        "audit_budget": args.audit_budget,
        "max_quarantine_batches": args.max_quarantine_batches,
        "contaminant_label_policy": args.contaminant_label_policy,
        "score_meta": score_meta,
        "costs": COSTS,
        "seed": args.seed,
        "lake_seed": args.lake_seed,
        "device": str(device),
        "cuda_visible_devices": os.environ.get("GPU_SELECTION_ENV", ""),
        "action_gates_only": args.action_gates_only,
        "clean_stability_only": args.clean_stability_only,
        "note": "Temporal downstream precheck; not a formal model-recovery result.",
    }
    write_json(args.report_dir / "run_manifest.json", manifest)
    write_report(args.report_dir, manifest, tables)


if __name__ == "__main__":
    main()
