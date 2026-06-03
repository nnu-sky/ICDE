#!/usr/bin/env python
"""Run the ImageNet-100 ProcessAlert controlled extension."""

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

from src.knn_scorer import KNNFeatureIndex, kth_neighbor_distance, make_knn_index, normalize_features_np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGENET100_ROOT = Path("<DATA_ROOT>/imagenet100/CLS-LOC/Data")
DEFAULT_DATA_ROOT = Path("<DATA_ROOT>")
DEFAULT_RUN_ROOT = Path("<RUN_ROOT>/imagenet100_processalert")
DEFAULT_SPLIT_PATH = PROJECT_ROOT / "experiments" / "splits" / "imagenet100_seed3407_train_cal5000.json"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "imagenet100_processalert_seed3407_lake0"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

OOD_POOLS = {
    "ssb_hard": {
        "display_name": "SSB-hard",
        "ood_type": "near",
        "root": "<DATA_ROOT>/patt_shared/data/NINCO/NINCO_popular_datasets_subsamples/SSB_hard",
        "protocol_note": "OpenOOD ImageNet-family near-OOD pool; local copy is a subsample.",
    },
    "ninco": {
        "display_name": "NINCO",
        "ood_type": "near",
        "root": "<DATA_ROOT>/patt_shared/data/NINCO/NINCO_OOD_classes",
        "protocol_note": "OpenOOD ImageNet-family near-OOD pool; local NINCO OOD class directories.",
    },
    "inat": {
        "display_name": "iNaturalist",
        "ood_type": "far",
        "root": "<DATA_ROOT>/imagenet_ood_mos/iNaturalist/images",
        "protocol_note": "OpenOOD ImageNet-family far-OOD pool from local MOS-style iNaturalist.",
    },
    "textures": {
        "display_name": "Textures/DTD",
        "ood_type": "far",
        "root": "<DATA_ROOT>/patt_shared/data/dtd/images",
        "protocol_note": "OpenOOD ImageNet-family far-OOD pool; local DTD images.",
    },
    "openimage_o": {
        "display_name": "OpenImage-O",
        "ood_type": "far",
        "root": "<DATA_ROOT>/patt_shared/data/NINCO/NINCO_popular_datasets_subsamples/OpenImage_O",
        "protocol_note": "OpenOOD ImageNet-family far-OOD pool; local copy is a small subsample.",
    },
}

SCORERS = ["kNN", "Energy", "MSP"]
SIZE_MODES = ["equal", "unequal"]
PROTOCOLS = [
    "P0",
    "P1_scatter_20",
    "P1_scatter_25",
    "P1_scatter_40",
    "P1_scatter_50",
    "P1_scatter_100",
    "P1_scatter_200",
    "P2_source_10pct",
    "P2_source_20pct",
    "P2_source_40pct",
    "P3_batch_20pct",
    "P3_batch_40pct",
    "P3_batch_80pct",
    "P4_persistent_5pct",
    "P4_persistent_10pct",
    "P4_persistent_20pct",
]
METHODS = [
    "AcceptAll",
    "GlobalCleanTopB",
    "TopKTraceCount",
    "MeanScoreThreshold",
    "TailFraction",
    "BinomialBurden",
    "HypergeomConcentration",
    "ProcessAlert",
]


IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPEG", ".JPG", ".PNG"}


class RecursiveImageDataset(Dataset):
    def __init__(self, root: Path, transform: transforms.Compose, *, max_samples: int | None = None) -> None:
        self.root = root
        self.transform = transform
        if not root.exists():
            raise FileNotFoundError(f"OOD root does not exist: {root}")
        files = sorted(path for path in root.rglob("*") if path.is_file() and path.suffix in IMG_EXTENSIONS)
        if max_samples is not None:
            files = files[:max_samples]
        if not files:
            raise ValueError(f"No image files found under {root}")
        self.files = files

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        image = Image.open(self.files[index]).convert("RGB")
        return self.transform(image), -1, int(index)


class LakeDataset(Dataset):
    def __init__(self, lake: pd.DataFrame, id_dataset: Dataset, ood_dataset: Dataset, *, ood_key: str) -> None:
        self.dataset_key = lake["dataset_key"].tolist()
        self.sample_index = lake["sample_index"].astype(int).to_numpy()
        self.assigned_label = lake["assigned_label"].astype(int).to_numpy()
        self.id_dataset = id_dataset
        self.ood_dataset = ood_dataset
        self.ood_key = ood_key

    def __len__(self) -> int:
        return len(self.sample_index)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        key = self.dataset_key[index]
        sample_index = int(self.sample_index[index])
        if key == "imagenet100_val":
            image, _ = self.id_dataset[sample_index]
        elif key == self.ood_key:
            image = self.ood_dataset[sample_index][0]
        else:
            raise ValueError(f"Unsupported dataset key: {key}")
        return image, int(self.assigned_label[index]), int(index)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imagenet100-root", type=Path, default=DEFAULT_IMAGENET100_ROOT)
    parser.add_argument("--split-path", type=Path, default=DEFAULT_SPLIT_PATH)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--lake-seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=384)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--knn-k", type=int, default=1000)
    parser.add_argument("--knn-device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--knn-batch-size", type=int, default=512)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--sample-budget", type=int, default=50)
    parser.add_argument("--audit-budget", type=int, default=10)
    parser.add_argument("--topk-trace-k", type=int, default=100)
    parser.add_argument("--c-img", type=float, default=1.0)
    parser.add_argument("--c-batch", type=float, default=20.0)
    parser.add_argument("--c-source", type=float, default=50.0)
    parser.add_argument("--c-clean", type=float, default=0.1)
    parser.add_argument("--c-bad", type=float, default=10.0)
    parser.add_argument("--source-count", type=int, default=5)
    parser.add_argument("--batch-count", type=int, default=10)
    parser.add_argument("--cell-size", type=int, default=100)
    parser.add_argument("--ood-pools", choices=sorted(OOD_POOLS), nargs="+", default=list(OOD_POOLS))
    parser.add_argument("--score-columns", choices=SCORERS, nargs="+", default=SCORERS)
    parser.add_argument("--size-modes", choices=SIZE_MODES, nargs="+", default=SIZE_MODES)
    parser.add_argument("--protocols", choices=PROTOCOLS, nargs="+", default=PROTOCOLS)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-train-samples-per-class", type=int, default=8)
    parser.add_argument("--smoke-calibration-samples-per-class", type=int, default=2)
    parser.add_argument("--smoke-max-ood-samples", type=int, default=256)
    parser.add_argument("--smoke-cell-size", type=int, default=4)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def stable_seed(base_seed: int, *parts: object) -> int:
    text = "::".join([str(base_seed), *[str(part) for part in parts]])
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def train_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def eval_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def create_stratified_split(
    path: Path,
    train_dataset: datasets.ImageFolder,
    *,
    seed: int,
    calibration_per_class: int = 50,
) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    labels = np.asarray(train_dataset.targets, dtype=np.int64)
    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    calibration_indices: list[int] = []
    per_class_counts = {}
    for class_idx in sorted(set(labels.tolist())):
        candidates = np.flatnonzero(labels == class_idx)
        perm = rng.permutation(candidates)
        calibration = np.sort(perm[:calibration_per_class]).astype(int)
        train = np.sort(perm[calibration_per_class:]).astype(int)
        calibration_indices.extend(calibration.tolist())
        train_indices.extend(train.tolist())
        per_class_counts[str(class_idx)] = {
            "train": int(len(train)),
            "calibration": int(len(calibration)),
        }
    split = {
        "seed": seed,
        "dataset": "ImageNet-100",
        "num_classes": len(train_dataset.classes),
        "num_train_samples": len(train_dataset),
        "calibration_per_class": calibration_per_class,
        "train_clean_size": len(train_indices),
        "calibration_size": len(calibration_indices),
        "class_to_idx": train_dataset.class_to_idx,
        "per_class_counts": per_class_counts,
        "train_indices": sorted(train_indices),
        "calibration_indices": sorted(calibration_indices),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2), encoding="utf-8")
    return split


def maybe_smoke_split(split: dict[str, Any], labels: list[int], args: argparse.Namespace) -> dict[str, Any]:
    if not args.smoke:
        return split
    train = []
    calibration = []
    labels_array = np.asarray(labels, dtype=np.int64)
    for class_idx in sorted(set(labels)):
        train_candidates = [idx for idx in split["train_indices"] if labels_array[idx] == class_idx]
        cal_candidates = [idx for idx in split["calibration_indices"] if labels_array[idx] == class_idx]
        train.extend(train_candidates[: args.smoke_train_samples_per_class])
        calibration.extend(cal_candidates[: args.smoke_calibration_samples_per_class])
    out = dict(split)
    out["train_indices"] = train
    out["calibration_indices"] = calibration
    out["train_clean_size"] = len(train)
    out["calibration_size"] = len(calibration)
    out["smoke_subset"] = True
    return out


def make_model(num_classes: int = 100) -> nn.Module:
    weights = models.ResNet50_Weights.IMAGENET1K_V1
    model = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    for parameter in model.parameters():
        parameter.requires_grad = False
    for module in [model.layer3, model.layer4, model.fc]:
        for parameter in module.parameters():
            parameter.requires_grad = True
    return model


def set_frozen_modules_eval(model: nn.Module) -> None:
    model.conv1.eval()
    model.bn1.eval()
    model.layer1.eval()
    model.layer2.eval()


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


def checkpoint_path(args: argparse.Namespace) -> Path:
    suffix = "smoke" if args.smoke else f"{args.epochs}ep"
    return args.run_root / "checkpoints" / f"resnet50_partial_imagenet100_seed{args.seed}_{suffix}.pt"


def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device, *, amp: bool) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                logits = model(images)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += int(labels.numel())
    return correct / max(total, 1)


def train_or_load_model(
    args: argparse.Namespace,
    split: dict[str, Any],
    train_base: datasets.ImageFolder,
    val_base: datasets.ImageFolder,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any], Path]:
    ckpt = checkpoint_path(args)
    model = make_model(num_classes=len(train_base.classes)).to(device)
    if ckpt.exists() and not args.force_train:
        checkpoint = torch.load(ckpt, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        return model, {key: value for key, value in checkpoint.items() if key != "model_state_dict"}, ckpt

    train_loader = DataLoader(
        Subset(train_base, split["train_indices"]),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        prefetch_factor=4 if args.num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_base,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        prefetch_factor=4 if args.num_workers > 0 else None,
    )
    optimizer = torch.optim.SGD(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.lr,
        momentum=0.9,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()
    history = []
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        set_frozen_modules_eval(model)
        total_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=args.amp and device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * int(labels.numel())
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += int(labels.numel())
        scheduler.step()
        val_acc = evaluate_accuracy(model, val_loader, device, amp=args.amp)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(total, 1),
            "train_acc": correct / max(total, 1),
            "val_acc": val_acc,
            "lr": scheduler.get_last_lr()[0],
            "elapsed_seconds": time.time() - start,
        }
        history.append(row)
        print(
            f"epoch={epoch:03d} train_loss={row['train_loss']:.4f} "
            f"train_acc={row['train_acc']:.4f} val_acc={val_acc:.4f}",
            flush=True,
        )
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    metrics = {
        "history": history,
        "final": history[-1],
        "train_size": len(split["train_indices"]),
        "val_size": len(val_base),
    }
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "seed": args.seed,
        "epochs": args.epochs,
        "architecture": "torchvision_resnet50_imagenet1k_v1_partial_finetune",
        "frozen": ["conv1", "bn1", "layer1", "layer2"],
        "trainable": ["layer3", "layer4", "fc"],
        "metrics": metrics,
    }
    torch.save(checkpoint, ckpt)
    return model, {key: value for key, value in checkpoint.items() if key != "model_state_dict"}, ckpt


def extract_logits_features(model: nn.Module, loader: DataLoader, device: torch.device, *, amp: bool) -> dict[str, np.ndarray]:
    model.eval()
    logits_list = []
    features_list = []
    labels_list = []
    row_ids_list = []
    with torch.no_grad():
        for batch in loader:
            images = batch[0].to(device, non_blocking=True)
            labels = batch[1]
            row_ids = batch[2] if len(batch) > 2 else torch.arange(len(labels))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                logits, features = forward_logits_features(model, images)
            logits_list.append(logits.float().cpu().numpy())
            features_list.append(features.float().cpu().numpy())
            labels_list.append(labels.numpy())
            row_ids_list.append(row_ids.numpy())
    return {
        "logits": np.concatenate(logits_list, axis=0),
        "features": np.concatenate(features_list, axis=0),
        "labels": np.concatenate(labels_list, axis=0),
        "row_ids": np.concatenate(row_ids_list, axis=0),
    }


def normalize_features(features: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return normalize_features_np(features, eps=eps)


def fit_knn_index(features: np.ndarray, *, knn_device: str, k: int, batch_size: int) -> KNNFeatureIndex:
    return make_knn_index(features, k=k, device=knn_device, batch_size=batch_size)


def knn_distance(index: KNNFeatureIndex, features: np.ndarray, *, k: int) -> np.ndarray:
    if k != index.k:
        raise ValueError(f"Requested k={k}, but index was built with k={index.k}")
    return kth_neighbor_distance(index, features)


def msp_score(logits: np.ndarray) -> np.ndarray:
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    return 1.0 - probs.max(axis=1)


def energy_score(logits: np.ndarray) -> np.ndarray:
    return (-torch.logsumexp(torch.from_numpy(logits), dim=1)).numpy()


def fpr_at_95_tpr(y_true: np.ndarray, scores: np.ndarray) -> float:
    positives = scores[y_true == 1]
    negatives = scores[y_true == 0]
    threshold = float(np.quantile(positives, 0.05, method="lower"))
    return float((negatives >= threshold).mean())


def sample_metric_row(ood_key: str, scorer: str, id_scores: np.ndarray, ood_scores: np.ndarray) -> dict[str, Any]:
    meta = OOD_POOLS[ood_key]
    y_true = np.concatenate([np.zeros(len(id_scores), dtype=int), np.ones(len(ood_scores), dtype=int)])
    scores = np.concatenate([id_scores, ood_scores]).astype(np.float64)
    return {
        "ood_key": ood_key,
        "ood_pool": meta["display_name"],
        "ood_type": meta["ood_type"],
        "scorer": scorer,
        "id_samples": int(len(id_scores)),
        "ood_samples": int(len(ood_scores)),
        "auroc": float(roc_auc_score(y_true, scores)),
        "aupr_out": float(average_precision_score(y_true, scores)),
        "fpr95": fpr_at_95_tpr(y_true, scores),
        "protocol_note": meta["protocol_note"],
    }


def source_cell_sizes(source_count: int, batch_count: int, size_mode: str, total_clean: int, *, cell_size: int) -> list[int]:
    if size_mode == "equal":
        needed = source_count * batch_count * cell_size
        if needed > total_clean:
            raise ValueError(f"Need {needed} clean samples, found {total_clean}")
        return [cell_size] * source_count
    if source_count != 5 or batch_count != 10:
        raise ValueError("Unequal mode is currently defined for 5 sources x 10 batches.")
    totals = [5 * cell_size, int(round(7.5 * cell_size)), 10 * cell_size, int(round(12.5 * cell_size)), 15 * cell_size]
    if sum(totals) > total_clean:
        raise ValueError(f"Need {sum(totals)} clean samples, found {total_clean}")
    return [total // batch_count for total in totals]


def build_clean_window(
    val_labels: list[int],
    *,
    source_count: int,
    batch_count: int,
    size_mode: str,
    cell_size: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    cell_sizes = source_cell_sizes(source_count, batch_count, size_mode, len(val_labels), cell_size=cell_size)
    total = sum(cell_sizes) * batch_count
    clean_indices = rng.permutation(len(val_labels))[:total]
    rows = []
    cursor = 0
    for source_idx, cell_size in enumerate(cell_sizes, start=1):
        for batch_idx in range(1, batch_count + 1):
            for within_cell in range(cell_size):
                sample_index = int(clean_indices[cursor])
                rows.append(
                    {
                        "window_index": cursor,
                        "source_idx": source_idx,
                        "batch_idx": batch_idx,
                        "source_id": f"source_{source_idx}",
                        "cell_id": f"source_{source_idx}_batch_{batch_idx}",
                        "within_cell": within_cell,
                        "dataset_key": "imagenet100_val",
                        "sample_index": sample_index,
                        "assigned_label": int(val_labels[sample_index]),
                        "is_contaminated": False,
                    }
                )
                cursor += 1
    return pd.DataFrame(rows)


def positions_by_source_rate(lake: pd.DataFrame, *, source_idx: int, rate: float, rng: np.random.Generator) -> np.ndarray:
    selected = []
    for batch_idx in sorted(lake.loc[lake["source_idx"] == source_idx, "batch_idx"].unique()):
        candidates = lake.index[(lake["source_idx"] == source_idx) & (lake["batch_idx"] == batch_idx)].to_numpy()
        count = int(round(len(candidates) * rate))
        selected.extend(rng.choice(candidates, size=count, replace=False).tolist())
    return np.asarray(selected, dtype=int)


def positions_by_cell_rate(
    lake: pd.DataFrame,
    *,
    source_idx: int,
    batch_idx: int,
    rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    candidates = lake.index[(lake["source_idx"] == source_idx) & (lake["batch_idx"] == batch_idx)].to_numpy()
    count = int(round(len(candidates) * rate))
    return rng.choice(candidates, size=count, replace=False)


def contamination_positions(lake: pd.DataFrame, protocol: str, rng: np.random.Generator) -> np.ndarray:
    if protocol == "P0":
        return np.array([], dtype=int)
    if protocol.startswith("P1_scatter_"):
        count = int(protocol.rsplit("_", 1)[1])
        return rng.choice(lake.index.to_numpy(), size=count, replace=False)
    if protocol.startswith("P2_source_"):
        rate = float(protocol.removeprefix("P2_source_").removesuffix("pct")) / 100.0
        return positions_by_source_rate(lake, source_idx=3, rate=rate, rng=rng)
    if protocol.startswith("P3_batch_"):
        rate = float(protocol.removeprefix("P3_batch_").removesuffix("pct")) / 100.0
        return positions_by_cell_rate(lake, source_idx=4, batch_idx=7, rate=rate, rng=rng)
    if protocol.startswith("P4_persistent_"):
        rate = float(protocol.removeprefix("P4_persistent_").removesuffix("pct")) / 100.0
        return positions_by_source_rate(lake, source_idx=3, rate=rate, rng=rng)
    raise ValueError(f"Unknown protocol: {protocol}")


def contaminate_window(
    clean_window: pd.DataFrame,
    *,
    ood_key: str,
    ood_size: int,
    protocol: str,
    num_classes: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    window = clean_window.copy(deep=True)
    selected = contamination_positions(window, protocol, rng)
    if len(selected) == 0:
        return window
    replace = len(selected) > ood_size
    ood_indices = rng.choice(ood_size, size=len(selected), replace=replace)
    window.loc[selected, "dataset_key"] = ood_key
    window.loc[selected, "sample_index"] = ood_indices.astype(int)
    window.loc[selected, "assigned_label"] = rng.integers(0, num_classes, size=len(selected)).astype(int)
    window.loc[selected, "is_contaminated"] = True
    return window


def protocol_expected_action(protocol: str) -> str:
    if protocol == "P0":
        return "accept"
    if protocol.startswith("P1_"):
        return "sample_cleaning"
    if protocol.startswith("P2_") or protocol.startswith("P4_"):
        return "source_strict"
    if protocol.startswith("P3_"):
        return "batch_quarantine"
    raise ValueError(f"Unknown protocol: {protocol}")


def target_correct(protocol: str, action: str, selected_cells: list[str], selected_sources: list[str]) -> bool:
    if protocol == "P0":
        return action == "accept"
    if protocol.startswith("P1_"):
        return action == "sample_cleaning"
    if protocol.startswith("P2_") or protocol.startswith("P4_"):
        return action == "source_strict" and selected_sources == ["source_3"]
    if protocol.startswith("P3_"):
        return action == "batch_quarantine" and selected_cells == ["source_4_batch_7"]
    raise ValueError(f"Unknown protocol: {protocol}")


def attach_scores(window: pd.DataFrame, *, score_column: str, id_scores: dict[str, np.ndarray], ood_scores: dict[str, np.ndarray], ood_key: str, tail_threshold: float) -> pd.DataFrame:
    scores = np.zeros(len(window), dtype=np.float64)
    clean_mask = window["dataset_key"].to_numpy() == "imagenet100_val"
    clean_indices = window.loc[clean_mask, "sample_index"].to_numpy(dtype=int)
    scores[clean_mask] = id_scores[score_column][clean_indices]
    ood_mask = ~clean_mask
    ood_indices = window.loc[ood_mask, "sample_index"].to_numpy(dtype=int)
    scores[ood_mask] = ood_scores[ood_key][score_column][ood_indices]
    out = window.copy()
    out["score"] = scores
    out["is_tail"] = out["score"] >= tail_threshold
    return out


def neg_log10(value: float) -> float:
    if value <= 0:
        return 300.0
    return min(-math.log10(value), 300.0)


def region_stats(window: pd.DataFrame, *, tau: float, alpha: float) -> pd.DataFrame:
    total_n = len(window)
    total_tail = int(window["is_tail"].sum())
    grouped = (
        window.groupby(["source_idx", "batch_idx", "source_id", "cell_id"], sort=True)
        .agg(
            n=("window_index", "size"),
            tail_count=("is_tail", "sum"),
            mean_score=("score", "mean"),
            contamination_count=("is_contaminated", "sum"),
        )
        .reset_index()
    )
    region_count = len(grouped)
    binom_p = []
    hyper_p = []
    for _, row in grouped.iterrows():
        c = int(row["tail_count"])
        n = int(row["n"])
        binom_p.append(float(binom.sf(c - 1, n, tau)) if c > 0 else 1.0)
        hyper_p.append(float(hypergeom.sf(c - 1, total_n, n, total_tail)) if c > 0 and total_tail > 0 else 1.0)
    grouped["tail_fraction"] = grouped["tail_count"] / grouped["n"]
    grouped["reported_etb"] = np.maximum(0.0, grouped["tail_count"] - grouped["n"] * tau)
    grouped["binom_p"] = binom_p
    grouped["binom_p_corrected"] = np.minimum(1.0, grouped["binom_p"] * region_count)
    grouped["binom_score"] = grouped["binom_p_corrected"].map(neg_log10)
    grouped["hypergeom_p"] = hyper_p
    grouped["hypergeom_p_corrected"] = np.minimum(1.0, grouped["hypergeom_p"] * region_count)
    grouped["hypergeom_score"] = grouped["hypergeom_p_corrected"].map(neg_log10)
    grouped["processalert_cell_pass"] = (grouped["binom_p_corrected"] <= alpha) & (
        grouped["hypergeom_p_corrected"] <= alpha
    )
    return grouped


def source_history_stats(window: pd.DataFrame, *, tau: float, alpha: float) -> pd.DataFrame:
    history = window[window["batch_idx"] <= 5]
    total_n = len(history)
    total_tail = int(history["is_tail"].sum())
    grouped = (
        history.groupby(["source_idx", "source_id"], sort=True)
        .agg(n=("window_index", "size"), tail_count=("is_tail", "sum"), contamination_count=("is_contaminated", "sum"))
        .reset_index()
    )
    source_count = len(grouped)
    binom_values = []
    hyper_values = []
    for _, row in grouped.iterrows():
        c = int(row["tail_count"])
        n = int(row["n"])
        binom_values.append(float(binom.sf(c - 1, n, tau)) if c > 0 else 1.0)
        hyper_values.append(float(hypergeom.sf(c - 1, total_n, n, total_tail)) if c > 0 and total_tail > 0 else 1.0)
    grouped["binom_p"] = binom_values
    grouped["binom_p_corrected"] = np.minimum(1.0, grouped["binom_p"] * source_count)
    grouped["hypergeom_p"] = hyper_values
    grouped["hypergeom_p_corrected"] = np.minimum(1.0, grouped["hypergeom_p"] * source_count)
    grouped["source_strict_pass"] = (grouped["binom_p_corrected"] <= alpha) & (
        grouped["hypergeom_p_corrected"] <= alpha
    )
    return grouped


def evaluate_action(
    window: pd.DataFrame,
    *,
    method: str,
    action: str,
    selected_cell_ids: list[str],
    selected_source_ids: list[str],
    sample_budget: int,
    audit_budget: int,
    costs: dict[str, float],
) -> dict[str, Any]:
    total_polluted = int(window["is_contaminated"].sum())
    blocked_indices: set[int] = set()
    checked_indices: set[int] = set()
    checked_polluted_indices: set[int] = set()
    strict_sources = 0
    quarantined_batches = 0
    if action == "sample_cleaning":
        selected = window.sort_values(["score", "window_index"], ascending=[False, True]).head(sample_budget)
        checked_indices.update(selected.index.astype(int).tolist())
        checked_polluted_indices.update(selected.index[selected["is_contaminated"]].astype(int).tolist())
        blocked_indices.update(selected.index[selected["is_contaminated"]].astype(int).tolist())
    elif action == "batch_quarantine":
        for cell_id in selected_cell_ids:
            rows = window[window["cell_id"] == cell_id]
            if rows.empty:
                continue
            inspected = rows.sort_values(["score", "window_index"], ascending=[False, True]).head(audit_budget)
            checked_indices.update(inspected.index.astype(int).tolist())
            checked_polluted_indices.update(inspected.index[inspected["is_contaminated"]].astype(int).tolist())
            if bool(inspected["is_contaminated"].any()):
                quarantined_batches += 1
                blocked_indices.update(rows.index.astype(int).tolist())
    elif action == "source_strict":
        strict_sources = len(selected_source_ids)
        for source_id in selected_source_ids:
            future = window[(window["source_id"] == source_id) & (window["batch_idx"] > 5)]
            for _, batch in future.groupby("batch_idx", sort=True):
                inspected = batch.sort_values(["score", "window_index"], ascending=[False, True]).head(audit_budget)
                checked_indices.update(inspected.index.astype(int).tolist())
                checked_polluted_indices.update(inspected.index[inspected["is_contaminated"]].astype(int).tolist())
                if bool(inspected["is_contaminated"].any()):
                    quarantined_batches += 1
                    blocked_indices.update(batch.index.astype(int).tolist())
    elif action == "accept":
        pass
    else:
        raise ValueError(f"Unknown action: {action}")
    blocked_polluted = int(window.loc[list(blocked_indices), "is_contaminated"].sum()) if blocked_indices else 0
    blocked_clean = len(blocked_indices) - blocked_polluted
    checked_images = len(checked_indices)
    checked_polluted = len(checked_polluted_indices)
    checked_clean = checked_images - checked_polluted
    accepted_polluted = total_polluted - blocked_polluted
    blocked_mask = window.index.isin(blocked_indices)
    contaminated = window["is_contaminated"].astype(bool)
    clean = ~contaminated
    source3 = window["source_id"] == "source_3"
    history_source3 = source3 & (window["batch_idx"] <= 5)
    future_source3 = source3 & (window["batch_idx"] > 5)
    history_polluted = int(contaminated[history_source3].sum())
    future_polluted = int(contaminated[future_source3].sum())
    history_blocked_polluted = int((history_source3 & blocked_mask & contaminated).sum())
    future_blocked_polluted = int((future_source3 & blocked_mask & contaminated).sum())
    history_blocked_clean = int((history_source3 & blocked_mask & clean).sum())
    future_blocked_clean = int((future_source3 & blocked_mask & clean).sum())
    total_cost = (
        checked_images * costs["c_img"]
        + quarantined_batches * costs["c_batch"]
        + strict_sources * costs["c_source"]
        + blocked_clean * costs["c_clean"]
        + accepted_polluted * costs["c_bad"]
    )
    return {
        "method": method,
        "action": action,
        "selected_cells": ",".join(selected_cell_ids),
        "selected_sources": ",".join(selected_source_ids),
        "checked_images": checked_images,
        "checked_polluted_images": checked_polluted,
        "checked_clean_images": checked_clean,
        "top_h_pollution_hit": checked_polluted > 0,
        "quarantined_batches": quarantined_batches,
        "strict_sources": strict_sources,
        "accepted_polluted_images": accepted_polluted,
        "blocked_polluted_images": blocked_polluted,
        "delayed_clean_images": blocked_clean,
        "history_polluted_images": history_polluted,
        "history_blocked_polluted_images": history_blocked_polluted,
        "history_accepted_polluted_images": history_polluted - history_blocked_polluted,
        "history_delayed_clean_images": history_blocked_clean,
        "future_polluted_images": future_polluted,
        "future_blocked_polluted_images": future_blocked_polluted,
        "future_accepted_polluted_images": future_polluted - future_blocked_polluted,
        "future_delayed_clean_images": future_blocked_clean,
        "total_cost": float(total_cost),
        "pollution_prevented_per_cost": float(blocked_polluted / total_cost) if total_cost > 0 else 0.0,
    }


def method_action(
    method: str,
    window: pd.DataFrame,
    regions: pd.DataFrame,
    history: pd.DataFrame,
    *,
    tau: float,
    alpha: float,
    global_p: float,
    mean_threshold: float,
    topk_trace_k: int,
) -> tuple[str, list[str], list[str]]:
    if method == "AcceptAll":
        return "accept", [], []
    if method == "GlobalCleanTopB":
        return "sample_cleaning", [], []
    if method == "TopKTraceCount":
        top = window.sort_values(["score", "window_index"], ascending=[False, True]).head(topk_trace_k)
        cell = str(top["cell_id"].value_counts().sort_values(ascending=False).index[0])
        return "batch_quarantine", [cell], []
    if method == "MeanScoreThreshold":
        ordered = regions.sort_values(["mean_score", "cell_id"], ascending=[False, True])
        if float(ordered.iloc[0]["mean_score"]) > mean_threshold:
            return "batch_quarantine", [str(ordered.iloc[0]["cell_id"])], []
        return "accept", [], []
    if method == "TailFraction":
        ordered = regions.sort_values(["tail_fraction", "cell_id"], ascending=[False, True])
        if float(ordered.iloc[0]["tail_fraction"]) >= 2.0 * tau:
            return "batch_quarantine", [str(ordered.iloc[0]["cell_id"])], []
        if global_p <= alpha:
            return "sample_cleaning", [], []
        return "accept", [], []
    if method == "BinomialBurden":
        ordered = regions.sort_values(["binom_p_corrected", "cell_id"], ascending=[True, True])
        if float(ordered.iloc[0]["binom_p_corrected"]) <= alpha:
            return "batch_quarantine", [str(ordered.iloc[0]["cell_id"])], []
        if global_p <= alpha:
            return "sample_cleaning", [], []
        return "accept", [], []
    if method == "HypergeomConcentration":
        ordered = regions.sort_values(["hypergeom_p_corrected", "cell_id"], ascending=[True, True])
        if float(ordered.iloc[0]["hypergeom_p_corrected"]) <= alpha:
            return "batch_quarantine", [str(ordered.iloc[0]["cell_id"])], []
        if global_p <= alpha:
            return "sample_cleaning", [], []
        return "accept", [], []
    if method == "ProcessAlert":
        strict = history[history["source_strict_pass"]].sort_values(["binom_p_corrected", "source_id"])
        if not strict.empty:
            return "source_strict", [], [str(strict.iloc[0]["source_id"])]
        cells = regions[regions["processalert_cell_pass"]].sort_values(
            ["binom_p_corrected", "hypergeom_p_corrected", "cell_id"]
        )
        if not cells.empty:
            return "batch_quarantine", [str(cells.iloc[0]["cell_id"])], []
        if global_p <= alpha:
            return "sample_cleaning", [], []
        return "accept", [], []
    raise ValueError(f"Unknown method: {method}")


def mean_score_threshold_from_calibration(
    calibration_scores: np.ndarray,
    *,
    source_count: int,
    batch_count: int,
    size_mode: str,
    cell_size: int,
    seed: int,
) -> float:
    rng = np.random.default_rng(seed)
    cell_sizes = source_cell_sizes(source_count, batch_count, size_mode, len(calibration_scores), cell_size=cell_size)
    total = sum(cell_sizes) * batch_count
    values = calibration_scores[rng.permutation(len(calibration_scores))[:total]]
    rows = []
    cursor = 0
    for source_idx, cell_size in enumerate(cell_sizes, start=1):
        for batch_idx in range(1, batch_count + 1):
            cell_values = values[cursor : cursor + cell_size]
            rows.append(float(cell_values.mean()))
            cursor += cell_size
    return float(max(rows))


def write_markdown_table(path: Path, frame: pd.DataFrame, fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join("---" for _ in fields) + " |"]
    for _, row in frame.iterrows():
        values = []
        for field in fields:
            value = row.get(field, "")
            if isinstance(value, float):
                value = f"{value:.4f}" if not math.isnan(value) else ""
            values.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(
    report_dir: Path,
    manifest: dict[str, Any],
    sample_summary: pd.DataFrame,
    action_summary: pd.DataFrame,
    control_summary: pd.DataFrame,
    blockers: list[dict[str, str]],
) -> None:
    selected = action_summary[
        (action_summary["score_column"] == "kNN")
        & (action_summary["method"].isin(["AcceptAll", "GlobalCleanTopB", "BinomialBurden", "HypergeomConcentration", "ProcessAlert"]))
    ].sort_values(["target_action_accuracy", "mean_total_cost"], ascending=[False, True])
    write_markdown_table(
        report_dir / "tables" / "_selected_knn_summary.md",
        selected,
        [
            "method",
            "target_action_accuracy",
            "mean_total_cost",
            "mean_accepted_polluted_images",
            "mean_blocked_polluted_images",
            "mean_delayed_clean_images",
        ],
    )
    write_markdown_table(
        report_dir / "tables" / "_control_summary.md",
        control_summary,
        ["score_column", "method", "clean_false_action_rate", "p1_false_process_alert_rate", "rows"],
    )
    processalert_control = control_summary[control_summary["method"] == "ProcessAlert"].copy()
    limitation_lines: list[str] = []
    if not processalert_control.empty:
        nonzero_clean = processalert_control[processalert_control["clean_false_action_rate"] > 0]
        if not nonzero_clean.empty:
            rates = ", ".join(
                f"{row.score_column}={row.clean_false_action_rate:.4f}" for row in nonzero_clean.itertuples(index=False)
            )
            knn_row = processalert_control[processalert_control["score_column"] == "kNN"]
            knn_rate = float(knn_row.iloc[0]["clean_false_action_rate"]) if not knn_row.empty else float("nan")
            limitation_lines.extend(
                [
                    "",
                    "## Clean-Window Limitation",
                    "",
                    f"Some scorers trigger clean-window actions on P0 for this ImageNet-100 run ({rates}).",
                    f"The main kNN score has P0 clean false action rate `{knn_rate:.4f}`, so the clean-window issue is scorer-dependent rather than universal.",
                    "Treat MSP/Energy as ImageNet clean-calibration failure boundaries; kNN remains the only currently usable ProcessAlert score for this extension.",
                ]
            )
    best_sample = (
        sample_summary.sort_values(["ood_pool", "auroc"], ascending=[True, False])
        .groupby("ood_pool", sort=True)
        .head(1)
        .reset_index(drop=True)
    )
    write_markdown_table(
        report_dir / "tables" / "_best_sample_ood.md",
        best_sample,
        ["ood_pool", "ood_type", "scorer", "auroc", "aupr_out", "fpr95", "ood_samples"],
    )
    lines = [
        "# ImageNet-100 ProcessAlert Controlled Extension",
        "",
        "Date: 2026-05-21",
        "",
        "## Scope",
        "",
        "- ID: ImageNet-100 controlled extension",
        "- Backbone: torchvision ResNet-50 with ImageNet-1K V1 weights",
        "- Frozen modules: conv1, bn1, layer1, layer2",
        "- Trainable modules: layer3, layer4, fc",
        f"- Seed: {manifest['seed']}; lake_seed: {manifest['lake_seed']}",
        f"- Protocol family: `{manifest['protocol_family']}`",
        "- This is not a complete OpenOOD ImageNet benchmark; OpenOOD standard ImageNet-family ID is ImageNet-200 or ImageNet-1K.",
        "- No hyperparameter sensitivity, no multi-seed run, and no production-lake claim.",
        "",
        "## Classifier",
        "",
        f"- checkpoint: `{manifest['checkpoint_path']}`",
        f"- val accuracy: `{manifest['classifier_val_acc']:.4f}`",
        "",
        "## Best Sample-Level OOD Sanity By Pool",
        "",
        (report_dir / "tables" / "_best_sample_ood.md").read_text(encoding="utf-8"),
        "## Selected kNN Action Summary",
        "",
        (report_dir / "tables" / "_selected_knn_summary.md").read_text(encoding="utf-8"),
        "## P0/P1 Control Behavior",
        "",
        (report_dir / "tables" / "_control_summary.md").read_text(encoding="utf-8"),
        *limitation_lines,
        "## Blockers",
        "",
    ]
    if blockers:
        lines.extend(["| OOD pool | Reason | Expected path |", "| --- | --- | --- |"])
        for blocker in blockers:
            lines.append(f"| {blocker['ood_pool']} | {blocker['reason']} | `{blocker['expected_path']}` |")
    else:
        lines.append("No local dataset blockers.")
    lines.extend(
        [
            "",
            "## Interpretation Boundary",
            "",
            "- Source and batch identifiers are synthetic provenance metadata.",
            "- OOD pools follow the ImageNet-family OpenOOD pairing where locally available: SSB-hard and NINCO as near-OOD; iNaturalist, Textures/DTD, and OpenImage-O as far-OOD.",
        "- Local SSB-hard and OpenImage-O are small subsamples, so results should be read as controlled extension evidence.",
        "- Calibration split tail thresholds are used because prior CIFAR-10 ProcessAlert experiments showed train-clean tail reference can be over-optimistic.",
        "- Batch quarantine first audits the top-h images in the selected batch; the batch is delayed only if that audit finds pollution.",
        ]
    )
    (report_dir / "first_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    os.chdir(PROJECT_ROOT)
    set_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda:0" if args.device == "cuda" else args.device)
    args.run_root.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = args.report_dir / "tables"
    records_dir = args.run_root / ("smoke_records" if args.smoke else "records")
    tables_dir.mkdir(parents=True, exist_ok=True)
    records_dir.mkdir(parents=True, exist_ok=True)

    train_root = args.imagenet100_root / "train"
    val_root = args.imagenet100_root / "val"
    train_base = datasets.ImageFolder(str(train_root), transform=train_transform())
    train_eval = datasets.ImageFolder(str(train_root), transform=eval_transform())
    val_eval = datasets.ImageFolder(str(val_root), transform=eval_transform())
    if train_base.class_to_idx != val_eval.class_to_idx:
        raise ValueError("ImageNet-100 train and val class_to_idx mappings differ.")
    split = create_stratified_split(args.split_path, train_base, seed=args.seed)
    split = maybe_smoke_split(split, train_base.targets, args)

    model, model_meta, ckpt = train_or_load_model(args, split, train_base, val_eval, device)
    loader_kwargs = {
        "batch_size": args.eval_batch_size,
        "shuffle": False,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
        "prefetch_factor": 4 if args.num_workers > 0 else None,
    }
    reference_loader = DataLoader(Subset(train_eval, split["train_indices"]), **loader_kwargs)
    calibration_loader = DataLoader(Subset(train_eval, split["calibration_indices"]), **loader_kwargs)
    val_loader = DataLoader(val_eval, **loader_kwargs)

    print("extracting ImageNet-100 reference features", flush=True)
    reference_outputs = extract_logits_features(model, reference_loader, device, amp=args.amp)
    print("extracting ImageNet-100 calibration features", flush=True)
    calibration_outputs = extract_logits_features(model, calibration_loader, device, amp=args.amp)
    print("extracting ImageNet-100 val features", flush=True)
    val_outputs = extract_logits_features(model, val_loader, device, amp=args.amp)
    knn_device = args.knn_device if device.type == "cuda" else "cpu"
    knn_index = fit_knn_index(
        reference_outputs["features"],
        knn_device=knn_device,
        k=args.knn_k,
        batch_size=args.knn_batch_size,
    )
    calibration_scores = {
        "MSP": msp_score(calibration_outputs["logits"]),
        "Energy": energy_score(calibration_outputs["logits"]),
        "kNN": knn_distance(knn_index, calibration_outputs["features"], k=args.knn_k),
    }
    id_scores = {
        "MSP": msp_score(val_outputs["logits"]),
        "Energy": energy_score(val_outputs["logits"]),
        "kNN": knn_distance(knn_index, val_outputs["features"], k=args.knn_k),
    }
    tail_thresholds = {
        scorer: float(np.quantile(values, 1.0 - args.tau)) for scorer, values in calibration_scores.items()
    }
    pd.DataFrame(
        [
            {
                "scorer": scorer,
                "tau": args.tau,
                "tail_threshold": threshold,
                "reference": "held_out_train_calibration",
                "reference_samples": len(calibration_scores[scorer]),
            }
            for scorer, threshold in tail_thresholds.items()
        ]
    ).to_csv(tables_dir / "tail_thresholds.csv", index=False)

    sample_rows = []
    action_rows = []
    region_rows = []
    source_history_rows = []
    protocol_rows = []
    blockers = []
    ood_scores_by_pool: dict[str, dict[str, np.ndarray]] = {}
    pool_manifests = []
    start = time.time()
    cell_size = args.smoke_cell_size if args.smoke else args.cell_size
    for ood_key in args.ood_pools:
        meta = OOD_POOLS[ood_key]
        ood_root = Path(meta["root"])
        if not ood_root.exists():
            blockers.append({"ood_pool": meta["display_name"], "reason": "dataset root missing", "expected_path": str(ood_root)})
            continue
        max_samples = args.smoke_max_ood_samples if args.smoke else None
        ood_dataset = RecursiveImageDataset(ood_root, eval_transform(), max_samples=max_samples)
        ood_loader = DataLoader(ood_dataset, **loader_kwargs)
        print(f"extracting OOD features pool={ood_key} samples={len(ood_dataset)}", flush=True)
        ood_outputs = extract_logits_features(model, ood_loader, device, amp=args.amp)
        ood_scores = {
            "MSP": msp_score(ood_outputs["logits"]),
            "Energy": energy_score(ood_outputs["logits"]),
            "kNN": knn_distance(knn_index, ood_outputs["features"], k=args.knn_k),
        }
        ood_scores_by_pool[ood_key] = ood_scores
        for scorer in args.score_columns:
            sample_rows.append(sample_metric_row(ood_key, scorer, id_scores[scorer], ood_scores[scorer]))
        pool_manifests.append(
            {
                "ood_key": ood_key,
                "ood_pool": meta["display_name"],
                "ood_type": meta["ood_type"],
                "root": str(ood_root),
                "num_samples": len(ood_dataset),
                "protocol_note": meta["protocol_note"],
            }
        )

        for size_mode in args.size_modes:
            clean_rng = np.random.default_rng(stable_seed(args.seed, args.lake_seed, ood_key, size_mode, "clean"))
            clean_window = build_clean_window(
                val_eval.targets,
                source_count=args.source_count,
                batch_count=args.batch_count,
                size_mode=size_mode,
                cell_size=cell_size,
                rng=clean_rng,
            )
            mean_thresholds = {
                scorer: mean_score_threshold_from_calibration(
                    calibration_scores[scorer],
                    source_count=args.source_count,
                    batch_count=args.batch_count,
                    size_mode=size_mode,
                    cell_size=cell_size,
                    seed=stable_seed(args.seed, args.lake_seed, "mean_threshold", size_mode, scorer),
                )
                for scorer in args.score_columns
            }
            for protocol in args.protocols:
                contam_rng = np.random.default_rng(stable_seed(args.seed, args.lake_seed, ood_key, size_mode, protocol))
                base_window = contaminate_window(
                    clean_window,
                    ood_key=ood_key,
                    ood_size=len(ood_dataset),
                    protocol=protocol,
                    num_classes=len(train_base.classes),
                    rng=contam_rng,
                )
                protocol_rows.append(
                    {
                        "ood_key": ood_key,
                        "ood_pool": meta["display_name"],
                        "size_mode": size_mode,
                        "protocol": protocol,
                        "total_samples": len(base_window),
                        "contaminated_samples": int(base_window["is_contaminated"].sum()),
                        "expected_action": protocol_expected_action(protocol),
                    }
                )
                if not args.smoke:
                    base_window.to_csv(records_dir / f"lake_{ood_key}_{size_mode}_{protocol}.csv", index=False)
                for scorer in args.score_columns:
                    window = attach_scores(
                        base_window,
                        score_column=scorer,
                        id_scores=id_scores,
                        ood_scores=ood_scores_by_pool,
                        ood_key=ood_key,
                        tail_threshold=tail_thresholds[scorer],
                    )
                    global_tail = int(window["is_tail"].sum())
                    global_p = float(binom.sf(global_tail - 1, len(window), args.tau)) if global_tail > 0 else 1.0
                    regions = region_stats(window, tau=args.tau, alpha=args.alpha)
                    history = source_history_stats(window, tau=args.tau, alpha=args.alpha)
                    regions.insert(0, "score_column", scorer)
                    regions.insert(0, "protocol", protocol)
                    regions.insert(0, "size_mode", size_mode)
                    regions.insert(0, "ood_pool", meta["display_name"])
                    regions.insert(0, "ood_key", ood_key)
                    region_rows.extend(regions.to_dict("records"))
                    history.insert(0, "score_column", scorer)
                    history.insert(0, "protocol", protocol)
                    history.insert(0, "size_mode", size_mode)
                    history.insert(0, "ood_pool", meta["display_name"])
                    history.insert(0, "ood_key", ood_key)
                    source_history_rows.extend(history.to_dict("records"))
                    for method in METHODS:
                        action, selected_cells, selected_sources = method_action(
                            method,
                            window,
                            regions,
                            history,
                            tau=args.tau,
                            alpha=args.alpha,
                            global_p=global_p,
                            mean_threshold=mean_thresholds[scorer],
                            topk_trace_k=args.topk_trace_k,
                        )
                        result = evaluate_action(
                            window,
                            method=method,
                            action=action,
                            selected_cell_ids=selected_cells,
                            selected_source_ids=selected_sources,
                            sample_budget=args.sample_budget,
                            audit_budget=args.audit_budget,
                            costs={
                                "c_img": args.c_img,
                                "c_batch": args.c_batch,
                                "c_source": args.c_source,
                                "c_clean": args.c_clean,
                                "c_bad": args.c_bad,
                            },
                        )
                        expected = protocol_expected_action(protocol)
                        target_ok = target_correct(protocol, action, selected_cells, selected_sources)
                        result.update(
                            {
                                "score_column": scorer,
                                "ood_key": ood_key,
                                "ood_pool": meta["display_name"],
                                "size_mode": size_mode,
                                "protocol": protocol,
                                "expected_action": expected,
                                "tail_threshold": tail_thresholds[scorer],
                                "global_tail_count": global_tail,
                                "global_burden_p": global_p,
                                "total_samples": len(window),
                                "contaminated_samples": int(window["is_contaminated"].sum()),
                                "action_correct": action == expected,
                                "target_correct": target_ok,
                                "action_and_target_correct": (action == expected) and target_ok,
                                "false_process_alert": protocol.startswith("P1_") and action in {"batch_quarantine", "source_strict"},
                                "clean_false_action": protocol == "P0" and action != "accept",
                            }
                        )
                        action_rows.append(result)

    sample_summary = pd.DataFrame(sample_rows)
    action_costs = pd.DataFrame(action_rows)
    region_df = pd.DataFrame(region_rows)
    source_history = pd.DataFrame(source_history_rows)
    protocol_df = pd.DataFrame(protocol_rows)
    sample_summary.to_csv(tables_dir / "sample_level_ood_sanity.csv", index=False)
    action_costs.to_csv(tables_dir / "action_costs.csv", index=False)
    region_df.to_csv(tables_dir / "region_stats.csv", index=False)
    source_history.to_csv(tables_dir / "source_history_stats.csv", index=False)
    protocol_df.to_csv(tables_dir / "protocol_summary.csv", index=False)
    action_summary = (
        action_costs.groupby(["score_column", "method"], sort=True)
        .agg(
            action_correct=("action_correct", "sum"),
            target_correct=("target_correct", "sum"),
            action_and_target_correct=("action_and_target_correct", "sum"),
            rows=("action_and_target_correct", "size"),
            action_accuracy=("action_correct", "mean"),
            target_action_accuracy=("action_and_target_correct", "mean"),
            mean_total_cost=("total_cost", "mean"),
            mean_checked_images=("checked_images", "mean"),
            mean_checked_polluted_images=("checked_polluted_images", "mean"),
            mean_quarantined_batches=("quarantined_batches", "mean"),
            mean_strict_sources=("strict_sources", "mean"),
            mean_accepted_polluted_images=("accepted_polluted_images", "mean"),
            mean_blocked_polluted_images=("blocked_polluted_images", "mean"),
            mean_delayed_clean_images=("delayed_clean_images", "mean"),
        )
        .reset_index()
    )
    action_summary.to_csv(tables_dir / "action_summary.csv", index=False)
    write_markdown_table(
        tables_dir / "action_summary.md",
        action_summary,
        [
            "score_column",
            "method",
            "target_action_accuracy",
            "action_accuracy",
            "mean_total_cost",
            "mean_checked_images",
            "mean_checked_polluted_images",
            "mean_accepted_polluted_images",
            "mean_blocked_polluted_images",
            "mean_delayed_clean_images",
        ],
    )
    control_rows = action_costs[
        (action_costs["protocol"] == "P0") | (action_costs["protocol"].str.startswith("P1_"))
    ].copy()
    control_summary_rows = []
    for (score_column, method), group in control_rows.groupby(["score_column", "method"], sort=True):
        p0 = group[group["protocol"] == "P0"]
        p1 = group[group["protocol"].str.startswith("P1_")]
        control_summary_rows.append(
            {
                "score_column": score_column,
                "method": method,
                "clean_false_action_rate": float(p0["clean_false_action"].mean()) if not p0.empty else float("nan"),
                "p1_false_process_alert_rate": float(p1["false_process_alert"].mean()) if not p1.empty else float("nan"),
                "rows": len(group),
            }
        )
    control_summary = pd.DataFrame(control_summary_rows)
    control_summary.to_csv(tables_dir / "control_summary.csv", index=False)
    manifest = {
        "script": "experiments/run_imagenet100_processalert.py",
        "seed": args.seed,
        "lake_seed": args.lake_seed,
        "protocol_family": "processalert_v1",
        "epochs": args.epochs,
        "smoke": args.smoke,
        "imagenet100_root": str(args.imagenet100_root),
        "split_path": str(args.split_path),
        "run_root": str(args.run_root),
        "report_dir": str(args.report_dir),
        "records_dir": str(records_dir),
        "checkpoint_path": str(ckpt),
        "cuda_visible_devices": os.environ.get("GPU_SELECTION_ENV", ""),
        "device": str(device),
        "amp": args.amp,
        "knn_k": args.knn_k,
        "knn_score": "kth_neighbor_squared_l2_on_l2_normalized_features",
        "knn_device": knn_device,
        "knn_batch_size": args.knn_batch_size,
        "tau": args.tau,
        "alpha": args.alpha,
        "sample_budget": args.sample_budget,
        "audit_budget": args.audit_budget,
        "costs": {
            "c_img": args.c_img,
            "c_batch": args.c_batch,
            "c_source": args.c_source,
            "c_clean": args.c_clean,
            "c_bad": args.c_bad,
        },
        "frozen": ["conv1", "bn1", "layer1", "layer2"],
        "trainable": ["layer3", "layer4", "fc"],
        "model_meta": model_meta,
        "classifier_val_acc": float(model_meta.get("metrics", {}).get("final", {}).get("val_acc", float("nan"))),
        "ood_pools": pool_manifests,
        "blockers": blockers,
        "elapsed_seconds": time.time() - start,
    }
    (args.report_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_report(args.report_dir, manifest, sample_summary, action_summary, control_summary, blockers)
    print(f"wrote ImageNet-100 ProcessAlert report to {args.report_dir}", flush=True)


if __name__ == "__main__":
    main()
