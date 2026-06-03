"""Clean CIFAR-10 ResNet-18 training and OOD score extraction."""

from __future__ import annotations

from pathlib import Path
import random
from typing import Any

import numpy as np
from PIL import Image
from scipy.io import loadmat
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, models, transforms

from src.knn_scorer import KNNFeatureIndex, kth_neighbor_distance, make_knn_index, normalize_features_np


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def set_torch_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def train_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )


def eval_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )


def make_cifar_resnet18(num_classes: int = 10) -> nn.Module:
    model = models.resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def load_checkpoint(model: nn.Module, checkpoint_path: str | Path, device: torch.device) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    return checkpoint if isinstance(checkpoint, dict) else {"model_state_dict": state_dict}


def save_checkpoint(
    checkpoint_path: str | Path,
    *,
    model: nn.Module,
    epoch: int,
    seed: int,
    metrics: dict[str, Any],
) -> None:
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "seed": seed,
            "metrics": metrics,
            "architecture": "cifar_resnet18",
            "training": "clean_ce",
        },
        checkpoint_path,
    )


def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += int(labels.numel())
    return correct / total


def train_clean_model(
    *,
    cifar_root: str | Path,
    split: dict[str, Any],
    checkpoint_path: str | Path,
    epochs: int,
    batch_size: int,
    num_workers: int,
    lr: float,
    seed: int,
    device: torch.device,
    train_limit: int | None = None,
) -> dict[str, Any]:
    set_torch_seed(seed)
    model = make_cifar_resnet18().to(device)

    train_indices = list(split["train_indices"])
    if train_limit is not None:
        train_indices = train_indices[:train_limit]

    train_dataset = datasets.CIFAR10(root=str(cifar_root), train=True, download=False, transform=train_transform())
    test_dataset = datasets.CIFAR10(root=str(cifar_root), train=False, download=False, transform=eval_transform())
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        Subset(train_dataset, train_indices),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        generator=generator,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total = 0
        correct = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * labels.numel()
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += int(labels.numel())
        scheduler.step()
        test_acc = evaluate_accuracy(model, test_loader, device)
        epoch_metrics = {
            "epoch": epoch,
            "train_loss": total_loss / total,
            "train_acc": correct / total,
            "test_acc": test_acc,
            "lr": scheduler.get_last_lr()[0],
        }
        history.append(epoch_metrics)
        print(
            f"epoch={epoch:03d} train_loss={epoch_metrics['train_loss']:.4f} "
            f"train_acc={epoch_metrics['train_acc']:.4f} test_acc={test_acc:.4f}",
            flush=True,
        )

    metrics = {"history": history, "final": history[-1], "train_size": len(train_indices)}
    save_checkpoint(checkpoint_path, model=model, epoch=epochs, seed=seed, metrics=metrics)
    return {"model": model, "metrics": metrics}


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


def extract_logits_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, np.ndarray]:
    model.eval()
    logits_list = []
    features_list = []
    labels_list = []
    ids_list = []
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


def softmax_msp_score(logits: np.ndarray) -> np.ndarray:
    tensor = torch.from_numpy(logits)
    probs = torch.softmax(tensor, dim=1).numpy()
    return 1.0 - probs.max(axis=1)


def energy_score(logits: np.ndarray) -> np.ndarray:
    tensor = torch.from_numpy(logits)
    return (-torch.logsumexp(tensor, dim=1)).numpy()


def normalize_features(features: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return normalize_features_np(features, eps=eps)


def fit_knn(reference_features: np.ndarray, *, k: int, device: str = "cuda", batch_size: int = 4096) -> KNNFeatureIndex:
    return make_knn_index(reference_features, k=k, device=device, batch_size=batch_size)


def knn_feature_distance(index: KNNFeatureIndex, query_features: np.ndarray) -> np.ndarray:
    return kth_neighbor_distance(index, query_features)


class SVHNMatDataset(Dataset):
    def __init__(self, mat_path: str | Path, transform: transforms.Compose | None = None) -> None:
        self.mat_path = Path(mat_path)
        mat = loadmat(self.mat_path)
        self.data = np.transpose(mat["X"], (3, 0, 1, 2)).astype(np.uint8)
        labels = mat["y"].reshape(-1).astype(np.int64)
        labels[labels == 10] = 0
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return int(len(self.labels))

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = Image.fromarray(self.data[index])
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[index])


class FlatImageDataset(Dataset):
    def __init__(self, root: str | Path, transform: transforms.Compose | None = None) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Image directory does not exist: {self.root}")
        self.paths = sorted(
            path
            for path in self.root.iterdir()
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )
        if not self.paths:
            raise FileNotFoundError(f"No images found under {self.root}")
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = Image.open(self.paths[index]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, -1


def dtd_image_root(dtd_root: str | Path) -> Path:
    root = Path(dtd_root)
    if (root / "images").is_dir():
        return root / "images"
    return root


def resize_ood_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )


class LakeDataset(Dataset):
    def __init__(self, lake_df, cifar_test: Dataset, ood_dataset: Dataset, *, ood_dataset_name: str = "svhn_test") -> None:
        self.datasets = lake_df["dataset"].tolist()
        self.tensor_indices = lake_df["tensor_index"].astype(int).to_numpy()
        self.assigned_labels = lake_df["assigned_label"].astype(int).to_numpy()
        self.cifar_test = cifar_test
        self.ood_dataset = ood_dataset
        self.ood_dataset_name = ood_dataset_name

    def __len__(self) -> int:
        return int(len(self.tensor_indices))

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        dataset_name = self.datasets[index]
        tensor_index = int(self.tensor_indices[index])
        if dataset_name == "cifar10_test":
            image, _ = self.cifar_test[tensor_index]
        elif dataset_name == self.ood_dataset_name:
            image, _ = self.ood_dataset[tensor_index]
        else:
            raise ValueError(f"Unsupported lake dataset: {dataset_name}")
        return image, int(self.assigned_labels[index]), int(index)


def make_eval_loaders(
    *,
    cifar_root: str | Path,
    svhn_mat: str | Path,
    split: dict[str, Any],
    ood_pool: str = "svhn",
    dtd_root: str | Path | None = None,
    tinyimagenet_root: str | Path | None = None,
    cifar100_root: str | Path | None = None,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    calibration_limit: int | None = None,
    reference_limit: int | None = None,
) -> dict[str, Any]:
    transform = eval_transform()
    cifar_train = datasets.CIFAR10(root=str(cifar_root), train=True, download=False, transform=transform)
    cifar_test = datasets.CIFAR10(root=str(cifar_root), train=False, download=False, transform=transform)
    if ood_pool == "svhn":
        ood_dataset = SVHNMatDataset(svhn_mat, transform=transform)
        ood_dataset_name = "svhn_test"
    elif ood_pool == "dtd":
        if dtd_root is None:
            raise ValueError("dtd_root is required when ood_pool='dtd'")
        ood_dataset = datasets.ImageFolder(str(dtd_image_root(dtd_root)), transform=resize_ood_transform())
        ood_dataset_name = "dtd"
    elif ood_pool == "tinyimagenet":
        if tinyimagenet_root is None:
            raise ValueError("tinyimagenet_root is required when ood_pool='tinyimagenet'")
        ood_dataset = FlatImageDataset(tinyimagenet_root, transform=resize_ood_transform())
        ood_dataset_name = "tinyimagenet"
    elif ood_pool == "cifar100":
        if cifar100_root is None:
            raise ValueError("cifar100_root is required when ood_pool='cifar100'")
        ood_dataset = datasets.CIFAR100(root=str(cifar100_root), train=True, download=False, transform=transform)
        ood_dataset_name = "cifar100_train"
    else:
        raise ValueError(f"Unsupported OOD pool: {ood_pool}")

    calibration_indices = list(split["calibration_indices"])
    train_indices = list(split["train_indices"])
    if calibration_limit is not None:
        calibration_indices = calibration_indices[:calibration_limit]
    if reference_limit is not None:
        train_indices = train_indices[:reference_limit]

    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    return {
        "calibration": DataLoader(Subset(cifar_train, calibration_indices), **loader_kwargs),
        "reference": DataLoader(Subset(cifar_train, train_indices), **loader_kwargs),
        "cifar_test": cifar_test,
        "ood_dataset": ood_dataset,
        "ood_dataset_name": ood_dataset_name,
        "loader_kwargs": loader_kwargs,
    }
