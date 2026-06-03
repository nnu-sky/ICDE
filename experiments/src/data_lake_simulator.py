"""Deterministic CIFAR-10/OOD lake construction for the MVP."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PROTOCOL_OFFSETS = {"P0": 0, "P1": 1, "P2": 2, "P3": 3, "P4": 4}


@dataclass(frozen=True)
class LakeConfig:
    num_sources: int = 5
    num_batches: int = 10
    cell_size: int = 200
    seed: int = 3407
    lake_seed: int = 0
    num_classes: int = 10

    @property
    def total_samples(self) -> int:
        return self.num_sources * self.num_batches * self.cell_size


def create_cifar_train_calibration_split(
    output_path: str | Path,
    *,
    num_samples: int = 50_000,
    calibration_size: int = 5_000,
    seed: int = 3407,
) -> dict[str, list[int] | int]:
    """Create or load the deterministic 45k/5k CIFAR-10 split."""

    output_path = Path(output_path)
    if output_path.exists():
        with output_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    rng = np.random.default_rng(seed)
    indices = rng.permutation(num_samples)
    calibration_indices = np.sort(indices[:calibration_size]).astype(int)
    train_indices = np.sort(indices[calibration_size:]).astype(int)
    split = {
        "seed": seed,
        "num_samples": num_samples,
        "train_clean_model_size": int(num_samples - calibration_size),
        "calibration_id_size": calibration_size,
        "train_indices": train_indices.tolist(),
        "calibration_indices": calibration_indices.tolist(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(split, f)
    return split


def contamination_rate(protocol: str, source_id: int, batch_id: int) -> float:
    """Return the contamination proportion for one atomic source-batch cell."""

    if protocol == "P0":
        return 0.0
    if protocol == "P1":
        return 0.2 if source_id == 3 else 0.0
    if protocol == "P2":
        return 0.4 if source_id == 4 and batch_id == 7 else 0.0
    if protocol == "P3":
        if source_id != 2:
            return 0.0
        return {5: 0.05, 6: 0.10, 7: 0.20, 8: 0.30, 9: 0.30, 10: 0.30}.get(batch_id, 0.0)
    if protocol == "P4":
        return {1: 0.0, 2: 0.05, 3: 0.10, 4: 0.20, 5: 0.30}.get(source_id, 0.0)
    raise ValueError(f"Unsupported MVP protocol: {protocol}")


def contaminated_region_ids(protocol: str, config: LakeConfig = LakeConfig()) -> set[str]:
    region_ids: set[str] = set()
    for source_id in range(1, config.num_sources + 1):
        for batch_id in range(1, config.num_batches + 1):
            if contamination_rate(protocol, source_id, batch_id) > 0:
                region_ids.add(region_id(source_id, batch_id))
    return region_ids


def region_id(source_id: int, batch_id: int) -> str:
    return f"source_{source_id}_batch_{batch_id}"


def build_lake_dataframe(
    protocol: str,
    cifar_test_labels: Iterable[int],
    *,
    svhn_size: int | None = None,
    ood_size: int | None = None,
    ood_dataset: str = "svhn_test",
    contamination_type: str = "svhn",
    config: LakeConfig = LakeConfig(),
) -> pd.DataFrame:
    """Build deterministic lake records for the configured contamination protocol.

    The lake uses one-based source and batch ids to match the protocol text:
    source_3 is the P1 root cause and source_4 x batch_7 is the P2 cell.
    """

    if protocol not in PROTOCOL_OFFSETS:
        raise ValueError(f"Unsupported MVP protocol: {protocol}")

    cifar_test_labels = np.asarray(list(cifar_test_labels), dtype=np.int64)
    if len(cifar_test_labels) < config.total_samples:
        # Contaminated protocols replace some clean slots with OOD samples, but
        # P0 needs the full 10k CIFAR-10 test pool.
        min_needed = config.total_samples
        raise ValueError(f"Need at least {min_needed} CIFAR test samples, got {len(cifar_test_labels)}")

    rng = np.random.default_rng([config.lake_seed, PROTOCOL_OFFSETS[protocol]])
    clean_perm = rng.permutation(len(cifar_test_labels))
    if ood_size is None:
        if svhn_size is None:
            raise ValueError("Either ood_size or svhn_size must be provided")
        ood_size = svhn_size
    ood_perm = rng.permutation(ood_size)
    clean_cursor = 0
    ood_cursor = 0
    records: list[dict[str, object]] = []

    for source_id in range(1, config.num_sources + 1):
        for batch_id in range(1, config.num_batches + 1):
            pi = contamination_rate(protocol, source_id, batch_id)
            contaminated_count = int(round(pi * config.cell_size))
            contaminated_positions = set(
                rng.choice(config.cell_size, size=contaminated_count, replace=False).astype(int).tolist()
            )
            cell_region_id = region_id(source_id, batch_id)

            for within_cell_index in range(config.cell_size):
                is_contaminated = within_cell_index in contaminated_positions
                image_id = f"{protocol}_{source_id:02d}_{batch_id:02d}_{within_cell_index:03d}"
                if is_contaminated:
                    if ood_cursor >= len(ood_perm):
                        raise ValueError(f"Not enough {contamination_type} samples for {protocol}")
                    tensor_index = int(ood_perm[ood_cursor])
                    ood_cursor += 1
                    assigned_label = int(rng.integers(0, config.num_classes))
                    dataset = ood_dataset
                    row_contamination_type = contamination_type
                    true_region = cell_region_id
                else:
                    if clean_cursor >= len(clean_perm):
                        raise ValueError(f"Not enough CIFAR-10 test samples for {protocol}")
                    tensor_index = int(clean_perm[clean_cursor])
                    clean_cursor += 1
                    assigned_label = int(cifar_test_labels[tensor_index])
                    dataset = "cifar10_test"
                    row_contamination_type = "clean"
                    true_region = ""

                records.append(
                    {
                        "image_id": image_id,
                        "dataset": dataset,
                        "tensor_index": tensor_index,
                        "assigned_label": assigned_label,
                        "source_id": source_id,
                        "batch_id": batch_id,
                        "cell_id": cell_region_id,
                        "is_contaminated": bool(is_contaminated),
                        "contamination_type": row_contamination_type,
                        "true_region_id": true_region,
                        "protocol": protocol,
                    }
                )

    return pd.DataFrame.from_records(records)


def protocol_summary(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby(["protocol", "source_id", "batch_id", "cell_id"], as_index=False)
        .agg(n=("image_id", "size"), contaminated=("is_contaminated", "sum"))
        .sort_values(["protocol", "source_id", "batch_id"])
    )
    grouped["contamination_rate"] = grouped["contaminated"] / grouped["n"]
    return grouped


def lake_config_dict(config: LakeConfig) -> dict[str, int]:
    return asdict(config)
