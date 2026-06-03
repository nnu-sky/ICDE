"""Atomic source-batch scan statistics."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd


DEFAULT_THRESHOLDS = (0.001, 0.005, 0.01, 0.02, 0.05, 0.1)


def binomial_z_score(k: int, n: int, tau: float) -> float:
    denom = math.sqrt(n * tau * (1.0 - tau))
    if denom == 0.0:
        return 0.0
    return (k - n * tau) / denom


def _region_groups(df: pd.DataFrame) -> list[tuple[int, int, str, np.ndarray]]:
    groups: list[tuple[int, int, str, np.ndarray]] = []
    for (source_id, batch_id), subdf in df.groupby(["source_id", "batch_id"], sort=True):
        region = f"source_{int(source_id)}_batch_{int(batch_id)}"
        groups.append((int(source_id), int(batch_id), region, subdf.index.to_numpy()))
    return groups


def fixed_tail_z(
    p_values: np.ndarray,
    df: pd.DataFrame,
    *,
    tau: float = 0.05,
) -> pd.DataFrame:
    p_values = np.asarray(p_values)
    rows: list[dict[str, object]] = []
    for source_id, batch_id, region, idx in _region_groups(df):
        n = int(len(idx))
        k = int(np.sum(p_values[idx] <= tau))
        rows.append(
            {
                "source_id": source_id,
                "batch_id": batch_id,
                "region_id": region,
                "n": n,
                "k": k,
                "tail_fraction": k / n,
                "score": binomial_z_score(k, n, tau),
                "tau": tau,
                "best_tau": tau,
                "delta": (k / n) - tau,
            }
        )
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)


def scan_regions(
    p_values: np.ndarray,
    df: pd.DataFrame,
    *,
    thresholds: Iterable[float] = DEFAULT_THRESHOLDS,
) -> pd.DataFrame:
    p_values = np.asarray(p_values)
    thresholds = tuple(float(t) for t in thresholds)
    rows: list[dict[str, object]] = []
    for source_id, batch_id, region, idx in _region_groups(df):
        n = int(len(idx))
        best: dict[str, object] | None = None
        for tau in thresholds:
            k = int(np.sum(p_values[idx] <= tau))
            tail_fraction = k / n
            z = binomial_z_score(k, n, tau)
            row = {
                "source_id": source_id,
                "batch_id": batch_id,
                "region_id": region,
                "n": n,
                "k": k,
                "tail_fraction": tail_fraction,
                "score": z,
                "tau": tau,
                "best_tau": tau,
                "delta": tail_fraction - tau,
            }
            if best is None or z > float(best["score"]):
                best = row
        if best is not None:
            rows.append(best)
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)

