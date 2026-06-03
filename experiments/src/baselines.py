"""Region-level baselines and scan-method wrappers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .region_scan import DEFAULT_THRESHOLDS, fixed_tail_z, scan_regions


AUDIT_METHODS = (
    "RandomRegion",
    "MeanScore",
    "MaxScore",
    "TopSampleCount",
    "TailFraction",
    "Ours-FixedTail-Z",
    "Ours-Scan",
)


def _region_rows(df: pd.DataFrame) -> list[tuple[int, int, str, np.ndarray]]:
    rows: list[tuple[int, int, str, np.ndarray]] = []
    for (source_id, batch_id), subdf in df.groupby(["source_id", "batch_id"], sort=True):
        region = f"source_{int(source_id)}_batch_{int(batch_id)}"
        rows.append((int(source_id), int(batch_id), region, subdf.index.to_numpy()))
    return rows


def _frame_from_scores(rows: list[dict[str, object]], method: str, scorer: str) -> pd.DataFrame:
    out = pd.DataFrame(rows)
    out["method"] = method
    out["scorer"] = scorer
    return out.sort_values("score", ascending=False).reset_index(drop=True)


def random_region_scores(df: pd.DataFrame, *, seed: int, scorer: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for source_id, batch_id, region, idx in _region_rows(df):
        rows.append(
            {
                "source_id": source_id,
                "batch_id": batch_id,
                "region_id": region,
                "n": int(len(idx)),
                "score": float(rng.random()),
            }
        )
    return _frame_from_scores(rows, "RandomRegion", scorer)


def mean_score(df: pd.DataFrame, raw_scores: np.ndarray, *, scorer: str) -> pd.DataFrame:
    rows = []
    for source_id, batch_id, region, idx in _region_rows(df):
        rows.append(
            {
                "source_id": source_id,
                "batch_id": batch_id,
                "region_id": region,
                "n": int(len(idx)),
                "score": float(np.mean(raw_scores[idx])),
            }
        )
    return _frame_from_scores(rows, "MeanScore", scorer)


def max_score(df: pd.DataFrame, raw_scores: np.ndarray, *, scorer: str) -> pd.DataFrame:
    rows = []
    for source_id, batch_id, region, idx in _region_rows(df):
        rows.append(
            {
                "source_id": source_id,
                "batch_id": batch_id,
                "region_id": region,
                "n": int(len(idx)),
                "score": float(np.max(raw_scores[idx])),
            }
        )
    return _frame_from_scores(rows, "MaxScore", scorer)


def top_sample_count(
    df: pd.DataFrame,
    raw_scores: np.ndarray,
    *,
    scorer: str,
    top_fraction: float = 0.05,
) -> pd.DataFrame:
    top_n = int(np.ceil(len(raw_scores) * top_fraction))
    top_indices = set(np.argsort(raw_scores)[-top_n:].astype(int).tolist())
    rows = []
    for source_id, batch_id, region, idx in _region_rows(df):
        count = sum(int(i) in top_indices for i in idx)
        rows.append(
            {
                "source_id": source_id,
                "batch_id": batch_id,
                "region_id": region,
                "n": int(len(idx)),
                "top_fraction": top_fraction,
                "score": int(count),
            }
        )
    return _frame_from_scores(rows, "TopSampleCount", scorer)


def tail_fraction(
    df: pd.DataFrame,
    p_values: np.ndarray,
    *,
    scorer: str,
    tau: float = 0.05,
) -> pd.DataFrame:
    rows = []
    for source_id, batch_id, region, idx in _region_rows(df):
        count = int(np.sum(p_values[idx] <= tau))
        n = int(len(idx))
        rows.append(
            {
                "source_id": source_id,
                "batch_id": batch_id,
                "region_id": region,
                "n": n,
                "k": count,
                "tau": tau,
                "score": count / n,
            }
        )
    return _frame_from_scores(rows, "TailFraction", scorer)


def run_all_audits(
    df: pd.DataFrame,
    raw_scores: np.ndarray,
    p_values: np.ndarray,
    *,
    scorer: str,
    seed: int,
    fixed_tau: float = 0.05,
    scan_thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    top_fraction: float = 0.05,
) -> dict[str, pd.DataFrame]:
    outputs = {
        "RandomRegion": random_region_scores(df, seed=seed, scorer=scorer),
        "MeanScore": mean_score(df, raw_scores, scorer=scorer),
        "MaxScore": max_score(df, raw_scores, scorer=scorer),
        "TopSampleCount": top_sample_count(df, raw_scores, scorer=scorer, top_fraction=top_fraction),
        "TailFraction": tail_fraction(df, p_values, scorer=scorer, tau=fixed_tau),
    }
    fixed = fixed_tail_z(p_values, df, tau=fixed_tau)
    fixed["method"] = "Ours-FixedTail-Z"
    fixed["scorer"] = scorer
    outputs["Ours-FixedTail-Z"] = fixed.sort_values("score", ascending=False).reset_index(drop=True)

    scan = scan_regions(p_values, df, thresholds=scan_thresholds)
    scan["method"] = "Ours-Scan"
    scan["scorer"] = scorer
    outputs["Ours-Scan"] = scan.sort_values("score", ascending=False).reset_index(drop=True)
    return outputs

