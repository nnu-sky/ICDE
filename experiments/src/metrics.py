"""Metrics for source-batch audit localization and cleaning utility."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .data_lake_simulator import contaminated_region_ids


FALSE_ALERT_COLUMNS = [
    "protocol",
    "scorer",
    "method",
    "num_regions",
    "max_risk_score",
    "alert_threshold",
    "threshold_note",
    "num_alerts",
    "false_alert_rate",
]


def attach_region_truth(lake_df: pd.DataFrame, region_scores: pd.DataFrame) -> pd.DataFrame:
    truth = (
        lake_df.groupby(["source_id", "batch_id"], as_index=False)
        .agg(contaminated_count=("is_contaminated", "sum"), n_records=("image_id", "size"))
    )
    truth["is_true_region"] = truth["contaminated_count"] > 0
    merged = region_scores.merge(truth, on=["source_id", "batch_id"], how="left")
    merged["contaminated_count"] = merged["contaminated_count"].fillna(0).astype(int)
    merged["n_records"] = merged["n_records"].fillna(0).astype(int)
    merged["is_true_region"] = merged["is_true_region"].fillna(False).astype(bool)
    return merged


def expected_root_hit(protocol: str, ranked: pd.DataFrame, top_k: int) -> float:
    if protocol == "P0":
        return math.nan
    top = ranked.head(top_k)
    if protocol == "P1":
        return float((top["source_id"] == 3).any())
    expected_regions = contaminated_region_ids(protocol)
    return float(top["region_id"].isin(expected_regions).any())


def evaluate_region_ranking(
    lake_df: pd.DataFrame,
    region_scores: pd.DataFrame,
    *,
    protocol: str,
) -> dict[str, float | int | str]:
    ranked = attach_region_truth(lake_df, region_scores).sort_values("score", ascending=False).reset_index(drop=True)
    y_true = ranked["is_true_region"].astype(int).to_numpy()
    y_score = ranked["score"].astype(float).to_numpy()
    positives = int(y_true.sum())
    k_eval = positives if positives > 0 else 0

    if positives > 0 and positives < len(y_true):
        region_auroc = float(roc_auc_score(y_true, y_score))
        region_auprc = float(average_precision_score(y_true, y_score))
    else:
        region_auroc = math.nan
        region_auprc = math.nan

    if k_eval > 0:
        top_k = ranked.head(k_eval)
        precision_at_k = float(top_k["is_true_region"].mean())
        recall_at_k = float(top_k["is_true_region"].sum() / positives)
        true_ranks = np.flatnonzero(y_true == 1) + 1
        best_true_rank = int(true_ranks.min())
    else:
        precision_at_k = math.nan
        recall_at_k = math.nan
        best_true_rank = -1

    return {
        "protocol": protocol,
        "scorer": str(ranked["scorer"].iloc[0]),
        "method": str(ranked["method"].iloc[0]),
        "num_regions": int(len(ranked)),
        "num_true_regions": positives,
        "region_auroc": region_auroc,
        "region_auprc": region_auprc,
        "precision_at_k_true": precision_at_k,
        "recall_at_k_true": recall_at_k,
        "top1_root_cause": expected_root_hit(protocol, ranked, 1),
        "top3_root_cause": expected_root_hit(protocol, ranked, 3),
        "best_true_region_rank": best_true_rank,
        "top_region_id": str(ranked["region_id"].iloc[0]),
        "top_region_score": float(ranked["score"].iloc[0]),
    }


def evaluate_cleaning(
    lake_df: pd.DataFrame,
    region_scores: pd.DataFrame,
    raw_scores: np.ndarray,
    *,
    protocol: str,
    budgets: tuple[float, ...] = (0.01, 0.02, 0.05),
) -> list[dict[str, float | int | str]]:
    ranked_regions = region_scores.sort_values("score", ascending=False).reset_index(drop=True)
    region_rank = {region_id: rank for rank, region_id in enumerate(ranked_regions["region_id"].tolist())}
    candidate_df = lake_df.copy()
    candidate_df["raw_score"] = raw_scores
    candidate_df["region_rank"] = candidate_df["cell_id"].map(region_rank).astype(int)
    candidate_df = candidate_df.sort_values(["region_rank", "raw_score"], ascending=[True, False]).reset_index(drop=True)
    total_contaminated = int(candidate_df["is_contaminated"].sum())
    rows: list[dict[str, float | int | str]] = []
    for budget_fraction in budgets:
        budget = max(1, int(round(len(candidate_df) * budget_fraction)))
        selected = candidate_df.head(budget)
        hits = int(selected["is_contaminated"].sum())
        rows.append(
            {
                "protocol": protocol,
                "scorer": str(region_scores["scorer"].iloc[0]),
                "method": str(region_scores["method"].iloc[0]),
                "budget_fraction": budget_fraction,
                "budget_samples": budget,
                "selected_contaminated": hits,
                "precision": hits / budget,
                "recall": hits / total_contaminated if total_contaminated else math.nan,
            }
        )
    return rows


def scorer_sanity(
    lake_df: pd.DataFrame,
    raw_scores: np.ndarray,
    *,
    protocol: str,
    scorer: str,
) -> dict[str, float | int | str]:
    labels = lake_df["is_contaminated"].astype(int).to_numpy()
    raw_scores = np.asarray(raw_scores)
    positives = int(labels.sum())
    if positives > 0 and positives < len(labels):
        sample_auroc = float(roc_auc_score(labels, raw_scores))
        sample_auprc = float(average_precision_score(labels, raw_scores))
    else:
        sample_auroc = math.nan
        sample_auprc = math.nan
    return {
        "protocol": protocol,
        "scorer": scorer,
        "num_samples": int(len(labels)),
        "num_contaminated": positives,
        "score_mean": float(np.mean(raw_scores)),
        "score_std": float(np.std(raw_scores)),
        "score_min": float(np.min(raw_scores)),
        "score_max": float(np.max(raw_scores)),
        "sample_auroc": sample_auroc,
        "sample_auprc": sample_auprc,
    }


def severity_correlation_rows(
    lake_df: pd.DataFrame,
    region_scores: pd.DataFrame,
    *,
    protocol: str,
) -> list[dict[str, float | int | str]]:
    if protocol not in {"P3", "P4"}:
        return []

    merged = attach_region_truth(lake_df, region_scores)
    merged["true_contamination_rate"] = merged["contaminated_count"] / merged["n_records"].replace(0, np.nan)
    rates = merged["true_contamination_rate"].astype(float)
    scores = merged["score"].astype(float)
    pearson = rates.corr(scores, method="pearson")
    spearman = rates.corr(scores, method="spearman")
    ranked = merged.sort_values("score", ascending=False).reset_index(drop=True)
    return [
        {
            "protocol": protocol,
            "scorer": str(region_scores["scorer"].iloc[0]),
            "method": str(region_scores["method"].iloc[0]),
            "num_regions": int(len(merged)),
            "rate_min": float(rates.min()),
            "rate_max": float(rates.max()),
            "pearson": float(pearson) if not pd.isna(pearson) else math.nan,
            "spearman": float(spearman) if not pd.isna(spearman) else math.nan,
            "top_region_id": str(ranked["region_id"].iloc[0]),
            "top_region_rate": float(ranked["true_contamination_rate"].iloc[0]),
            "top_region_score": float(ranked["score"].iloc[0]),
        }
    ]


def clean_false_alert_rows(
    region_scores_by_method: dict[str, pd.DataFrame],
    *,
    protocol: str = "P0",
    z_threshold: float = 3.0,
    scan_z_threshold: float = 5.0,
    tail_fraction_threshold: float = 0.10,
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for method, scores in region_scores_by_method.items():
        max_score = float(scores["score"].max())
        threshold = math.nan
        alerts = math.nan
        false_alert_rate = math.nan
        threshold_note = "not_calibrated"
        if method == "Ours-FixedTail-Z":
            threshold = z_threshold
            alerts = int((scores["score"].astype(float) >= z_threshold).sum())
            false_alert_rate = alerts / len(scores)
            threshold_note = "z>=3.0"
        elif method == "Ours-Scan":
            threshold = scan_z_threshold
            alerts = int((scores["score"].astype(float) >= scan_z_threshold).sum())
            false_alert_rate = alerts / len(scores)
            threshold_note = "scan_z>=5.0"
        elif method == "TailFraction":
            threshold = tail_fraction_threshold
            alerts = int((scores["score"].astype(float) >= tail_fraction_threshold).sum())
            false_alert_rate = alerts / len(scores)
            threshold_note = "tail_fraction>=0.10"
        rows.append(
            {
                "protocol": protocol,
                "scorer": str(scores["scorer"].iloc[0]),
                "method": method,
                "num_regions": int(len(scores)),
                "max_risk_score": max_score,
                "alert_threshold": threshold,
                "threshold_note": threshold_note,
                "num_alerts": alerts,
                "false_alert_rate": false_alert_rate,
            }
        )
    return rows
