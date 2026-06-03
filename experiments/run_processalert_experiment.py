#!/usr/bin/env python
"""Run ProcessAlert action and cost experiments from cached CIFAR-10 scores."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binom, hypergeom


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCORE_TABLE = (
    PROJECT_ROOT
    / "reports"
    / "diagnostic_score_distributions_cifar10_seed3407"
    / "tables"
    / "sample_scores_wide.csv"
)
DEFAULT_REFERENCE_TABLE = (
    PROJECT_ROOT
    / "reports"
    / "processalert_cifar10_calibration_reference_seed3407"
    / "tables"
    / "train_reference_scores.csv"
)
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "processalert_cifar10_all_ood_calref_alpha001_fixedbatch_seed3407"

POOL_NAMES = {
    "cifar100": "CIFAR-100",
    "tinyimagenet": "TinyImageNet",
    "mnist": "MNIST",
    "svhn": "SVHN",
    "dtd": "Textures/DTD",
    "places365": "Places365",
}
DEFAULT_OOD_POOLS = ["cifar100", "tinyimagenet", "mnist", "svhn", "dtd", "places365"]
DEFAULT_SCORERS = ["kNN", "Energy", "MSP"]
SIZE_MODES = ["equal", "unequal"]
PROTOCOLS = [
    "P0",
    "P1_scatter_40",
    "P1_scatter_50",
    "P1_scatter_80",
    "P1_scatter_100",
    "P1_scatter_200",
    "P1_scatter_400",
    "P2_source_10pct",
    "P2_source_20pct",
    "P3_batch_20pct",
    "P3_batch_40pct",
    "P4_persistent_5pct",
    "P4_persistent_10pct",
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


def load_upstream_score_metadata(score_table: Path, reference_table: Path) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    score_manifest = score_table.parent.parent / "run_manifest.json"
    if score_manifest.exists():
        upstream = json.loads(score_manifest.read_text(encoding="utf-8"))
        metadata["score_table_manifest"] = str(score_manifest)
        if "knn_k" in upstream:
            metadata["kNN"] = {
                "knn_k": upstream.get("knn_k"),
                "knn_score": upstream.get("knn_score"),
                "knn_batch_size": upstream.get("knn_batch_size"),
                "knn_device": upstream.get("knn_device"),
            }
    reference_manifest = reference_table.parent.parent / "run_manifest.json"
    if reference_manifest.exists():
        reference_upstream = json.loads(reference_manifest.read_text(encoding="utf-8"))
        metadata["reference_table_manifest"] = str(reference_manifest)
        if "kNN" in metadata and reference_upstream.get("knn_k") is not None:
            metadata["kNN"]["reference_knn_k"] = reference_upstream.get("knn_k")
            metadata["kNN"]["reference_knn_score"] = reference_upstream.get("knn_score")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-table", type=Path, default=DEFAULT_SCORE_TABLE)
    parser.add_argument("--reference-table", type=Path, default=DEFAULT_REFERENCE_TABLE)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--id-key", type=str, default="cifar10_clean")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--source-count", type=int, default=5)
    parser.add_argument("--batch-count", type=int, default=10)
    parser.add_argument("--size-modes", choices=SIZE_MODES, nargs="+", default=SIZE_MODES)
    parser.add_argument("--protocols", choices=PROTOCOLS, nargs="+", default=PROTOCOLS)
    parser.add_argument("--ood-pools", choices=DEFAULT_OOD_POOLS, nargs="+", default=DEFAULT_OOD_POOLS)
    parser.add_argument("--score-columns", choices=DEFAULT_SCORERS, nargs="+", default=DEFAULT_SCORERS)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--sample-budget", type=int, default=100)
    parser.add_argument("--audit-budget", type=int, default=20)
    parser.add_argument("--topk-trace-k", type=int, default=200)
    parser.add_argument("--c-img", type=float, default=1.0)
    parser.add_argument("--c-batch", type=float, default=20.0)
    parser.add_argument("--c-source", type=float, default=50.0)
    parser.add_argument("--c-clean", type=float, default=0.1)
    parser.add_argument("--c-bad", type=float, default=10.0)
    return parser.parse_args()


def stable_seed(base_seed: int, *parts: object) -> int:
    text = "::".join([str(base_seed), *[str(part) for part in parts]])
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def source_cell_sizes(source_count: int, batch_count: int, size_mode: str) -> list[int]:
    if size_mode == "equal":
        total = 10_000
        cell = total // (source_count * batch_count)
        return [cell] * source_count
    if source_count == 5:
        totals = [1000, 1500, 2000, 2500, 3000]
    else:
        weights = np.linspace(0.5, 1.5, source_count)
        totals_array = np.rint(weights / weights.sum() * 10_000).astype(int)
        totals_array[-1] += 10_000 - int(totals_array.sum())
        totals = totals_array.tolist()
    out = []
    for total in totals:
        if total % batch_count != 0:
            raise ValueError(f"source total {total} is not divisible by batch_count={batch_count}")
        out.append(total // batch_count)
    return out


def build_clean_window(
    clean_pool: pd.DataFrame,
    *,
    source_count: int,
    batch_count: int,
    size_mode: str,
    rng: np.random.Generator,
) -> pd.DataFrame:
    cell_sizes = source_cell_sizes(source_count, batch_count, size_mode)
    total = sum(cell_sizes) * batch_count
    if total > len(clean_pool):
        raise ValueError(f"Need {total} clean samples, found {len(clean_pool)}")
    clean = clean_pool.iloc[rng.permutation(len(clean_pool))[:total]].reset_index(drop=True)
    rows = []
    cursor = 0
    for source_idx, cell_size in enumerate(cell_sizes, start=1):
        for batch_idx in range(1, batch_count + 1):
            for within_cell in range(cell_size):
                item = clean.iloc[cursor]
                rows.append(
                    {
                        "window_index": cursor,
                        "source_idx": source_idx,
                        "batch_idx": batch_idx,
                        "source_id": f"source_{source_idx}",
                        "cell_id": f"source_{source_idx}_batch_{batch_idx}",
                        "within_cell": within_cell,
                        "dataset_key": "cifar10_clean",
                        "dataset_name": "CIFAR-10 clean",
                        "sample_id": item["sample_id"],
                        "is_contaminated": False,
                    }
                )
                cursor += 1
    return pd.DataFrame(rows)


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


def contamination_positions(lake: pd.DataFrame, protocol: str, rng: np.random.Generator) -> np.ndarray:
    if protocol == "P0":
        return np.array([], dtype=int)
    if protocol.startswith("P1_scatter_"):
        count = int(protocol.rsplit("_", 1)[1])
        return rng.choice(lake.index.to_numpy(), size=count, replace=False)
    if protocol == "P2_source_10pct":
        rate = 0.10
        return positions_by_source_rate(lake, source_idx=3, rate=rate, rng=rng)
    if protocol == "P2_source_20pct":
        rate = 0.20
        return positions_by_source_rate(lake, source_idx=3, rate=rate, rng=rng)
    if protocol == "P3_batch_20pct":
        return positions_by_cell_rate(lake, source_idx=4, batch_idx=7, rate=0.20, rng=rng)
    if protocol == "P3_batch_40pct":
        return positions_by_cell_rate(lake, source_idx=4, batch_idx=7, rate=0.40, rng=rng)
    if protocol == "P4_persistent_5pct":
        return positions_by_source_rate(lake, source_idx=3, rate=0.05, rng=rng)
    if protocol == "P4_persistent_10pct":
        return positions_by_source_rate(lake, source_idx=3, rate=0.10, rng=rng)
    raise ValueError(f"Unknown protocol: {protocol}")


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


def positions_by_source_rate(
    lake: pd.DataFrame,
    *,
    source_idx: int,
    rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    selected: list[int] = []
    for batch_idx in sorted(lake.loc[lake["source_idx"] == source_idx, "batch_idx"].unique()):
        candidates = lake.index[(lake["source_idx"] == source_idx) & (lake["batch_idx"] == batch_idx)].to_numpy()
        count = int(round(len(candidates) * rate))
        selected.extend(rng.choice(candidates, size=count, replace=False).tolist())
    return np.array(selected, dtype=int)


def contaminate_window(
    clean_window: pd.DataFrame,
    *,
    ood_pool: pd.DataFrame,
    pool_key: str,
    protocol: str,
    rng: np.random.Generator,
) -> pd.DataFrame:
    window = clean_window.copy(deep=True)
    selected = contamination_positions(window, protocol, rng)
    if len(selected) == 0:
        return window
    replace = len(selected) > len(ood_pool)
    ood_rows = ood_pool.iloc[rng.choice(len(ood_pool), size=len(selected), replace=replace)].reset_index(drop=True)
    window.loc[selected, "dataset_key"] = pool_key
    window.loc[selected, "dataset_name"] = POOL_NAMES[pool_key]
    window.loc[selected, "sample_id"] = ood_rows["sample_id"].to_numpy()
    window.loc[selected, "is_contaminated"] = True
    return window


def attach_scores(window: pd.DataFrame, score_lookup: pd.DataFrame, *, score_column: str, tail_threshold: float) -> pd.DataFrame:
    cols = ["dataset_key", "sample_id", score_column]
    merged = window.merge(score_lookup[cols], on=["dataset_key", "sample_id"], how="left", validate="many_to_one")
    if merged[score_column].isna().any():
        missing = merged[merged[score_column].isna()][["dataset_key", "sample_id"]].head()
        raise ValueError(f"Missing scores for rows:\n{missing}")
    merged = merged.rename(columns={score_column: "score"})
    merged["is_tail"] = merged["score"] >= tail_threshold
    return merged


def neg_log10(value: float) -> float:
    if value <= 0:
        return 300.0
    return min(-math.log10(value), 300.0)


def region_stats(window: pd.DataFrame, *, tau: float, alpha: float) -> pd.DataFrame:
    n_total = len(window)
    k_total = int(window["is_tail"].sum())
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
        p_b = float(binom.sf(c - 1, n, tau)) if c > 0 else 1.0
        p_h = float(hypergeom.sf(c - 1, n_total, n, k_total)) if c > 0 and k_total > 0 else 1.0
        binom_p.append(p_b)
        hyper_p.append(p_h)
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
    n_history_total = len(history)
    k_history_total = int(history["is_tail"].sum())
    grouped = (
        history.groupby(["source_idx", "source_id"], sort=True)
        .agg(n=("window_index", "size"), tail_count=("is_tail", "sum"), contamination_count=("is_contaminated", "sum"))
        .reset_index()
    )
    source_count = len(grouped)
    binom_p_values = []
    hypergeom_p_values = []
    for _, row in grouped.iterrows():
        c = int(row["tail_count"])
        n = int(row["n"])
        binom_p_values.append(float(binom.sf(c - 1, n, tau)) if c > 0 else 1.0)
        hypergeom_p_values.append(
            float(hypergeom.sf(c - 1, n_history_total, n, k_history_total))
            if c > 0 and k_history_total > 0
            else 1.0
        )
    grouped["binom_p"] = binom_p_values
    grouped["binom_p_corrected"] = np.minimum(1.0, grouped["binom_p"] * source_count)
    grouped["hypergeom_p"] = hypergeom_p_values
    grouped["hypergeom_p_corrected"] = np.minimum(1.0, grouped["hypergeom_p"] * source_count)
    grouped["source_strict_pass"] = (grouped["binom_p_corrected"] <= alpha) & (
        grouped["hypergeom_p_corrected"] <= alpha
    )
    return grouped


def top_region(regions: pd.DataFrame, score_col: str) -> str:
    ordered = regions.sort_values([score_col, "cell_id"], ascending=[False, True])
    return str(ordered.iloc[0]["cell_id"])


def evaluate_action(
    window: pd.DataFrame,
    *,
    method: str,
    action: str,
    selected_cell_ids: list[str] | None,
    selected_source_ids: list[str] | None,
    sample_budget: int,
    audit_budget: int,
    costs: dict[str, float],
) -> dict[str, Any]:
    selected_cell_ids = selected_cell_ids or []
    selected_source_ids = selected_source_ids or []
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
    seed: int,
) -> float:
    rng = np.random.default_rng(seed)
    cell_sizes = source_cell_sizes(source_count, batch_count, size_mode)
    total = sum(cell_sizes) * batch_count
    if total <= len(calibration_scores):
        values = calibration_scores[rng.permutation(len(calibration_scores))[:total]]
    else:
        values = calibration_scores[rng.choice(len(calibration_scores), size=total, replace=True)]
    cell_means: list[float] = []
    cursor = 0
    for cell_size in cell_sizes:
        for _ in range(batch_count):
            cell_values = values[cursor : cursor + cell_size]
            cell_means.append(float(cell_values.mean()))
            cursor += cell_size
    return float(max(cell_means))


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


def write_report(report_dir: Path, manifest: dict[str, Any], action_summary: pd.DataFrame, false_summary: pd.DataFrame) -> None:
    selected = action_summary[
        (action_summary["score_column"] == "kNN")
        & (action_summary["method"].isin(["AcceptAll", "GlobalCleanTopB", "BinomialBurden", "HypergeomConcentration", "ProcessAlert"]))
    ].copy()
    fields = [
        "method",
        "target_action_accuracy",
        "action_accuracy",
        "mean_total_cost",
        "mean_accepted_polluted_images",
        "mean_blocked_polluted_images",
        "mean_delayed_clean_images",
    ]
    lines = [
        "# ProcessAlert CIFAR-10 All-OOD Action Experiment",
        "",
        "Date: 2026-05-21",
        "",
        "## Scope",
        "",
        "- ID: CIFAR-10",
        "- Incoming-window clean pool: CIFAR-10 official test split scores",
        f"- Clean-tail reference table: `{manifest['reference_table']}`",
        "- OOD pools: " + ", ".join(manifest["ood_pools"]),
        "- Source-size modes: equal and unequal",
        "- Scorers: " + ", ".join(manifest["score_columns"]),
        f"- Protocol family: `{manifest['protocol_family']}`",
        "- No model retraining and no multi-seed run",
        "",
        "This report evaluates ProcessAlert as an action-and-cost data ingestion policy, not as a new OOD detector.",
        "",
        "## Selected kNN Summary",
        "",
    ]
    if selected.empty:
        lines.append("No selected kNN summary rows.")
    else:
        grouped = selected.sort_values(["target_action_accuracy", "mean_total_cost"], ascending=[False, True])
        tmp_path = report_dir / "tables" / "_selected_knn_summary.md"
        write_markdown_table(tmp_path, grouped, fields)
        lines.extend(tmp_path.read_text(encoding="utf-8").splitlines())
    lines.extend(["", "## P0/P1 Control Behavior", ""])
    if false_summary.empty:
        lines.append("No false-alert summary rows.")
    else:
        tmp_path = report_dir / "tables" / "_false_process_alert_summary.md"
        write_markdown_table(
            tmp_path,
            false_summary.sort_values(["score_column", "method"]),
            ["score_column", "method", "clean_false_action_rate", "p1_false_process_alert_rate", "rows"],
        )
        lines.extend(tmp_path.read_text(encoding="utf-8").splitlines())
    lines.extend(
        [
            "",
            "## Interpretation Boundary",
            "",
            "- Tail samples are observable abnormal-tail samples, not known polluted samples.",
            "- Cost uses fixed default coefficients from the manifest; cost sensitivity is a follow-up experiment.",
            "- Batch quarantine first audits the top-h images in the selected batch; the batch is delayed only if that audit finds pollution.",
            "- Source strictness means future batches from that source are inspected before acceptance; it is not source deletion.",
            "- Results are controlled synthetic-provenance experiments, not production data-lake evidence.",
            "",
            "## Manifest",
            "",
            f"- tau: `{manifest['tau']}`",
            f"- alpha: `{manifest['alpha']}`",
            f"- sample_budget: `{manifest['sample_budget']}`",
            f"- audit_budget: `{manifest['audit_budget']}`",
            f"- elapsed_seconds: `{manifest['elapsed_seconds']:.1f}`",
        ]
    )
    (report_dir / "first_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    start = time.time()
    args.report_dir.mkdir(parents=True, exist_ok=True)
    table_dir = args.report_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    scores = pd.read_csv(args.score_table, low_memory=False)
    reference = pd.read_csv(args.reference_table, low_memory=False)
    required = {"dataset_key", "sample_id", *args.score_columns}
    missing = sorted(required - set(scores.columns))
    if missing:
        raise ValueError(f"Score table missing columns: {missing}")
    missing_ref = sorted(set(args.score_columns) - set(reference.columns))
    if missing_ref:
        raise ValueError(f"Reference table missing columns: {missing_ref}")
    clean_pool = scores[scores["dataset_key"] == args.id_key].reset_index(drop=True)
    pool_frames = {pool: scores[scores["dataset_key"] == pool].reset_index(drop=True) for pool in args.ood_pools}
    empty_pools = [pool for pool, frame in pool_frames.items() if frame.empty]
    if empty_pools:
        raise ValueError(f"Missing OOD pools in score table: {empty_pools}")

    costs = {
        "c_img": args.c_img,
        "c_batch": args.c_batch,
        "c_source": args.c_source,
        "c_clean": args.c_clean,
        "c_bad": args.c_bad,
    }
    action_rows: list[dict[str, Any]] = []
    region_rows: list[pd.DataFrame] = []
    source_history_rows: list[pd.DataFrame] = []
    protocol_rows: list[dict[str, Any]] = []

    tail_thresholds = {
        score_column: float(np.quantile(reference[score_column].to_numpy(dtype=float), 1.0 - args.tau))
        for score_column in args.score_columns
    }
    score_lookups = {
        score_column: scores[["dataset_key", "sample_id", score_column]].copy() for score_column in args.score_columns
    }
    for size_mode in args.size_modes:
        clean_rng = np.random.default_rng(stable_seed(args.seed, "clean", size_mode))
        clean_window = build_clean_window(
            clean_pool,
            source_count=args.source_count,
            batch_count=args.batch_count,
            size_mode=size_mode,
            rng=clean_rng,
        )
        mean_thresholds = {
            score_column: mean_score_threshold_from_calibration(
                reference[score_column].to_numpy(dtype=float),
                source_count=args.source_count,
                batch_count=args.batch_count,
                size_mode=size_mode,
                seed=stable_seed(args.seed, "mean_threshold", size_mode, score_column),
            )
            for score_column in args.score_columns
        }
        for pool_key, ood_pool in pool_frames.items():
            for protocol in args.protocols:
                rng = np.random.default_rng(stable_seed(args.seed, size_mode, pool_key, protocol))
                base_window = contaminate_window(
                    clean_window,
                    ood_pool=ood_pool,
                    pool_key=pool_key,
                    protocol=protocol,
                    rng=rng,
                )
                base_metadata = {
                    "ood_key": pool_key,
                    "ood_pool": POOL_NAMES[pool_key],
                    "size_mode": size_mode,
                    "protocol": protocol,
                    "expected_action": protocol_expected_action(protocol),
                    "total_samples": len(base_window),
                    "contaminated_samples": int(base_window["is_contaminated"].sum()),
                }
                protocol_rows.append(base_metadata)
                for score_column in args.score_columns:
                    tail_threshold = tail_thresholds[score_column]
                    window = attach_scores(
                        base_window,
                        score_lookups[score_column],
                        score_column=score_column,
                        tail_threshold=tail_threshold,
                    )
                    regions = region_stats(window, tau=args.tau, alpha=args.alpha)
                    history = source_history_stats(window, tau=args.tau, alpha=args.alpha)
                    n_total = len(window)
                    k_total = int(window["is_tail"].sum())
                    global_p = float(binom.sf(k_total - 1, n_total, args.tau)) if k_total > 0 else 1.0
                    metadata = {
                        "score_column": score_column,
                        **base_metadata,
                        "tail_threshold": tail_threshold,
                        "global_tail_count": k_total,
                        "global_burden_p": global_p,
                    }
                    region_copy = regions.copy()
                    history_copy = history.copy()
                    for key, value in metadata.items():
                        region_copy[key] = value
                        history_copy[key] = value
                    region_rows.append(region_copy)
                    source_history_rows.append(history_copy)
                    for method in METHODS:
                        action, cells, sources = method_action(
                            method,
                            window,
                            regions,
                            history,
                            tau=args.tau,
                            alpha=args.alpha,
                            global_p=global_p,
                            mean_threshold=mean_thresholds[score_column],
                            topk_trace_k=args.topk_trace_k,
                        )
                        evaluated = evaluate_action(
                            window,
                            method=method,
                            action=action,
                            selected_cell_ids=cells,
                            selected_source_ids=sources,
                            sample_budget=args.sample_budget,
                            audit_budget=args.audit_budget,
                            costs=costs,
                        )
                        target_ok = target_correct(protocol, action, cells, sources)
                        action_rows.append(
                            {
                                **metadata,
                                **evaluated,
                                "action_correct": action == metadata["expected_action"],
                                "target_correct": target_ok,
                                "action_and_target_correct": (action == metadata["expected_action"]) and target_ok,
                                "false_process_alert": protocol.startswith("P1_")
                                and action in {"batch_quarantine", "source_strict"},
                                "clean_false_action": protocol == "P0" and action != "accept",
                            }
                        )

    actions = pd.DataFrame(action_rows)
    protocols = pd.DataFrame(protocol_rows)
    regions_all = pd.concat(region_rows, ignore_index=True)
    source_history_all = pd.concat(source_history_rows, ignore_index=True)
    actions.to_csv(table_dir / "action_costs.csv", index=False)
    protocols.to_csv(table_dir / "protocol_summary.csv", index=False)
    regions_all.to_csv(table_dir / "region_stats.csv", index=False)
    source_history_all.to_csv(table_dir / "source_history_stats.csv", index=False)
    action_summary = (
        actions.groupby(["score_column", "method"], as_index=False)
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
        .sort_values(["score_column", "target_action_accuracy", "mean_total_cost"], ascending=[True, False, True])
    )
    control_rows = actions[(actions["protocol"] == "P0") | (actions["protocol"].str.startswith("P1_"))].copy()
    false_summary_rows = []
    for keys, group in control_rows.groupby(["score_column", "method"], sort=True):
        p0 = group[group["protocol"] == "P0"]
        p1 = group[group["protocol"].str.startswith("P1_")]
        false_summary_rows.append(
            {
                "score_column": keys[0],
                "method": keys[1],
                "clean_false_action_rate": float(p0["clean_false_action"].mean()) if not p0.empty else float("nan"),
                "p1_false_process_alert_rate": float(p1["false_process_alert"].mean()) if not p1.empty else float("nan"),
                "rows": len(group),
            }
        )
    false_summary = pd.DataFrame(false_summary_rows)
    source_strict = actions[actions["action"] == "source_strict"].copy()
    action_summary.to_csv(table_dir / "action_summary.csv", index=False)
    false_summary.to_csv(table_dir / "false_process_alert_summary.csv", index=False)
    source_strict.to_csv(table_dir / "source_strict_actions.csv", index=False)
    write_markdown_table(
        table_dir / "action_summary.md",
        action_summary,
        [
            "score_column",
            "method",
            "target_action_accuracy",
            "action_accuracy",
            "mean_total_cost",
            "mean_checked_images",
            "mean_checked_polluted_images",
            "mean_quarantined_batches",
            "mean_strict_sources",
            "mean_accepted_polluted_images",
            "mean_blocked_polluted_images",
            "mean_delayed_clean_images",
        ],
    )
    write_markdown_table(
        table_dir / "false_process_alert_summary.md",
        false_summary,
        ["score_column", "method", "clean_false_action_rate", "p1_false_process_alert_rate", "rows"],
    )
    manifest = {
        "script": "experiments/run_processalert_experiment.py",
        "protocol_family": "processalert_v1",
        "score_table": str(args.score_table),
        "reference_table": str(args.reference_table),
        "report_dir": str(args.report_dir),
        "seed": args.seed,
        "id_key": args.id_key,
        "ood_pools": args.ood_pools,
        "score_columns": args.score_columns,
        "score_metadata": load_upstream_score_metadata(args.score_table, args.reference_table),
        "size_modes": args.size_modes,
        "protocols": args.protocols,
        "tau": args.tau,
        "alpha": args.alpha,
        "sample_budget": args.sample_budget,
        "audit_budget": args.audit_budget,
        "topk_trace_k": args.topk_trace_k,
        "costs": costs,
        "elapsed_seconds": time.time() - start,
    }
    (args.report_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_report(args.report_dir, manifest, action_summary, false_summary)


if __name__ == "__main__":
    main()
