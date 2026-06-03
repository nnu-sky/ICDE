#!/usr/bin/env python
"""Build downstream scenario matrix and a mixed temporal action/cost scenario."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binom, hypergeom

import run_processalert_experiment as base


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLOSURE_DIR = PROJECT_ROOT / "reports" / "processalert_downstream_closure_seed3407"
DEFAULT_SCORE_TABLE = (
    PROJECT_ROOT / "reports" / "diagnostic_score_distributions_cifar100_seed3407" / "tables" / "sample_scores_wide.csv"
)
DEFAULT_REFERENCE_TABLE = (
    PROJECT_ROOT
    / "reports"
    / "processalert_cifar100_calibration_reference_seed3407"
    / "tables"
    / "train_reference_scores.csv"
)
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "processalert_cifar100_downstream_matrix_mixed_seed3407"

MIXED_METHODS = [
    "AcceptAll",
    "GlobalTopB",
    "TopKTraceCount",
    "MeanScoreThreshold",
    "TailFraction",
    "BinomialBurden",
    "HypergeomConcentration",
    "DualAudit",
    "ProcessAlert",
    "FullReview",
]
OOD_NAMES = {
    "tinyimagenet": "TinyImageNet",
    "dtd": "Textures/DTD",
    "cifar10": "CIFAR-10",
    "places365": "Places365",
}
COSTS = {"c_img": 1.0, "c_batch": 20.0, "c_source": 50.0, "c_clean": 0.1, "c_bad": 10.0}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closure-dir", type=Path, default=DEFAULT_CLOSURE_DIR)
    parser.add_argument("--score-table", type=Path, default=DEFAULT_SCORE_TABLE)
    parser.add_argument("--reference-table", type=Path, default=DEFAULT_REFERENCE_TABLE)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--id-key", type=str, default="cifar100_clean")
    parser.add_argument("--score-column", type=str, default="kNN")
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--source-count", type=int, default=5)
    parser.add_argument("--batch-count", type=int, default=10)
    parser.add_argument("--sample-budget", type=int, default=100)
    parser.add_argument("--audit-budget", type=int, default=20)
    parser.add_argument("--topk-trace-k", type=int, default=200)
    parser.add_argument("--max-cells", type=int, default=5)
    return parser.parse_args()


def markdown_value(value: Any) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value).replace("|", "\\|")


def frame_to_markdown(frame: pd.DataFrame, max_rows: int | None = None) -> str:
    shown = frame if max_rows is None else frame.head(max_rows)
    fields = [str(col) for col in shown.columns]
    lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join("---" for _ in fields) + " |"]
    for _, row in shown.iterrows():
        lines.append("| " + " | ".join(markdown_value(row[col]) for col in shown.columns) + " |")
    return "\n".join(lines)


def write_markdown(path: Path, frame: pd.DataFrame, max_rows: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(frame_to_markdown(frame, max_rows=max_rows) + "\n", encoding="utf-8")


def load_downstream_matrix(closure_dir: Path) -> pd.DataFrame:
    path = closure_dir / "tables" / "downstream_scenario_matrix.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    keep = [
        "CIFAR-100 + TinyImageNet bad source 40%",
        "CIFAR-100 + TinyImageNet bad source 20%",
        "CIFAR-100 + TinyImageNet random scatter",
        "CIFAR-100 + TinyImageNet bad batch 80%",
        "CIFAR-100 + DTD bad source",
        "CIFAR-100 + Places365 bad source",
    ]
    role_order = {name: index for index, name in enumerate(keep)}
    out = frame[frame["scenario"].isin(keep)].copy()
    out["paper_role_order"] = out["scenario"].map(role_order)
    return out.sort_values("paper_role_order").reset_index(drop=True)


def clean_window(scores: pd.DataFrame, args: argparse.Namespace, size_mode: str) -> pd.DataFrame:
    clean_pool = scores[scores["dataset_key"] == args.id_key].reset_index(drop=True)
    rng = np.random.default_rng(base.stable_seed(args.seed, "mixed_temporal", size_mode, "clean"))
    window = base.build_clean_window(
        clean_pool,
        source_count=args.source_count,
        batch_count=args.batch_count,
        size_mode=size_mode,
        rng=rng,
    )
    window["dataset_key"] = args.id_key
    window["dataset_name"] = "CIFAR-100 clean"
    window["time_phase"] = np.where(window["batch_idx"] <= 5, "history", "future")
    window["is_history"] = window["batch_idx"] <= 5
    window["is_future"] = window["batch_idx"] > 5
    window["contamination_component"] = "clean"
    return window


def choose_positions(
    candidates: pd.Index,
    *,
    count: int,
    rng: np.random.Generator,
    used: set[int],
) -> list[int]:
    available = np.asarray([int(idx) for idx in candidates if int(idx) not in used], dtype=int)
    if count > len(available):
        raise ValueError(f"Need {count} positions but only {len(available)} are available")
    selected = rng.choice(available, size=count, replace=False).astype(int).tolist()
    used.update(selected)
    return selected


def assign_ood(
    window: pd.DataFrame,
    *,
    positions: list[int],
    pool_key: str,
    component: str,
    pool: pd.DataFrame,
    rng: np.random.Generator,
) -> None:
    replace = len(positions) > len(pool)
    rows = pool.iloc[rng.choice(len(pool), size=len(positions), replace=replace)].reset_index(drop=True)
    window.loc[positions, "dataset_key"] = pool_key
    window.loc[positions, "dataset_name"] = OOD_NAMES[pool_key]
    window.loc[positions, "sample_id"] = rows["sample_id"].to_numpy()
    window.loc[positions, "is_contaminated"] = True
    window.loc[positions, "contamination_component"] = component


def contaminate_mixed_window(
    window: pd.DataFrame,
    pools: dict[str, pd.DataFrame],
    *,
    args: argparse.Namespace,
    size_mode: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(base.stable_seed(args.seed, "mixed_temporal", size_mode, "contamination"))
    out = window.copy(deep=True)
    out["is_contaminated"] = False
    used: set[int] = set()
    events: list[dict[str, Any]] = []

    def add_event(component: str, pool_key: str, positions: list[int]) -> None:
        assign_ood(out, positions=positions, pool_key=pool_key, component=component, pool=pools[pool_key], rng=rng)
        part = out.loc[positions]
        events.append(
            {
                "component": component,
                "pool_key": pool_key,
                "ood_pool": OOD_NAMES[pool_key],
                "positions": len(positions),
                "history_polluted": int(part["is_history"].sum()),
                "future_polluted": int(part["is_future"].sum()),
                "source_ids": ",".join(sorted(part["source_id"].unique().tolist())),
                "cell_ids": ",".join(sorted(part["cell_id"].unique().tolist())[:8]),
            }
        )

    source3 = out.index[out["source_id"] == "source_3"]
    source3_positions: list[int] = []
    for batch_idx in sorted(out.loc[source3, "batch_idx"].unique()):
        cell = out.index[(out["source_id"] == "source_3") & (out["batch_idx"] == batch_idx)]
        source3_positions.extend(choose_positions(cell, count=int(round(len(cell) * 0.40)), rng=rng, used=used))
    add_event("bad_source_source3_40pct", "tinyimagenet", source3_positions)

    batch_cell = out.index[(out["source_id"] == "source_4") & (out["batch_idx"] == 7)]
    batch_positions = choose_positions(batch_cell, count=int(round(len(batch_cell) * 0.80)), rng=rng, used=used)
    add_event("bad_batch_source4_batch7_80pct", "dtd", batch_positions)

    source5_positions: list[int] = []
    source5 = out.index[out["source_id"] == "source_5"]
    for batch_idx in sorted(out.loc[source5, "batch_idx"].unique()):
        cell = out.index[(out["source_id"] == "source_5") & (out["batch_idx"] == batch_idx)]
        source5_positions.extend(choose_positions(cell, count=int(round(len(cell) * 0.05)), rng=rng, used=used))
    add_event("low_rate_persistent_source5_5pct", "cifar10", source5_positions)

    background = out.index[
        (out["is_future"])
        & (out["source_id"].isin(["source_1", "source_2"]))
        & (~out.index.isin(list(used)))
    ]
    scatter_positions = choose_positions(background, count=80, rng=rng, used=used)
    add_event("future_random_scatter_80", "places365", scatter_positions)
    return out, pd.DataFrame(events)


def attach_scores(window: pd.DataFrame, scores: pd.DataFrame, reference: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    threshold = float(np.quantile(reference[args.score_column].to_numpy(dtype=float), 1.0 - args.tau))
    merged = base.attach_scores(
        window,
        scores[["dataset_key", "sample_id", args.score_column]].copy(),
        score_column=args.score_column,
        tail_threshold=threshold,
    )
    merged["is_history"] = merged["batch_idx"] <= 5
    merged["is_future"] = merged["batch_idx"] > 5
    return merged


def source_history_stats(window: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    history = window[window["is_history"]]
    total_n = len(history)
    total_tail = int(history["is_tail"].sum())
    grouped = (
        history.groupby(["source_idx", "source_id"], sort=True)
        .agg(
            n=("window_index", "size"),
            tail_count=("is_tail", "sum"),
            contamination_count=("is_contaminated", "sum"),
            mean_score=("score", "mean"),
        )
        .reset_index()
    )
    count = len(grouped)
    binom_ps = []
    hyper_ps = []
    for _, row in grouped.iterrows():
        tails = int(row["tail_count"])
        n = int(row["n"])
        binom_ps.append(float(binom.sf(tails - 1, n, args.tau)) if tails > 0 else 1.0)
        hyper_ps.append(float(hypergeom.sf(tails - 1, total_n, n, total_tail)) if tails > 0 and total_tail > 0 else 1.0)
    grouped["tail_fraction"] = grouped["tail_count"] / grouped["n"]
    grouped["binom_p_corrected"] = np.minimum(1.0, np.asarray(binom_ps) * max(count, 1))
    grouped["hypergeom_p_corrected"] = np.minimum(1.0, np.asarray(hyper_ps) * max(count, 1))
    grouped["dual_pass"] = (grouped["binom_p_corrected"] <= args.alpha) & (
        grouped["hypergeom_p_corrected"] <= args.alpha
    )
    return grouped


def future_region_stats(window: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    future = window[window["is_future"]]
    total_n = len(future)
    total_tail = int(future["is_tail"].sum())
    grouped = (
        future.groupby(["source_idx", "batch_idx", "source_id", "cell_id"], sort=True)
        .agg(
            n=("window_index", "size"),
            tail_count=("is_tail", "sum"),
            contamination_count=("is_contaminated", "sum"),
            mean_score=("score", "mean"),
        )
        .reset_index()
    )
    count = len(grouped)
    binom_ps = []
    hyper_ps = []
    for _, row in grouped.iterrows():
        tails = int(row["tail_count"])
        n = int(row["n"])
        binom_ps.append(float(binom.sf(tails - 1, n, args.tau)) if tails > 0 else 1.0)
        hyper_ps.append(float(hypergeom.sf(tails - 1, total_n, n, total_tail)) if tails > 0 and total_tail > 0 else 1.0)
    grouped["tail_fraction"] = grouped["tail_count"] / grouped["n"]
    grouped["binom_p_corrected"] = np.minimum(1.0, np.asarray(binom_ps) * max(count, 1))
    grouped["hypergeom_p_corrected"] = np.minimum(1.0, np.asarray(hyper_ps) * max(count, 1))
    grouped["dual_pass"] = (grouped["binom_p_corrected"] <= args.alpha) & (
        grouped["hypergeom_p_corrected"] <= args.alpha
    )
    return grouped


def select_actions(
    method: str,
    window: pd.DataFrame,
    history: pd.DataFrame,
    regions: pd.DataFrame,
    mean_threshold: float,
    args: argparse.Namespace,
) -> dict[str, Any]:
    future = window[window["is_future"]]
    global_tail = int(future["is_tail"].sum())
    global_p = float(binom.sf(global_tail - 1, len(future), args.tau)) if global_tail > 0 else 1.0
    selected_sources: list[str] = []
    selected_cells: list[str] = []
    sample_cleaning = False

    if method == "AcceptAll":
        pass
    elif method == "GlobalTopB":
        sample_cleaning = True
    elif method == "TopKTraceCount":
        top = future.sort_values(["score", "window_index"], ascending=[False, True]).head(args.topk_trace_k)
        selected_cells = top["cell_id"].value_counts().head(args.max_cells).index.astype(str).tolist()
    elif method == "MeanScoreThreshold":
        cells = regions[regions["mean_score"] > mean_threshold].sort_values(["mean_score", "cell_id"], ascending=[False, True])
        selected_cells = cells["cell_id"].head(args.max_cells).astype(str).tolist()
    elif method == "TailFraction":
        cells = regions[regions["tail_fraction"] >= 2.0 * args.tau].sort_values(["tail_fraction", "cell_id"], ascending=[False, True])
        selected_cells = cells["cell_id"].head(args.max_cells).astype(str).tolist()
        sample_cleaning = not selected_cells and global_p <= args.alpha
    elif method == "BinomialBurden":
        selected_sources = history[history["binom_p_corrected"] <= args.alpha].sort_values(
            ["binom_p_corrected", "source_id"]
        )["source_id"].astype(str).tolist()
        selected_cells = regions[regions["binom_p_corrected"] <= args.alpha].sort_values(
            ["binom_p_corrected", "cell_id"]
        )["cell_id"].head(args.max_cells).astype(str).tolist()
        sample_cleaning = not selected_sources and not selected_cells and global_p <= args.alpha
    elif method == "HypergeomConcentration":
        selected_sources = history[history["hypergeom_p_corrected"] <= args.alpha].sort_values(
            ["hypergeom_p_corrected", "source_id"]
        )["source_id"].astype(str).tolist()
        selected_cells = regions[regions["hypergeom_p_corrected"] <= args.alpha].sort_values(
            ["hypergeom_p_corrected", "cell_id"]
        )["cell_id"].head(args.max_cells).astype(str).tolist()
    elif method in {"DualAudit", "ProcessAlert"}:
        selected_sources = history[history["dual_pass"]].sort_values(["binom_p_corrected", "source_id"])[
            "source_id"
        ].astype(str).tolist()
        selected_cells = regions[regions["dual_pass"]].sort_values(
            ["binom_p_corrected", "hypergeom_p_corrected", "cell_id"]
        )["cell_id"].head(args.max_cells).astype(str).tolist()
        sample_cleaning = method == "ProcessAlert" and global_p <= args.alpha
    elif method == "FullReview":
        pass
    else:
        raise ValueError(f"Unknown method: {method}")

    selected_cells = [
        cell for cell in selected_cells if cell.split("_batch_")[0] not in set(selected_sources)
    ]
    actions = []
    if selected_sources:
        actions.append("source_strict")
    if selected_cells:
        actions.append("batch_quarantine")
    if sample_cleaning:
        actions.append("sample_cleaning")
    if method == "FullReview":
        actions = ["full_review"]
    if not actions:
        actions = ["accept"]
    return {
        "decision_action": "+".join(actions),
        "selected_sources": selected_sources,
        "selected_cells": selected_cells,
        "sample_cleaning": sample_cleaning,
        "global_tail_count": global_tail,
        "global_burden_p": global_p,
    }


def execute_policy(window: pd.DataFrame, method: str, selection: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    future_mask = window["is_future"].to_numpy(dtype=bool)
    contaminated = window["is_contaminated"].to_numpy(dtype=bool)
    tail = window["is_tail"].to_numpy(dtype=bool)
    accepted = np.zeros(len(window), dtype=bool)
    accepted[future_mask] = True
    checked: set[int] = set()
    checked_polluted: set[int] = set()
    quarantined_batches = 0
    strict_sources = len(selection["selected_sources"])

    if method == "FullReview":
        future = window[window["is_future"]]
        checked.update(future.index.astype(int).tolist())
        checked_polluted.update(future.index[future["is_contaminated"]].astype(int).tolist())
        accepted[future.index.to_numpy(dtype=int)] = ~future["is_contaminated"].to_numpy(dtype=bool)
    elif method == "AcceptAll":
        pass
    else:
        for source_id in selection["selected_sources"]:
            source_future = window[(window["is_future"]) & (window["source_id"] == source_id)]
            for _, batch in source_future.groupby("batch_idx", sort=True):
                inspected = batch.sort_values(["score", "window_index"], ascending=[False, True]).head(args.audit_budget)
                checked.update(inspected.index.astype(int).tolist())
                hits = inspected.index[inspected["is_contaminated"]].astype(int).tolist()
                checked_polluted.update(hits)
                if hits:
                    quarantined_batches += 1
                    accepted[batch.index.to_numpy(dtype=int)] = False
        for cell_id in selection["selected_cells"]:
            rows = window[(window["is_future"]) & (window["cell_id"] == cell_id)]
            if rows.empty or not accepted[rows.index.to_numpy(dtype=int)].any():
                continue
            inspected = rows.sort_values(["score", "window_index"], ascending=[False, True]).head(args.audit_budget)
            checked.update(inspected.index.astype(int).tolist())
            hits = inspected.index[inspected["is_contaminated"]].astype(int).tolist()
            checked_polluted.update(hits)
            if hits:
                quarantined_batches += 1
                accepted[rows.index.to_numpy(dtype=int)] = False
        if selection["sample_cleaning"]:
            candidates = window[window["is_future"] & pd.Series(accepted, index=window.index)]
            inspected = candidates.sort_values(["score", "window_index"], ascending=[False, True]).head(args.sample_budget)
            checked.update(inspected.index.astype(int).tolist())
            hits = inspected.index[inspected["is_contaminated"]].astype(int).tolist()
            checked_polluted.update(hits)
            accepted[hits] = False

    accepted_clean = int((accepted & ~contaminated).sum())
    accepted_polluted = int((accepted & contaminated).sum())
    blocked_polluted = int((future_mask & ~accepted & contaminated).sum())
    delayed_clean = int((future_mask & ~accepted & ~contaminated).sum())
    checked_images = len(checked)
    checked_polluted_images = len(checked_polluted)
    checked_clean_images = checked_images - checked_polluted_images
    accepted_tail = int((accepted & tail).sum())
    accepted_abnormal_burden = max(0.0, accepted_tail - float(accepted.sum()) * args.tau)
    total_cost = (
        checked_images * COSTS["c_img"]
        + quarantined_batches * COSTS["c_batch"]
        + strict_sources * COSTS["c_source"]
        + delayed_clean * COSTS["c_clean"]
        + accepted_polluted * COSTS["c_bad"]
    )
    true_bad_source = "source_3" in selection["selected_sources"]
    true_bad_batch = "source_4_batch_7" in selection["selected_cells"] or (
        "source_4" in selection["selected_sources"]
    )
    false_sources = [s for s in selection["selected_sources"] if s not in {"source_3", "source_5"}]
    false_cells = [c for c in selection["selected_cells"] if c != "source_4_batch_7"]
    return {
        "method": method,
        "decision_action": selection["decision_action"],
        "selected_sources": ",".join(selection["selected_sources"]),
        "selected_cells": ",".join(selection["selected_cells"]),
        "global_tail_count": selection["global_tail_count"],
        "global_burden_p": selection["global_burden_p"],
        "checked_images": checked_images,
        "checked_clean_images": checked_clean_images,
        "checked_polluted_images": checked_polluted_images,
        "quarantined_batches": quarantined_batches,
        "strict_sources": strict_sources,
        "accepted_future_total": int(accepted.sum()),
        "accepted_clean_images": accepted_clean,
        "accepted_polluted_images": accepted_polluted,
        "blocked_polluted_images": blocked_polluted,
        "delayed_clean_images": delayed_clean,
        "accepted_tail_burden": accepted_tail,
        "accepted_abnormal_burden": accepted_abnormal_burden,
        "total_cost": float(total_cost),
        "blocked_polluted_per_cost": float(blocked_polluted / total_cost) if total_cost > 0 else 0.0,
        "detects_bad_source3": true_bad_source,
        "detects_bad_batch_source4_batch7": true_bad_batch,
        "false_process_sources": ",".join(false_sources),
        "false_process_cells": ",".join(false_cells),
    }


def build_mixed_results(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scores = pd.read_csv(args.score_table, low_memory=False)
    reference = pd.read_csv(args.reference_table)
    pools = {key: scores[scores["dataset_key"] == key].reset_index(drop=True) for key in OOD_NAMES}
    missing = [key for key, frame in pools.items() if frame.empty]
    if missing:
        raise ValueError(f"Missing pools for mixed scenario: {missing}")
    mean_thresholds = {
        size_mode: base.mean_score_threshold_from_calibration(
            reference[args.score_column].to_numpy(dtype=float),
            source_count=args.source_count,
            batch_count=args.batch_count,
            size_mode=size_mode,
            seed=base.stable_seed(args.seed, "mixed_temporal", "mean_threshold", size_mode),
        )
        for size_mode in ["equal", "unequal"]
    }
    action_rows: list[dict[str, Any]] = []
    all_events: list[pd.DataFrame] = []
    all_history: list[pd.DataFrame] = []
    all_regions: list[pd.DataFrame] = []
    for size_mode in ["equal", "unequal"]:
        window, events = contaminate_mixed_window(clean_window(scores, args, size_mode), pools, args=args, size_mode=size_mode)
        scored = attach_scores(window, scores, reference, args)
        history = source_history_stats(scored, args)
        regions = future_region_stats(scored, args)
        events["size_mode"] = size_mode
        history["size_mode"] = size_mode
        regions["size_mode"] = size_mode
        all_events.append(events)
        all_history.append(history)
        all_regions.append(regions)
        for method in MIXED_METHODS:
            selection = select_actions(method, scored, history, regions, mean_thresholds[size_mode], args)
            row = execute_policy(scored, method, selection, args)
            row.update(
                {
                    "id_dataset": "CIFAR-100",
                    "scenario": "mixed_temporal",
                    "size_mode": size_mode,
                    "score_column": args.score_column,
                    "future_polluted_total": int((scored["is_future"] & scored["is_contaminated"]).sum()),
                    "history_observed_polluted": int((scored["is_history"] & scored["is_contaminated"]).sum()),
                    "total_window_polluted": int(scored["is_contaminated"].sum()),
                }
            )
            action_rows.append(row)
    return (
        pd.DataFrame(action_rows),
        pd.concat(all_events, ignore_index=True),
        pd.concat(all_history, ignore_index=True),
        pd.concat(all_regions, ignore_index=True),
    )


def write_figures(report_dir: Path, mixed: pd.DataFrame) -> None:
    figure_dir = report_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    plot = mixed[mixed["size_mode"] == "equal"].copy()
    order = [
        "AcceptAll",
        "GlobalTopB",
        "BinomialBurden",
        "HypergeomConcentration",
        "DualAudit",
        "ProcessAlert",
        "FullReview",
    ]
    plot = plot[plot["method"].isin(order)].copy()
    plot["method"] = pd.Categorical(plot["method"], categories=order, ordered=True)
    plot = plot.sort_values("method")
    fig, ax1 = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(plot))
    ax1.bar(x - 0.18, plot["accepted_polluted_images"], width=0.36, label="Accepted polluted", color="#b45f5f")
    ax1.bar(x + 0.18, plot["blocked_polluted_images"], width=0.36, label="Blocked polluted", color="#4f7f62")
    ax1.set_ylabel("Future images")
    ax1.set_xticks(x)
    ax1.set_xticklabels(plot["method"], rotation=25, ha="right")
    ax2 = ax1.twinx()
    ax2.plot(x, plot["total_cost"], marker="o", color="#3b5f91", label="Total cost")
    ax2.set_ylabel("Total cost")
    ax1.set_title("Mixed temporal scenario: pollution and cost")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right")
    fig.tight_layout()
    fig.savefig(figure_dir / "mixed_temporal_cost_pollution.png", dpi=180)
    fig.savefig(figure_dir / "mixed_temporal_cost_pollution.pdf")
    plt.close(fig)


def write_report(report_dir: Path, matrix: pd.DataFrame, mixed: pd.DataFrame, events: pd.DataFrame, manifest: dict[str, Any]) -> None:
    key_mixed = mixed[
        (mixed["size_mode"] == "equal")
        & (mixed["method"].isin(["AcceptAll", "GlobalTopB", "BinomialBurden", "HypergeomConcentration", "DualAudit", "ProcessAlert", "FullReview"]))
    ].copy()
    cols = [
        "method",
        "decision_action",
        "selected_sources",
        "selected_cells",
        "checked_images",
        "accepted_polluted_images",
        "blocked_polluted_images",
        "delayed_clean_images",
        "accepted_abnormal_burden",
        "total_cost",
        "detects_bad_source3",
        "detects_bad_batch_source4_batch7",
        "false_process_sources",
        "false_process_cells",
    ]
    lines = [
        "# CIFAR-100 Downstream Matrix And Mixed Temporal Scenario",
        "",
        "## Scope",
        "",
        "- This package consolidates existing CIFAR-100 downstream scenario rows and adds one no-training mixed temporal action/cost scenario.",
        "- The downstream matrix is copied from existing closure artifacts; no downstream model is retrained here.",
        "- The mixed scenario uses existing CIFAR-100 corrected-kNN scores and calibration reference only.",
        "- It does not edit paper text, add detectors, or run multi-seed experiments.",
        "",
        "## Downstream Small Matrix",
        "",
        frame_to_markdown(matrix),
        "",
        "## Mixed Temporal Contamination Components",
        "",
        frame_to_markdown(events),
        "",
        "## Mixed Temporal Main Comparison (equal source sizes)",
        "",
        frame_to_markdown(key_mixed[cols]),
        "",
        "## Interpretation Boundary",
        "",
        "- P0-P4 remain controlled mechanism protocols; the mixed scenario is a system-level action/cost diagnostic.",
        "- The mixed scenario permits composite actions because multiple process problems are present in one window.",
        "- The mixed scenario is not a model-training result; it should be paired with the downstream small matrix rather than replacing it.",
        "- Source and batch metadata remain synthetic provenance.",
        "",
        "## Manifest",
        "",
        f"- script: `{manifest['script']}`",
        f"- report_dir: `{manifest['report_dir']}`",
        f"- elapsed_seconds: `{manifest['elapsed_seconds']:.1f}`",
    ]
    (report_dir / "first_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    start = time.time()
    table_dir = args.report_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    matrix = load_downstream_matrix(args.closure_dir)
    mixed, events, history, regions = build_mixed_results(args)
    matrix.to_csv(table_dir / "downstream_small_matrix.csv", index=False)
    mixed.to_csv(table_dir / "mixed_temporal_action_costs.csv", index=False)
    events.to_csv(table_dir / "mixed_temporal_event_manifest.csv", index=False)
    history.to_csv(table_dir / "mixed_temporal_source_history_stats.csv", index=False)
    regions.to_csv(table_dir / "mixed_temporal_future_region_stats.csv", index=False)
    write_markdown(table_dir / "downstream_small_matrix.md", matrix)
    write_markdown(table_dir / "mixed_temporal_action_costs.md", mixed)
    write_markdown(table_dir / "mixed_temporal_event_manifest.md", events)
    write_figures(args.report_dir, mixed)
    manifest = {
        "script": "experiments/build_processalert_downstream_matrix_and_mixed.py",
        "report_dir": str(args.report_dir),
        "closure_dir": str(args.closure_dir),
        "score_table": str(args.score_table),
        "reference_table": str(args.reference_table),
        "seed": args.seed,
        "id_dataset": "CIFAR-100",
        "score_column": args.score_column,
        "tau": args.tau,
        "alpha": args.alpha,
        "sample_budget": args.sample_budget,
        "audit_budget": args.audit_budget,
        "mixed_components": [
            "TinyImageNet source_3 40%",
            "Textures/DTD source_4 batch_7 80%",
            "CIFAR-10 source_5 persistent 5%",
            "Places365 future random scatter 80",
        ],
        "costs": COSTS,
        "elapsed_seconds": time.time() - start,
    }
    (args.report_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_report(args.report_dir, matrix, mixed, events, manifest)


if __name__ == "__main__":
    main()
