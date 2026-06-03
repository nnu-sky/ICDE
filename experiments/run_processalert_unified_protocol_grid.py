#!/usr/bin/env python
"""Build paper-facing unified ProcessAlert action/cost protocol tables.

This script reuses cached sample-level score tables for CIFAR-10 and
CIFAR-100, and merges existing ImageNet-100 action/cost tables. It does not
train models or edit the paper.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binom

import run_processalert_experiment as base


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "processalert_unified_protocol_grid_seed3407"

UNIFIED_PROTOCOLS = [
    "P0",
    "P1_scatter_80",
    "P1_scatter_200",
    "P1_scatter_400",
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
UNIFIED_PROTOCOL_LABELS = [
    "P0",
    "P1_scatter_0p8pct",
    "P1_scatter_2pct",
    "P1_scatter_4pct",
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
P4_CURVE_PROTOCOLS = UNIFIED_PROTOCOLS + ["P4_persistent_40pct"]
METHODS = [
    "AcceptAll",
    "GlobalTopB",
    "TopKTraceCount",
    "MeanScoreThreshold",
    "TailFraction",
    "BinomialBurden",
    "HypergeomConcentration",
    "ProcessAlert",
]
SCORE_COLUMNS = ["kNN", "Energy", "MSP"]
SIZE_MODES = ["equal", "unequal"]


DATASETS = {
    "CIFAR-10": {
        "id_key": "cifar10_clean",
        "score_table": PROJECT_ROOT
        / "reports"
        / "diagnostic_score_distributions_cifar10_seed3407"
        / "tables"
        / "sample_scores_wide.csv",
        "reference_table": PROJECT_ROOT
        / "reports"
        / "processalert_cifar10_calibration_reference_seed3407"
        / "tables"
        / "train_reference_scores.csv",
        "ood_pools": ["cifar100", "tinyimagenet", "mnist", "svhn", "dtd", "places365"],
        "pool_names": {
            "cifar100": "CIFAR-100",
            "tinyimagenet": "TinyImageNet",
            "mnist": "MNIST",
            "svhn": "SVHN",
            "dtd": "Textures",
            "places365": "Places365",
        },
        "sample_budget": 100,
        "audit_budget": 20,
        "topk_trace_k": 200,
    },
    "CIFAR-100": {
        "id_key": "cifar100_clean",
        "score_table": PROJECT_ROOT
        / "reports"
        / "diagnostic_score_distributions_cifar100_mnist_fallback_seed3407"
        / "tables"
        / "sample_scores_wide_with_mnist.csv",
        "reference_table": PROJECT_ROOT
        / "reports"
        / "processalert_cifar100_calibration_reference_seed3407"
        / "tables"
        / "train_reference_scores.csv",
        "ood_pools": ["cifar10", "tinyimagenet", "mnist", "svhn", "dtd", "places365"],
        "pool_names": {
            "cifar10": "CIFAR-10",
            "tinyimagenet": "TinyImageNet",
            "mnist": "MNIST",
            "svhn": "SVHN",
            "dtd": "Textures",
            "places365": "Places365",
        },
        "sample_budget": 100,
        "audit_budget": 20,
        "topk_trace_k": 200,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--source-count", type=int, default=5)
    parser.add_argument("--batch-count", type=int, default=10)
    parser.add_argument("--score-columns", nargs="+", choices=SCORE_COLUMNS, default=SCORE_COLUMNS)
    parser.add_argument("--c-img", type=float, default=1.0)
    parser.add_argument("--c-batch", type=float, default=20.0)
    parser.add_argument("--c-source", type=float, default=50.0)
    parser.add_argument("--c-clean", type=float, default=0.1)
    parser.add_argument("--c-bad", type=float, default=10.0)
    parser.add_argument(
        "--imagenet100-action-tables",
        nargs="*",
        type=Path,
        default=[
            PROJECT_ROOT / "reports" / "imagenet100_processalert_seed3407_lake0" / "tables" / "action_costs.csv",
            PROJECT_ROOT
            / "reports"
            / "imagenet100_processalert_unified_supplement_seed3407"
            / "tables"
            / "action_costs.csv",
        ],
    )
    return parser.parse_args()


def protocol_rate(protocol: str, prefix: str) -> float | None:
    if not protocol.startswith(prefix):
        return None
    return float(protocol.removeprefix(prefix).removesuffix("pct")) / 100.0


def contamination_positions(lake: pd.DataFrame, protocol: str, rng: np.random.Generator) -> np.ndarray:
    if protocol == "P0":
        return np.array([], dtype=int)
    if protocol.startswith("P1_scatter_"):
        count = int(protocol.rsplit("_", 1)[1])
        return rng.choice(lake.index.to_numpy(), size=count, replace=False)
    p2_rate = protocol_rate(protocol, "P2_source_")
    if p2_rate is not None:
        return base.positions_by_source_rate(lake, source_idx=3, rate=p2_rate, rng=rng)
    p3_rate = protocol_rate(protocol, "P3_batch_")
    if p3_rate is not None:
        return base.positions_by_cell_rate(lake, source_idx=4, batch_idx=7, rate=p3_rate, rng=rng)
    p4_rate = protocol_rate(protocol, "P4_persistent_")
    if p4_rate is not None:
        return base.positions_by_source_rate(lake, source_idx=3, rate=p4_rate, rng=rng)
    raise ValueError(f"Unknown protocol: {protocol}")


def contaminate_window(
    clean_window: pd.DataFrame,
    *,
    ood_pool: pd.DataFrame,
    pool_key: str,
    pool_name: str,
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
    window.loc[selected, "dataset_name"] = pool_name
    window.loc[selected, "sample_id"] = ood_rows["sample_id"].to_numpy()
    window.loc[selected, "is_contaminated"] = True
    return window


def expected_action(protocol: str) -> str:
    return base.protocol_expected_action(protocol)


def target_ok(protocol: str, action: str, cells: list[str], sources: list[str]) -> bool:
    return base.target_correct(protocol, action, cells, sources)


def accepted_etb(window: pd.DataFrame, action: str, cells: list[str], sources: list[str], sample_budget: int, audit_budget: int, tau: float) -> float:
    blocked_indices: set[int] = set()
    if action == "sample_cleaning":
        selected = window.sort_values(["score", "window_index"], ascending=[False, True]).head(sample_budget)
        blocked_indices.update(selected.index[selected["is_contaminated"]].astype(int).tolist())
    elif action == "batch_quarantine":
        for cell_id in cells:
            rows = window[window["cell_id"] == cell_id]
            inspected = rows.sort_values(["score", "window_index"], ascending=[False, True]).head(audit_budget)
            if bool(inspected["is_contaminated"].any()):
                blocked_indices.update(rows.index.astype(int).tolist())
    elif action == "source_strict":
        for source_id in sources:
            future = window[(window["source_id"] == source_id) & (window["batch_idx"] > 5)]
            for _, batch in future.groupby("batch_idx", sort=True):
                inspected = batch.sort_values(["score", "window_index"], ascending=[False, True]).head(audit_budget)
                if bool(inspected["is_contaminated"].any()):
                    blocked_indices.update(batch.index.astype(int).tolist())
    accepted = window.loc[~window.index.isin(blocked_indices)]
    tail_count = int(accepted["is_tail"].sum())
    return float(max(0.0, tail_count - len(accepted) * tau))


def protocol_manifest_row(id_dataset: str, size_mode: str, protocol: str, total_samples: int, contaminated: int) -> dict[str, Any]:
    protocol_label = unified_protocol_label(protocol, total_samples)
    if protocol == "P0":
        family, rate, position = "clean", 0.0, "none"
    elif protocol.startswith("P1_"):
        family, rate, position = "random_scatter", contaminated / total_samples, "global random positions"
    elif protocol.startswith("P2_"):
        family, rate, position = "bad_source", protocol_rate(protocol, "P2_source_"), "source_3 all batches"
    elif protocol.startswith("P3_"):
        family, rate, position = "bad_batch", protocol_rate(protocol, "P3_batch_"), "source_4_batch_7"
    elif protocol.startswith("P4_"):
        family, rate, position = "persistent_source", protocol_rate(protocol, "P4_persistent_"), "source_3 history batches 1-5, future batches 6-10"
    else:
        raise ValueError(protocol)
    return {
        "id_dataset": id_dataset,
        "total_window_size": total_samples,
        "source_count": 5,
        "batch_count": 10,
        "size_mode": size_mode,
        "protocol": protocol_label,
        "raw_protocol": protocol,
        "protocol_family": family,
        "pollution_rate": rate,
        "polluted_images": contaminated,
        "pollution_position": position,
        "target_action": expected_action(protocol),
        "is_main_protocol": protocol_label in UNIFIED_PROTOCOL_LABELS,
        "is_p4_curve_only": protocol == "P4_persistent_40pct",
    }


def unified_protocol_label(protocol: str, total_samples: int) -> str:
    if protocol.startswith("P1_scatter_"):
        count = int(protocol.rsplit("_", 1)[1])
        rate = count / float(total_samples)
        if abs(rate - 0.008) < 1e-9:
            return "P1_scatter_0p8pct"
        if abs(rate - 0.020) < 1e-9:
            return "P1_scatter_2pct"
        if abs(rate - 0.040) < 1e-9:
            return "P1_scatter_4pct"
    return protocol


def build_cached_dataset_grid(
    id_dataset: str,
    cfg: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    scores = pd.read_csv(cfg["score_table"], low_memory=False)
    reference = pd.read_csv(cfg["reference_table"], low_memory=False)
    clean_pool = scores[scores["dataset_key"] == cfg["id_key"]].reset_index(drop=True)
    if clean_pool.empty:
        raise ValueError(f"No clean pool for {id_dataset}: {cfg['id_key']}")
    score_lookups = {scorer: scores[["dataset_key", "sample_id", scorer]].copy() for scorer in args.score_columns}
    tail_thresholds = {
        scorer: float(np.quantile(reference[scorer].to_numpy(dtype=float), 1.0 - args.tau))
        for scorer in args.score_columns
    }
    costs = {"c_img": args.c_img, "c_batch": args.c_batch, "c_source": args.c_source, "c_clean": args.c_clean, "c_bad": args.c_bad}
    action_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    blockers: list[dict[str, Any]] = []
    protocols = P4_CURVE_PROTOCOLS

    for size_mode in SIZE_MODES:
        clean_rng = np.random.default_rng(base.stable_seed(args.seed, id_dataset, "clean", size_mode))
        clean_window = base.build_clean_window(
            clean_pool,
            source_count=args.source_count,
            batch_count=args.batch_count,
            size_mode=size_mode,
            rng=clean_rng,
        )
        clean_window["dataset_key"] = cfg["id_key"]
        clean_window["dataset_name"] = f"{id_dataset} clean"
        mean_thresholds = {
            scorer: base.mean_score_threshold_from_calibration(
                reference[scorer].to_numpy(dtype=float),
                source_count=args.source_count,
                batch_count=args.batch_count,
                size_mode=size_mode,
                seed=base.stable_seed(args.seed, id_dataset, "mean_threshold", size_mode, scorer),
            )
            for scorer in args.score_columns
        }
        for pool_key in cfg["ood_pools"]:
            ood_pool = scores[scores["dataset_key"] == pool_key].reset_index(drop=True)
            if ood_pool.empty:
                blockers.append({"id_dataset": id_dataset, "ood_key": pool_key, "reason": "score table has no rows for this OOD pool"})
                continue
            for protocol in protocols:
                rng = np.random.default_rng(base.stable_seed(args.seed, id_dataset, size_mode, pool_key, protocol))
                raw_window = contaminate_window(
                    clean_window,
                    ood_pool=ood_pool,
                    pool_key=pool_key,
                    pool_name=cfg["pool_names"][pool_key],
                    protocol=protocol,
                    rng=rng,
                )
                manifest_rows.append(protocol_manifest_row(id_dataset, size_mode, protocol, len(raw_window), int(raw_window["is_contaminated"].sum())))
                for scorer in args.score_columns:
                    window = base.attach_scores(
                        raw_window,
                        score_lookups[scorer],
                        score_column=scorer,
                        tail_threshold=tail_thresholds[scorer],
                    )
                    regions = base.region_stats(window, tau=args.tau, alpha=args.alpha)
                    history = base.source_history_stats(window, tau=args.tau, alpha=args.alpha)
                    global_tail = int(window["is_tail"].sum())
                    global_p = float(binom.sf(global_tail - 1, len(window), args.tau)) if global_tail > 0 else 1.0
                    protocol_label = unified_protocol_label(protocol, len(window))
                    metadata = {
                        "id_dataset": id_dataset,
                        "ood_key": pool_key,
                        "ood_pool": cfg["pool_names"][pool_key],
                        "size_mode": size_mode,
                        "protocol": protocol_label,
                        "raw_protocol": protocol,
                        "expected_action": expected_action(protocol),
                        "score_column": scorer,
                        "tail_threshold": tail_thresholds[scorer],
                        "global_tail_count": global_tail,
                        "global_burden_p": global_p,
                        "total_samples": len(window),
                        "contaminated_samples": int(window["is_contaminated"].sum()),
                        "is_main_protocol": protocol_label in UNIFIED_PROTOCOL_LABELS,
                        "is_p4_curve_only": protocol == "P4_persistent_40pct",
                    }
                    for method in METHODS:
                        call_method = "GlobalCleanTopB" if method == "GlobalTopB" else method
                        action, cells, sources = base.method_action(
                            call_method,
                            window,
                            regions,
                            history,
                            tau=args.tau,
                            alpha=args.alpha,
                            global_p=global_p,
                            mean_threshold=mean_thresholds[scorer],
                            topk_trace_k=cfg["topk_trace_k"],
                        )
                        result = base.evaluate_action(
                            window,
                            method=method,
                            action=action,
                            selected_cell_ids=cells,
                            selected_source_ids=sources,
                            sample_budget=cfg["sample_budget"],
                            audit_budget=cfg["audit_budget"],
                            costs=costs,
                        )
                        ok = target_ok(protocol, action, cells, sources)
                        action_rows.append(
                            {
                                **metadata,
                                **result,
                                "method": method,
                                "accepted_abnormal_burden": accepted_etb(window, action, cells, sources, cfg["sample_budget"], cfg["audit_budget"], args.tau),
                                "target_correct": ok,
                                "action_correct": action == metadata["expected_action"],
                                "action_and_target_correct": (action == metadata["expected_action"]) and ok,
                                "false_process_alert": protocol.startswith("P1_") and action in {"batch_quarantine", "source_strict"},
                                "clean_false_action": protocol == "P0" and action != "accept",
                                "sample_budget": cfg["sample_budget"],
                                "audit_budget": cfg["audit_budget"],
                            }
                        )
    return pd.DataFrame(action_rows), pd.DataFrame(manifest_rows).drop_duplicates(), blockers


def normalize_action_table(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["method"] = out["method"].replace({"GlobalCleanTopB": "GlobalTopB"})
    if "id_dataset" not in out.columns:
        out["id_dataset"] = "ImageNet-100"
    if "raw_protocol" not in out.columns:
        out["raw_protocol"] = out["protocol"]
    out["protocol"] = [
        unified_protocol_label(str(protocol), int(total_samples))
        for protocol, total_samples in zip(out["raw_protocol"], out["total_samples"], strict=False)
    ]
    if "accepted_abnormal_burden" not in out.columns:
        out["accepted_abnormal_burden"] = np.nan
    if "is_main_protocol" not in out.columns:
        out["is_main_protocol"] = out["protocol"].isin(UNIFIED_PROTOCOL_LABELS)
    if "is_p4_curve_only" not in out.columns:
        out["is_p4_curve_only"] = out["raw_protocol"] == "P4_persistent_40pct"
    if "target_correct" not in out.columns and "action_and_target_correct" in out.columns:
        out["target_correct"] = out["action_and_target_correct"]
    for col in ["checked_polluted_images", "checked_clean_images", "top_h_pollution_hit", "future_polluted_images", "future_blocked_polluted_images", "future_accepted_polluted_images"]:
        if col not in out.columns:
            out[col] = np.nan
    return out


def read_imagenet_tables(paths: list[Path]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    frames = []
    blockers = []
    for path in paths:
        if not path.exists():
            blockers.append({"id_dataset": "ImageNet-100", "source": str(path), "reason": "action table missing"})
            continue
        df = pd.read_csv(path, low_memory=False)
        df["id_dataset"] = "ImageNet-100"
        df["source_table"] = str(path)
        frames.append(normalize_action_table(df))
    if not frames:
        return pd.DataFrame(), blockers
    combined = pd.concat(frames, ignore_index=True)
    combined = combined[
        (combined["protocol"].isin(UNIFIED_PROTOCOL_LABELS)) | (combined["raw_protocol"] == "P4_persistent_40pct")
    ].copy()
    combined = combined.sort_values("source_table").drop_duplicates(
        ["id_dataset", "ood_key", "size_mode", "protocol", "score_column", "method"],
        keep="last",
    )
    combined["is_main_protocol"] = combined["protocol"].isin(UNIFIED_PROTOCOL_LABELS)
    combined["is_p4_curve_only"] = combined["raw_protocol"] == "P4_persistent_40pct"
    return combined, blockers


def build_imagenet_manifest(actions: pd.DataFrame) -> pd.DataFrame:
    if actions.empty:
        return pd.DataFrame()
    rows = []
    for _, row in actions[["id_dataset", "size_mode", "raw_protocol", "total_samples", "contaminated_samples"]].drop_duplicates().iterrows():
        rows.append(protocol_manifest_row("ImageNet-100", str(row["size_mode"]), str(row["raw_protocol"]), int(row["total_samples"]), int(row["contaminated_samples"])))
    return pd.DataFrame(rows)


def summarize_method(actions: pd.DataFrame) -> pd.DataFrame:
    main = actions[(actions["score_column"] == "kNN") & (actions["is_main_protocol"])].copy()
    return (
        main.groupby(["id_dataset", "method"], as_index=False)
        .agg(
            rows=("target_correct", "size"),
            target_action_accuracy=("target_correct", "mean"),
            action_accuracy=("action_correct", "mean"),
            mean_checked_images=("checked_images", "mean"),
            mean_accepted_polluted_images=("accepted_polluted_images", "mean"),
            mean_blocked_polluted_images=("blocked_polluted_images", "mean"),
            mean_delayed_clean_images=("delayed_clean_images", "mean"),
            mean_accepted_abnormal_burden=("accepted_abnormal_burden", "mean"),
            mean_total_cost=("total_cost", "mean"),
        )
        .sort_values(["id_dataset", "target_action_accuracy", "mean_total_cost"], ascending=[True, False, True])
    )


def summarize_protocol(actions: pd.DataFrame) -> pd.DataFrame:
    main = actions[(actions["score_column"] == "kNN") & (actions["is_main_protocol"])].copy()
    return (
        main.groupby(["id_dataset", "protocol", "method"], as_index=False)
        .agg(
            rows=("target_correct", "size"),
            target_action_accuracy=("target_correct", "mean"),
            action_accuracy=("action_correct", "mean"),
            mean_contaminated_samples=("contaminated_samples", "mean"),
            mean_accepted_polluted_images=("accepted_polluted_images", "mean"),
            mean_blocked_polluted_images=("blocked_polluted_images", "mean"),
            mean_delayed_clean_images=("delayed_clean_images", "mean"),
            mean_checked_images=("checked_images", "mean"),
            mean_accepted_abnormal_burden=("accepted_abnormal_burden", "mean"),
            mean_total_cost=("total_cost", "mean"),
            false_process_alert_rate=("false_process_alert", "mean"),
            clean_false_action_rate=("clean_false_action", "mean"),
        )
        .sort_values(["id_dataset", "protocol", "method"])
    )


def summarize_processalert_by_protocol(protocol_summary: pd.DataFrame) -> pd.DataFrame:
    return protocol_summary[protocol_summary["method"] == "ProcessAlert"].copy()


def summarize_control(actions: pd.DataFrame) -> pd.DataFrame:
    main = actions[(actions["score_column"] == "kNN") & (actions["is_main_protocol"])].copy()
    rows = []
    for (id_dataset, method), group in main.groupby(["id_dataset", "method"], sort=True):
        p0 = group[group["protocol"] == "P0"]
        p1 = group[group["protocol"].str.startswith("P1_")]
        rows.append(
            {
                "id_dataset": id_dataset,
                "method": method,
                "clean_false_action_rate": float(p0["clean_false_action"].mean()) if not p0.empty else np.nan,
                "p1_false_process_alert_rate": float(p1["false_process_alert"].mean()) if not p1.empty else np.nan,
                "rows": len(group),
            }
        )
    return pd.DataFrame(rows)


def summarize_p4_curve(actions: pd.DataFrame) -> pd.DataFrame:
    p4 = actions[(actions["score_column"] == "kNN") & (actions["method"] == "ProcessAlert") & (actions["protocol"].str.startswith("P4_"))].copy()
    p4["rate"] = p4["protocol"].str.removeprefix("P4_persistent_").str.removesuffix("pct").astype(float) / 100.0
    return (
        p4.groupby(["id_dataset", "size_mode", "rate"], as_index=False)
        .agg(
            rows=("target_correct", "size"),
            source_strict_trigger_rate=("action", lambda x: float((x == "source_strict").mean())),
            future_polluted_images=("future_polluted_images", "mean"),
            future_blocked_polluted_images=("future_blocked_polluted_images", "mean"),
            future_accepted_polluted_images=("future_accepted_polluted_images", "mean"),
        )
        .assign(
            future_block_rate=lambda df: df["future_blocked_polluted_images"]
            / df["future_polluted_images"].replace(0, np.nan)
        )
        .sort_values(["id_dataset", "size_mode", "rate"])
    )


def write_figures(report_dir: Path, protocol_summary: pd.DataFrame, p4_curve: pd.DataFrame) -> None:
    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    pa = protocol_summary[protocol_summary["method"] == "ProcessAlert"].copy()
    pivot = pa.pivot_table(index="protocol", columns="id_dataset", values="target_action_accuracy", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    image = ax.imshow(pivot.fillna(np.nan).to_numpy(dtype=float), vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            value = pivot.iloc[i, j]
            if pd.notna(value):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("ProcessAlert target-action accuracy by protocol")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(fig_dir / "protocol_action_accuracy_heatmap.png", dpi=200)
    plt.close(fig)

    pa_dataset = pa.groupby("id_dataset", as_index=False).agg(
        accepted=("mean_accepted_polluted_images", "mean"),
        blocked=("mean_blocked_polluted_images", "mean"),
    )
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    x = np.arange(len(pa_dataset))
    ax.bar(x, pa_dataset["accepted"], label="accepted polluted")
    ax.bar(x, pa_dataset["blocked"], bottom=pa_dataset["accepted"], label="blocked polluted")
    ax.set_xticks(x)
    ax.set_xticklabels(pa_dataset["id_dataset"])
    ax.set_ylabel("polluted images per incoming window")
    ax.set_title("Pollution accepted vs blocked")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "accepted_blocked_pollution_stacked.png", dpi=200)
    plt.close(fig)

    if not p4_curve.empty:
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        for (dataset, size_mode), group in p4_curve.groupby(["id_dataset", "size_mode"], sort=True):
            ax.plot(group["rate"] * 100.0, group["future_block_rate"], marker="o", label=f"{dataset} {size_mode}")
        ax.set_xlabel("persistent source pollution rate (%)")
        ax.set_ylabel("future block rate")
        ax.set_ylim(-0.02, 1.05)
        ax.set_title("P4 persistent-source future blocking")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(fig_dir / "p4_persistent_curve.png", dpi=200)
        plt.close(fig)


def markdown_table(frame: pd.DataFrame, max_rows: int | None = None) -> str:
    shown = frame if max_rows is None else frame.head(max_rows)
    if shown.empty:
        return "(empty)"
    cols = [str(c) for c in shown.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in shown.iterrows():
        vals = []
        for col in shown.columns:
            value = row[col]
            if isinstance(value, float):
                vals.append("" if math.isnan(value) else f"{value:.4f}")
            else:
                vals.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_report(report_dir: Path, manifest: dict[str, Any], method_summary: pd.DataFrame, processalert_protocol: pd.DataFrame, control: pd.DataFrame, p4_curve: pd.DataFrame, blockers: pd.DataFrame) -> None:
    selected_methods = method_summary[method_summary["method"].isin(["AcceptAll", "GlobalTopB", "BinomialBurden", "HypergeomConcentration", "ProcessAlert"])]
    selected_protocol = processalert_protocol[
        [
            "id_dataset",
            "protocol",
            "target_action_accuracy",
            "mean_contaminated_samples",
            "mean_accepted_polluted_images",
            "mean_blocked_polluted_images",
            "mean_delayed_clean_images",
            "mean_checked_images",
            "mean_total_cost",
        ]
    ]
    lines = [
        "# ProcessAlert 论文版统一协议动作/成本实验",
        "",
        "## 范围",
        "",
        "- 统一 13 个主协议：P0、三档随机散落、三档坏来源、三档坏批次、三档持续来源。",
        "- 主解释只看 kNN；Energy/MSP 保留在明细表中，供补充或边界分析。",
        "- CIFAR-10/CIFAR-100 基于缓存分数重算统一协议；ImageNet-100 合并既有表和补充表。",
        "- 本报告不训练模型，不修改 `paper/`，不创建提交。",
        "",
        "## kNN 方法级摘要",
        "",
        markdown_table(selected_methods),
        "",
        "## kNN ProcessAlert 按协议摘要",
        "",
        markdown_table(selected_protocol, max_rows=80),
        "",
        "## 误报控制辅助表",
        "",
        markdown_table(control[control["method"].isin(["AcceptAll", "GlobalTopB", "BinomialBurden", "HypergeomConcentration", "ProcessAlert"])]),
        "",
        "## P4 持续来源比例曲线表",
        "",
        markdown_table(p4_curve),
        "",
        "## Blockers",
        "",
        markdown_table(blockers) if not blockers.empty else "No blockers.",
        "",
        "## 解释边界",
        "",
        "- 动作准确率只表示动作类型和定位是否符合协议目标，不等于污染被全部清除。",
        "- 随机散落协议的正确动作是样本清理；在有限样本审核预算下，阻止污染数可能明显小于总污染数。",
        "- P4 的 5% 是统计边界，接近干净参照的自然尾部比例，不应写成稳定来源检出。",
        "- CIFAR-100 和 ImageNet-100 若弱于 CIFAR-10，应解释为更难类内任务和分数可见性边界。",
        "",
        "## Manifest",
        "",
        f"- report_dir: `{manifest['report_dir']}`",
        f"- elapsed_seconds: `{manifest['elapsed_seconds']:.1f}`",
    ]
    (report_dir / "first_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    start = time.time()
    report_dir = args.report_dir
    table_dir = report_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    all_actions = []
    all_manifests = []
    blocker_rows = []
    for id_dataset, cfg in DATASETS.items():
        actions, manifest_rows, blockers = build_cached_dataset_grid(id_dataset, cfg, args)
        all_actions.append(normalize_action_table(actions))
        all_manifests.append(manifest_rows)
        blocker_rows.extend(blockers)
    image_actions, image_blockers = read_imagenet_tables(args.imagenet100_action_tables)
    blocker_rows.extend(image_blockers)
    if not image_actions.empty:
        all_actions.append(image_actions)
        all_manifests.append(build_imagenet_manifest(image_actions))

    actions = pd.concat(all_actions, ignore_index=True)
    manifest = pd.concat(all_manifests, ignore_index=True).drop_duplicates()
    blockers = pd.DataFrame(blocker_rows)
    if blockers.empty:
        blockers = pd.DataFrame(columns=["id_dataset", "source", "ood_key", "reason"])
    method_summary = summarize_method(actions)
    protocol_summary = summarize_protocol(actions)
    processalert_protocol = summarize_processalert_by_protocol(protocol_summary)
    control = summarize_control(actions)
    p4_curve = summarize_p4_curve(actions)

    actions.to_csv(table_dir / "unified_action_costs.csv", index=False)
    manifest.to_csv(table_dir / "unified_protocol_manifest.csv", index=False)
    method_summary.to_csv(table_dir / "unified_method_summary_knn.csv", index=False)
    protocol_summary.to_csv(table_dir / "unified_protocol_summary_knn.csv", index=False)
    processalert_protocol.to_csv(table_dir / "unified_processalert_by_protocol_knn.csv", index=False)
    control.to_csv(table_dir / "unified_control_summary_knn.csv", index=False)
    p4_curve.to_csv(table_dir / "unified_p4_curve_knn.csv", index=False)
    blockers.to_csv(table_dir / "blockers.csv", index=False)
    write_figures(report_dir, protocol_summary, p4_curve)

    run_manifest = {
        "script": "experiments/run_processalert_unified_protocol_grid.py",
        "report_dir": str(report_dir),
        "seed": args.seed,
        "tau": args.tau,
        "alpha": args.alpha,
        "protocols": UNIFIED_PROTOCOLS,
        "p4_curve_protocols": P4_CURVE_PROTOCOLS,
        "score_columns": args.score_columns,
        "imagenet100_action_tables": [str(p) for p in args.imagenet100_action_tables],
        "elapsed_seconds": time.time() - start,
    }
    (report_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8")
    write_report(report_dir, {**run_manifest, "elapsed_seconds": time.time() - start}, method_summary, processalert_protocol, control, p4_curve, blockers)


if __name__ == "__main__":
    main()
