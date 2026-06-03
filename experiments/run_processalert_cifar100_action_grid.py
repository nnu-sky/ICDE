#!/usr/bin/env python
"""Run CIFAR-100 ProcessAlert action/cost grid from cached sample scores."""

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
from scipy.stats import binom

import run_processalert_experiment as base


PROJECT_ROOT = Path(__file__).resolve().parents[1]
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
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "processalert_cifar100_action_cost_grid_seed3407"

POOL_NAMES = {
    "cifar10": "CIFAR-10",
    "tinyimagenet": "TinyImageNet",
    "svhn": "SVHN",
    "dtd": "Textures/DTD",
    "places365": "Places365",
    "mnist": "MNIST",
}
REQUESTED_OOD_POOLS = ["cifar10", "tinyimagenet", "svhn", "dtd", "places365", "mnist"]
SIZE_MODES = ["equal", "unequal"]
PROTOCOLS = [
    "P0",
    "P1_scatter_80",
    "P1_scatter_200",
    "P1_scatter_400",
    "P2_source_10pct",
    "P2_source_20pct",
    "P3_batch_20pct",
    "P3_batch_40pct",
    "P4_persistent_5pct",
    "P4_persistent_10pct",
    "P4_persistent_20pct",
    "P4_persistent_40pct",
]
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
DEFAULT_SCORERS = ["kNN", "Energy", "MSP"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-table", type=Path, default=DEFAULT_SCORE_TABLE)
    parser.add_argument("--reference-table", type=Path, default=DEFAULT_REFERENCE_TABLE)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--id-key", type=str, default="cifar100_clean")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--source-count", type=int, default=5)
    parser.add_argument("--batch-count", type=int, default=10)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--sample-budget", type=int, default=100)
    parser.add_argument("--audit-budget", type=int, default=20)
    parser.add_argument("--topk-trace-k", type=int, default=200)
    parser.add_argument("--score-columns", nargs="+", choices=DEFAULT_SCORERS, default=DEFAULT_SCORERS)
    parser.add_argument("--c-img", type=float, default=1.0)
    parser.add_argument("--c-batch", type=float, default=20.0)
    parser.add_argument("--c-source", type=float, default=50.0)
    parser.add_argument("--c-clean", type=float, default=0.1)
    parser.add_argument("--c-bad", type=float, default=10.0)
    return parser.parse_args()


def protocol_rate(protocol: str) -> float | None:
    if protocol.startswith("P2_source_"):
        return float(protocol.removeprefix("P2_source_").removesuffix("pct")) / 100.0
    if protocol.startswith("P3_batch_"):
        return float(protocol.removeprefix("P3_batch_").removesuffix("pct")) / 100.0
    if protocol.startswith("P4_persistent_"):
        return float(protocol.removeprefix("P4_persistent_").removesuffix("pct")) / 100.0
    return None


def contamination_positions(lake: pd.DataFrame, protocol: str, rng: np.random.Generator) -> np.ndarray:
    if protocol == "P0":
        return np.array([], dtype=int)
    if protocol.startswith("P1_scatter_"):
        count = int(protocol.rsplit("_", 1)[1])
        return rng.choice(lake.index.to_numpy(), size=count, replace=False)
    if protocol.startswith("P2_source_"):
        rate = protocol_rate(protocol)
        if rate is None:
            raise ValueError(f"Unknown P2 protocol: {protocol}")
        return base.positions_by_source_rate(lake, source_idx=3, rate=rate, rng=rng)
    if protocol.startswith("P3_batch_"):
        rate = protocol_rate(protocol)
        if rate is None:
            raise ValueError(f"Unknown P3 protocol: {protocol}")
        return base.positions_by_cell_rate(lake, source_idx=4, batch_idx=7, rate=rate, rng=rng)
    if protocol.startswith("P4_persistent_"):
        rate = protocol_rate(protocol)
        if rate is None:
            raise ValueError(f"Unknown P4 protocol: {protocol}")
        return base.positions_by_source_rate(lake, source_idx=3, rate=rate, rng=rng)
    raise ValueError(f"Unknown protocol: {protocol}")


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


def build_grid(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scores = pd.read_csv(args.score_table, low_memory=False)
    reference = pd.read_csv(args.reference_table, low_memory=False)
    clean_pool = scores[scores["dataset_key"] == args.id_key].reset_index(drop=True)
    if clean_pool.empty:
        raise ValueError(f"No clean ID pool found for id_key={args.id_key}")

    pool_frames: dict[str, pd.DataFrame] = {}
    blocker_rows: list[dict[str, str]] = []
    for pool_key in REQUESTED_OOD_POOLS:
        frame = scores[scores["dataset_key"] == pool_key].reset_index(drop=True)
        if frame.empty:
            blocker_rows.append(
                {
                    "ood_key": pool_key,
                    "ood_pool": POOL_NAMES[pool_key],
                    "reason": "not present in CIFAR-100 cached score table; no substitution performed",
                    "score_table": str(args.score_table),
                }
            )
            continue
        pool_frames[pool_key] = frame

    costs = {
        "c_img": args.c_img,
        "c_batch": args.c_batch,
        "c_source": args.c_source,
        "c_clean": args.c_clean,
        "c_bad": args.c_bad,
    }
    tail_thresholds = {
        scorer: float(np.quantile(reference[scorer].to_numpy(dtype=float), 1.0 - args.tau))
        for scorer in args.score_columns
    }
    score_lookups = {scorer: scores[["dataset_key", "sample_id", scorer]].copy() for scorer in args.score_columns}
    action_rows: list[dict[str, Any]] = []
    protocol_rows: list[dict[str, Any]] = []

    for size_mode in SIZE_MODES:
        clean_rng = np.random.default_rng(base.stable_seed(args.seed, "cifar100", "clean", size_mode))
        clean_window = base.build_clean_window(
            clean_pool,
            source_count=args.source_count,
            batch_count=args.batch_count,
            size_mode=size_mode,
            rng=clean_rng,
        )
        clean_window["dataset_key"] = args.id_key
        clean_window["dataset_name"] = "CIFAR-100 clean"
        mean_thresholds = {
            scorer: base.mean_score_threshold_from_calibration(
                reference[scorer].to_numpy(dtype=float),
                source_count=args.source_count,
                batch_count=args.batch_count,
                size_mode=size_mode,
                seed=base.stable_seed(args.seed, "cifar100", "mean_threshold", size_mode, scorer),
            )
            for scorer in args.score_columns
        }
        for pool_key, ood_pool in pool_frames.items():
            for protocol in PROTOCOLS:
                rng = np.random.default_rng(base.stable_seed(args.seed, "cifar100", size_mode, pool_key, protocol))
                base_window = contaminate_window(
                    clean_window,
                    ood_pool=ood_pool,
                    pool_key=pool_key,
                    protocol=protocol,
                    rng=rng,
                )
                base_metadata = {
                    "id_dataset": "CIFAR-100",
                    "ood_key": pool_key,
                    "ood_pool": POOL_NAMES[pool_key],
                    "size_mode": size_mode,
                    "protocol": protocol,
                    "expected_action": base.protocol_expected_action(protocol),
                    "total_samples": len(base_window),
                    "contaminated_samples": int(base_window["is_contaminated"].sum()),
                }
                protocol_rows.append(base_metadata)
                for score_column in args.score_columns:
                    window = base.attach_scores(
                        base_window,
                        score_lookups[score_column],
                        score_column=score_column,
                        tail_threshold=tail_thresholds[score_column],
                    )
                    regions = base.region_stats(window, tau=args.tau, alpha=args.alpha)
                    history = base.source_history_stats(window, tau=args.tau, alpha=args.alpha)
                    n_total = len(window)
                    k_total = int(window["is_tail"].sum())
                    global_p = float(binom.sf(k_total - 1, n_total, args.tau)) if k_total > 0 else 1.0
                    metadata = {
                        **base_metadata,
                        "score_column": score_column,
                        "tail_threshold": tail_thresholds[score_column],
                        "global_tail_count": k_total,
                        "global_burden_p": global_p,
                    }
                    for method in METHODS:
                        action_method = "GlobalCleanTopB" if method == "GlobalTopB" else method
                        action, cells, sources = base.method_action(
                            action_method,
                            window,
                            regions,
                            history,
                            tau=args.tau,
                            alpha=args.alpha,
                            global_p=global_p,
                            mean_threshold=mean_thresholds[score_column],
                            topk_trace_k=args.topk_trace_k,
                        )
                        evaluated = base.evaluate_action(
                            window,
                            method=method,
                            action=action,
                            selected_cell_ids=cells,
                            selected_source_ids=sources,
                            sample_budget=args.sample_budget,
                            audit_budget=args.audit_budget,
                            costs=costs,
                        )
                        action_rows.append(
                            {
                                **metadata,
                                **evaluated,
                                "action_correct": action == metadata["expected_action"],
                                "target_correct": base.target_correct(protocol, action, cells, sources),
                                "action_and_target_correct": (action == metadata["expected_action"])
                                and base.target_correct(protocol, action, cells, sources),
                                "false_process_alert": protocol.startswith("P1_")
                                and action in {"batch_quarantine", "source_strict"},
                                "clean_false_action": protocol == "P0" and action != "accept",
                            }
                        )

    actions = pd.DataFrame(action_rows)
    protocols = pd.DataFrame(protocol_rows)
    blockers = pd.DataFrame(blocker_rows)
    summary = (
        actions.groupby(["score_column", "method"], as_index=False)
        .agg(
            rows=("action_and_target_correct", "size"),
            action_accuracy=("action_correct", "mean"),
            target_action_accuracy=("action_and_target_correct", "mean"),
            mean_checked_images=("checked_images", "mean"),
            mean_quarantined_batches=("quarantined_batches", "mean"),
            mean_strict_sources=("strict_sources", "mean"),
            mean_accepted_polluted_images=("accepted_polluted_images", "mean"),
            mean_blocked_polluted_images=("blocked_polluted_images", "mean"),
            mean_delayed_clean_images=("delayed_clean_images", "mean"),
            mean_total_cost=("total_cost", "mean"),
        )
        .sort_values(["score_column", "target_action_accuracy", "mean_total_cost"], ascending=[True, False, True])
    )
    control = actions[(actions["protocol"] == "P0") | (actions["protocol"].str.startswith("P1_"))].copy()
    false_rows = []
    for (score_column, method), group in control.groupby(["score_column", "method"], sort=True):
        p0 = group[group["protocol"] == "P0"]
        p1 = group[group["protocol"].str.startswith("P1_")]
        false_rows.append(
            {
                "score_column": score_column,
                "method": method,
                "clean_false_action_rate": float(p0["clean_false_action"].mean()) if not p0.empty else np.nan,
                "p1_false_process_alert_rate": float(p1["false_process_alert"].mean()) if not p1.empty else np.nan,
                "rows": len(group),
            }
        )
    false_summary = pd.DataFrame(false_rows)
    return actions, protocols, blockers, summary, false_summary


def summarize_by_protocol(actions: pd.DataFrame) -> pd.DataFrame:
    return (
        actions.groupby(["score_column", "protocol", "method"], as_index=False)
        .agg(
            rows=("action_and_target_correct", "size"),
            action_accuracy=("action_correct", "mean"),
            target_action_accuracy=("action_and_target_correct", "mean"),
            false_process_alert_rate=("false_process_alert", "mean"),
            clean_false_action_rate=("clean_false_action", "mean"),
            mean_checked_images=("checked_images", "mean"),
            mean_accepted_polluted_images=("accepted_polluted_images", "mean"),
            mean_blocked_polluted_images=("blocked_polluted_images", "mean"),
            mean_delayed_clean_images=("delayed_clean_images", "mean"),
            mean_total_cost=("total_cost", "mean"),
        )
        .sort_values(["score_column", "protocol", "target_action_accuracy", "method"], ascending=[True, True, False, True])
    )


def write_figures(report_dir: Path, summary: pd.DataFrame, false_summary: pd.DataFrame) -> None:
    figure_dir = report_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    selected = summary[(summary["score_column"] == "kNN") & (summary["method"].isin(METHODS))].copy()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(selected))
    ax.bar(x, selected["target_action_accuracy"])
    ax.set_xticks(x)
    ax.set_xticklabels(selected["method"], rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Action + target accuracy")
    ax.set_title("CIFAR-100 action/cost grid: corrected kNN")
    fig.tight_layout()
    fig.savefig(figure_dir / "knn_action_accuracy_by_method.png", dpi=180)
    plt.close(fig)

    false_knn = false_summary[false_summary["score_column"] == "kNN"].copy()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(false_knn))
    ax.bar(x, false_knn["p1_false_process_alert_rate"])
    ax.set_xticks(x)
    ax.set_xticklabels(false_knn["method"], rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("P1 false process-alert rate")
    ax.set_title("Random scatter should not trigger process escalation")
    fig.tight_layout()
    fig.savefig(figure_dir / "knn_p1_false_process_alert.png", dpi=180)
    plt.close(fig)


def write_report(
    report_dir: Path,
    manifest: dict[str, Any],
    summary: pd.DataFrame,
    protocol_summary: pd.DataFrame,
    false_summary: pd.DataFrame,
    blockers: pd.DataFrame,
) -> None:
    selected = summary[(summary["score_column"] == "kNN") & (summary["method"].isin(METHODS))].copy()
    selected_protocol = protocol_summary[
        (protocol_summary["score_column"] == "kNN") & (protocol_summary["method"] == "ProcessAlert")
    ].copy()
    false_knn = false_summary[false_summary["score_column"] == "kNN"].copy()
    lines = [
        "# CIFAR-100 ProcessAlert Action/Cost Grid",
        "",
        "## Scope",
        "",
        "- ID: CIFAR-100",
        "- Model: existing clean CE ResNet-34 seed 3407",
        "- Reference: held-out CIFAR-100 calibration split score cache",
        "- Source/batch metadata are synthetic provenance, not real production sources.",
        "- No model training, no new detector, no paper edit, and no multi-seed run.",
        "- Primary scorer for interpretation: corrected kNN with k=300.",
        "",
        "## kNN Action/Cost Summary",
        "",
        frame_to_markdown(selected),
        "",
        "## kNN ProcessAlert By Protocol",
        "",
        frame_to_markdown(selected_protocol),
        "",
        "## kNN Control Behavior",
        "",
        frame_to_markdown(false_knn),
        "",
        "## Missing Protocol Pools",
        "",
        frame_to_markdown(blockers) if not blockers.empty else "No requested OOD pool is missing.",
        "",
        "## Interpretation",
        "",
        "- This grid aligns the CIFAR-100-ID action/cost surface with the CIFAR-10-ID action/cost experiment.",
        "- It is not a downstream model-training result; CIFAR-100 downstream training remains a separate use-case evidence chain.",
        "- Requested OOD pools are evaluated when present in the score table; missing pools are recorded above without silent substitution.",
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
    actions, protocols, blockers, summary, false_summary = build_grid(args)
    actions.to_csv(table_dir / "action_costs.csv", index=False)
    protocols.to_csv(table_dir / "protocol_summary.csv", index=False)
    blockers.to_csv(table_dir / "blockers.csv", index=False)
    summary.to_csv(table_dir / "action_summary.csv", index=False)
    false_summary.to_csv(table_dir / "false_process_alert_summary.csv", index=False)
    protocol_method_summary = summarize_by_protocol(actions)
    protocol_method_summary.to_csv(table_dir / "protocol_method_summary.csv", index=False)
    write_markdown(table_dir / "action_summary.md", summary)
    write_markdown(table_dir / "false_process_alert_summary.md", false_summary)
    write_markdown(table_dir / "protocol_method_summary.md", protocol_method_summary, max_rows=300)
    if not blockers.empty:
        write_markdown(table_dir / "blockers.md", blockers)
    write_figures(args.report_dir, summary, false_summary)

    manifest = {
        "script": "experiments/run_processalert_cifar100_action_grid.py",
        "report_dir": str(args.report_dir),
        "score_table": str(args.score_table),
        "reference_table": str(args.reference_table),
        "seed": args.seed,
        "id_key": args.id_key,
        "id_dataset": "CIFAR-100",
        "ood_pools_requested": REQUESTED_OOD_POOLS,
        "ood_pools_evaluated": sorted(actions["ood_key"].unique().tolist()) if not actions.empty else [],
        "size_modes": SIZE_MODES,
        "protocols": PROTOCOLS,
        "methods": METHODS,
        "score_columns": args.score_columns,
        "tau": args.tau,
        "alpha": args.alpha,
        "sample_budget": args.sample_budget,
        "audit_budget": args.audit_budget,
        "topk_trace_k": args.topk_trace_k,
        "costs": {
            "c_img": args.c_img,
            "c_batch": args.c_batch,
            "c_source": args.c_source,
            "c_clean": args.c_clean,
            "c_bad": args.c_bad,
        },
        "blockers": blockers.to_dict(orient="records"),
        "elapsed_seconds": time.time() - start,
    }
    (args.report_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_report(args.report_dir, manifest, summary, protocol_method_summary, false_summary, blockers)


if __name__ == "__main__":
    main()
