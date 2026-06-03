#!/usr/bin/env python
"""Run focused supplemental ProcessAlert audit-grid experiments.

This script reuses cached CIFAR-10 score tables. It does not retrain models,
recompute image features, or vary random seeds.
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
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "processalert_supplemental_audit_grid_seed3407"

OOD_POOLS = ["cifar100", "tinyimagenet", "mnist", "svhn", "dtd", "places365"]
SIZE_MODES = ["equal", "unequal"]
PROTOCOLS = [
    "P0",
    "P1_scatter_400",
    "P2_source_20pct",
    "P3_batch_40pct",
    "P4_persistent_5pct",
    "P4_persistent_10pct",
    "P4_persistent_20pct",
    "P4_persistent_40pct",
]
P4_PROTOCOLS = [
    "P4_persistent_5pct",
    "P4_persistent_10pct",
    "P4_persistent_20pct",
    "P4_persistent_40pct",
]
ABLATION_METHODS = ["BinomialOnlyAudit", "HypergeomOnlyAudit", "DualAudit", "ProcessAlert"]
SAMPLE_BUDGETS = [50, 100, 200]
AUDIT_BUDGETS = [10, 20, 50]
DEFAULT_COSTS = {"c_img": 1.0, "c_batch": 20.0, "c_source": 50.0, "c_clean": 0.1, "c_bad": 10.0}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-table", type=Path, default=base.DEFAULT_SCORE_TABLE)
    parser.add_argument("--reference-table", type=Path, default=base.DEFAULT_REFERENCE_TABLE)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--id-key", type=str, default="cifar10_clean")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--source-count", type=int, default=5)
    parser.add_argument("--batch-count", type=int, default=10)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--score-column", type=str, default="kNN", choices=base.DEFAULT_SCORERS)
    return parser.parse_args()


def protocol_rate(protocol: str) -> float | None:
    if not protocol.startswith("P4_persistent_"):
        return None
    pct = protocol.removeprefix("P4_persistent_").removesuffix("pct")
    return float(pct) / 100.0


def expected_action(protocol: str) -> str:
    return base.protocol_expected_action(protocol)


def target_correct(protocol: str, action: str, selected_cells: list[str], selected_sources: list[str]) -> bool:
    return base.target_correct(protocol, action, selected_cells, selected_sources)


def contaminate_window(
    clean_window: pd.DataFrame,
    *,
    ood_pool: pd.DataFrame,
    pool_key: str,
    protocol: str,
    rng: np.random.Generator,
) -> pd.DataFrame:
    if protocol in base.PROTOCOLS:
        return base.contaminate_window(
            clean_window,
            ood_pool=ood_pool,
            pool_key=pool_key,
            protocol=protocol,
            rng=rng,
        )
    rate = protocol_rate(protocol)
    if rate is None:
        raise ValueError(f"Unknown protocol: {protocol}")
    window = clean_window.copy(deep=True)
    selected = base.positions_by_source_rate(window, source_idx=3, rate=rate, rng=rng)
    if len(selected) == 0:
        return window
    replace = len(selected) > len(ood_pool)
    ood_rows = ood_pool.iloc[rng.choice(len(ood_pool), size=len(selected), replace=replace)].reset_index(drop=True)
    window.loc[selected, "dataset_key"] = pool_key
    window.loc[selected, "dataset_name"] = base.POOL_NAMES[pool_key]
    window.loc[selected, "sample_id"] = ood_rows["sample_id"].to_numpy()
    window.loc[selected, "is_contaminated"] = True
    return window


def select_first_source(history: pd.DataFrame, mask: pd.Series, sort_columns: list[str]) -> tuple[str, list[str], list[str]] | None:
    strict = history[mask].sort_values(sort_columns + ["source_id"])
    if strict.empty:
        return None
    return "source_strict", [], [str(strict.iloc[0]["source_id"])]


def select_first_cell(regions: pd.DataFrame, mask: pd.Series, sort_columns: list[str]) -> tuple[str, list[str], list[str]] | None:
    cells = regions[mask].sort_values(sort_columns + ["cell_id"])
    if cells.empty:
        return None
    return "batch_quarantine", [str(cells.iloc[0]["cell_id"])], []


def supplemental_action(
    method: str,
    window: pd.DataFrame,
    regions: pd.DataFrame,
    history: pd.DataFrame,
    *,
    tau: float,
    alpha: float,
    global_p: float,
) -> tuple[str, list[str], list[str]]:
    if method == "BinomialOnlyAudit":
        action = select_first_source(
            history,
            history["binom_p_corrected"] <= alpha,
            ["binom_p_corrected"],
        )
        if action is not None:
            return action
        action = select_first_cell(
            regions,
            regions["binom_p_corrected"] <= alpha,
            ["binom_p_corrected"],
        )
        if action is not None:
            return action
        return "accept", [], []
    if method == "HypergeomOnlyAudit":
        action = select_first_source(
            history,
            history["hypergeom_p_corrected"] <= alpha,
            ["hypergeom_p_corrected"],
        )
        if action is not None:
            return action
        action = select_first_cell(
            regions,
            regions["hypergeom_p_corrected"] <= alpha,
            ["hypergeom_p_corrected"],
        )
        if action is not None:
            return action
        return "accept", [], []
    if method == "DualAudit":
        source_mask = (history["binom_p_corrected"] <= alpha) & (history["hypergeom_p_corrected"] <= alpha)
        action = select_first_source(history, source_mask, ["binom_p_corrected", "hypergeom_p_corrected"])
        if action is not None:
            return action
        cell_mask = (regions["binom_p_corrected"] <= alpha) & (regions["hypergeom_p_corrected"] <= alpha)
        action = select_first_cell(regions, cell_mask, ["binom_p_corrected", "hypergeom_p_corrected"])
        if action is not None:
            return action
        return "accept", [], []
    if method == "ProcessAlert":
        return base.method_action(
            "ProcessAlert",
            window,
            regions,
            history,
            tau=tau,
            alpha=alpha,
            global_p=global_p,
            mean_threshold=float("inf"),
            topk_trace_k=200,
        )
    raise ValueError(f"Unknown method: {method}")


def source3_history_row(history: pd.DataFrame, tau: float) -> dict[str, Any]:
    row = history[history["source_id"] == "source_3"]
    if row.empty:
        return {}
    row = row.iloc[0]
    expected_tail = float(row["n"] * tau)
    return {
        "history_samples": int(row["n"]),
        "history_polluted_images": int(row["contamination_count"]),
        "history_tail_count": int(row["tail_count"]),
        "history_expected_tail": expected_tail,
        "history_abnormal_tail_burden": float(max(0.0, row["tail_count"] - expected_tail)),
        "source_binom_p_corrected": float(row["binom_p_corrected"]),
        "source_hypergeom_p_corrected": float(row["hypergeom_p_corrected"]),
        "source_dual_pass": bool(row["source_strict_pass"]),
    }


def build_action_rows(args: argparse.Namespace) -> pd.DataFrame:
    scores = pd.read_csv(args.score_table, low_memory=False)
    reference = pd.read_csv(args.reference_table, low_memory=False)
    clean_pool = scores[scores["dataset_key"] == args.id_key].reset_index(drop=True)
    pool_frames = {pool: scores[scores["dataset_key"] == pool].reset_index(drop=True) for pool in OOD_POOLS}
    missing = [pool for pool, frame in pool_frames.items() if frame.empty]
    if missing:
        raise ValueError(f"Missing OOD pools in score table: {missing}")

    tail_threshold = float(np.quantile(reference[args.score_column].to_numpy(dtype=float), 1.0 - args.tau))
    score_lookup = scores[["dataset_key", "sample_id", args.score_column]].copy()
    rows: list[dict[str, Any]] = []

    for size_mode in SIZE_MODES:
        clean_rng = np.random.default_rng(base.stable_seed(args.seed, "clean", size_mode))
        clean_window = base.build_clean_window(
            clean_pool,
            source_count=args.source_count,
            batch_count=args.batch_count,
            size_mode=size_mode,
            rng=clean_rng,
        )
        for pool_key, ood_pool in pool_frames.items():
            for protocol in PROTOCOLS:
                rng = np.random.default_rng(base.stable_seed(args.seed, size_mode, pool_key, protocol))
                raw_window = contaminate_window(
                    clean_window,
                    ood_pool=ood_pool,
                    pool_key=pool_key,
                    protocol=protocol,
                    rng=rng,
                )
                window = base.attach_scores(
                    raw_window,
                    score_lookup,
                    score_column=args.score_column,
                    tail_threshold=tail_threshold,
                )
                regions = base.region_stats(window, tau=args.tau, alpha=args.alpha)
                history = base.source_history_stats(window, tau=args.tau, alpha=args.alpha)
                n_total = len(window)
                k_total = int(window["is_tail"].sum())
                global_p = float(binom.sf(k_total - 1, n_total, args.tau)) if k_total > 0 else 1.0
                base_meta = {
                    "id_dataset": "CIFAR-10",
                    "ood_key": pool_key,
                    "ood_pool": base.POOL_NAMES[pool_key],
                    "size_mode": size_mode,
                    "protocol": protocol,
                    "p4_rate": protocol_rate(protocol),
                    "expected_action": expected_action(protocol),
                    "score_column": args.score_column,
                    "total_samples": len(window),
                    "contaminated_samples": int(window["is_contaminated"].sum()),
                    "global_tail_count": k_total,
                    "global_burden_p": global_p,
                    "tail_threshold": tail_threshold,
                    **source3_history_row(history, args.tau),
                }
                for method in ABLATION_METHODS:
                    action, cells, sources = supplemental_action(
                        method,
                        window,
                        regions,
                        history,
                        tau=args.tau,
                        alpha=args.alpha,
                        global_p=global_p,
                    )
                    for sample_budget in SAMPLE_BUDGETS:
                        for audit_budget in AUDIT_BUDGETS:
                            evaluated = base.evaluate_action(
                                window,
                                method=method,
                                action=action,
                                selected_cell_ids=cells,
                                selected_source_ids=sources,
                                sample_budget=sample_budget,
                                audit_budget=audit_budget,
                                costs=DEFAULT_COSTS,
                            )
                            rows.append(
                                {
                                    **base_meta,
                                    **evaluated,
                                    "sample_budget": sample_budget,
                                    "audit_budget": audit_budget,
                                    "action_correct": action == base_meta["expected_action"],
                                    "target_correct": target_correct(protocol, action, cells, sources),
                                    "action_and_target_correct": (action == base_meta["expected_action"])
                                    and target_correct(protocol, action, cells, sources),
                                    "clean_false_action": protocol == "P0" and action != "accept",
                                    "p1_false_process_alert": protocol.startswith("P1_")
                                    and action in {"batch_quarantine", "source_strict"},
                                }
                            )
    return pd.DataFrame(rows)


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> np.ndarray:
    values = denominator.to_numpy(dtype=float)
    return np.where(values > 0, numerator.to_numpy(dtype=float) / values, np.nan)


def frame_to_markdown(frame: pd.DataFrame, max_rows: int | None = None) -> str:
    shown = frame if max_rows is None else frame.head(max_rows)
    fields = [str(col) for col in shown.columns]
    lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join("---" for _ in fields) + " |"]
    for _, row in shown.iterrows():
        values = []
        for col in shown.columns:
            value = row[col]
            if pd.isna(value):
                values.append("")
            elif isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_markdown_table(path: Path, frame: pd.DataFrame, max_rows: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(frame_to_markdown(frame, max_rows=max_rows) + "\n", encoding="utf-8")


def summarize_p4_curve(actions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    default = actions[
        (actions["method"] == "ProcessAlert")
        & (actions["sample_budget"] == 100)
        & (actions["audit_budget"] == 20)
        & (actions["protocol"].isin(P4_PROTOCOLS))
    ].copy()
    detail_cols = [
        "ood_pool",
        "size_mode",
        "protocol",
        "p4_rate",
        "action",
        "source_dual_pass",
        "history_polluted_images",
        "history_tail_count",
        "history_expected_tail",
        "history_abnormal_tail_burden",
        "source_binom_p_corrected",
        "source_hypergeom_p_corrected",
        "future_polluted_images",
        "future_blocked_polluted_images",
        "future_accepted_polluted_images",
        "future_delayed_clean_images",
        "checked_images",
        "checked_polluted_images",
        "total_cost",
    ]
    detail = default[detail_cols].sort_values(["p4_rate", "size_mode", "ood_pool"])
    overall = (
        default.groupby(["p4_rate", "size_mode"], as_index=False)
        .agg(
            rows=("ood_pool", "size"),
            source_strict_trigger_rate=("action", lambda s: float((s == "source_strict").mean())),
            mean_history_polluted=("history_polluted_images", "mean"),
            mean_history_tail_count=("history_tail_count", "mean"),
            mean_history_abnormal_tail_burden=("history_abnormal_tail_burden", "mean"),
            mean_future_polluted=("future_polluted_images", "mean"),
            mean_future_blocked_polluted=("future_blocked_polluted_images", "mean"),
            mean_future_accepted_polluted=("future_accepted_polluted_images", "mean"),
            mean_future_delayed_clean=("future_delayed_clean_images", "mean"),
            mean_checked_images=("checked_images", "mean"),
            mean_checked_polluted=("checked_polluted_images", "mean"),
            mean_total_cost=("total_cost", "mean"),
        )
        .sort_values(["p4_rate", "size_mode"])
    )
    overall["future_block_rate"] = safe_divide(overall["mean_future_blocked_polluted"], overall["mean_future_polluted"])
    overall["future_accept_rate"] = safe_divide(
        overall["mean_future_accepted_polluted"], overall["mean_future_polluted"]
    )
    return detail, overall


def summarize_ablation(actions: pd.DataFrame) -> pd.DataFrame:
    default = actions[(actions["sample_budget"] == 100) & (actions["audit_budget"] == 20)].copy()
    summary = (
        default.groupby(["method", "protocol"], as_index=False)
        .agg(
            rows=("ood_pool", "size"),
            action_accuracy=("action_correct", "mean"),
            target_accuracy=("action_and_target_correct", "mean"),
            clean_false_action_rate=("clean_false_action", "mean"),
            p1_false_process_alert_rate=("p1_false_process_alert", "mean"),
            source_strict_rate=("action", lambda s: float((s == "source_strict").mean())),
            batch_quarantine_rate=("action", lambda s: float((s == "batch_quarantine").mean())),
            sample_cleaning_rate=("action", lambda s: float((s == "sample_cleaning").mean())),
            accept_rate=("action", lambda s: float((s == "accept").mean())),
            mean_accepted_polluted=("accepted_polluted_images", "mean"),
            mean_blocked_polluted=("blocked_polluted_images", "mean"),
            mean_delayed_clean=("delayed_clean_images", "mean"),
            mean_total_cost=("total_cost", "mean"),
        )
        .sort_values(["protocol", "method"])
    )
    return summary


def summarize_budget(actions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    process = actions[actions["method"] == "ProcessAlert"].copy()
    summary = (
        process.groupby(["sample_budget", "audit_budget"], as_index=False)
        .agg(
            rows=("ood_pool", "size"),
            action_accuracy=("action_correct", "mean"),
            target_accuracy=("action_and_target_correct", "mean"),
            clean_false_action_rate=("clean_false_action", "mean"),
            p1_false_process_alert_rate=("p1_false_process_alert", "mean"),
            mean_checked_images=("checked_images", "mean"),
            mean_checked_polluted=("checked_polluted_images", "mean"),
            mean_quarantined_batches=("quarantined_batches", "mean"),
            mean_strict_sources=("strict_sources", "mean"),
            mean_accepted_polluted=("accepted_polluted_images", "mean"),
            mean_blocked_polluted=("blocked_polluted_images", "mean"),
            mean_delayed_clean=("delayed_clean_images", "mean"),
            mean_total_cost=("total_cost", "mean"),
        )
        .sort_values(["sample_budget", "audit_budget"])
    )
    summary["blocked_polluted_per_cost"] = safe_divide(summary["mean_blocked_polluted"], summary["mean_total_cost"])

    p4 = process[process["protocol"].isin(P4_PROTOCOLS)].copy()
    p4_summary = (
        p4.groupby(["sample_budget", "audit_budget", "p4_rate"], as_index=False)
        .agg(
            rows=("ood_pool", "size"),
            source_strict_trigger_rate=("action", lambda s: float((s == "source_strict").mean())),
            mean_checked_images=("checked_images", "mean"),
            mean_checked_polluted=("checked_polluted_images", "mean"),
            mean_future_polluted=("future_polluted_images", "mean"),
            mean_future_blocked_polluted=("future_blocked_polluted_images", "mean"),
            mean_future_accepted_polluted=("future_accepted_polluted_images", "mean"),
            mean_future_delayed_clean=("future_delayed_clean_images", "mean"),
            mean_total_cost=("total_cost", "mean"),
        )
        .sort_values(["p4_rate", "sample_budget", "audit_budget"])
    )
    p4_summary["future_block_rate"] = safe_divide(
        p4_summary["mean_future_blocked_polluted"], p4_summary["mean_future_polluted"]
    )
    return summary, p4_summary


def write_figures(report_dir: Path, p4_overall: pd.DataFrame, budget_summary: pd.DataFrame) -> None:
    figure_dir = report_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for size_mode, group in p4_overall.groupby("size_mode"):
        ax.plot(group["p4_rate"] * 100.0, group["future_block_rate"], marker="o", label=size_mode)
    ax.set_xlabel("P4 persistent contamination rate (%)")
    ax.set_ylabel("Future pollution block rate")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("P4 source-strict future blocking curve")
    ax.legend(title="Source size")
    fig.tight_layout()
    fig.savefig(figure_dir / "p4_future_block_rate_curve.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for sample_budget, group in budget_summary.groupby("sample_budget"):
        ax.plot(group["audit_budget"], group["mean_total_cost"], marker="o", label=f"B={sample_budget}")
    ax.set_xlabel("Per-batch audit budget h")
    ax.set_ylabel("Mean total cost")
    ax.set_title("ProcessAlert B/h budget sensitivity")
    ax.legend(title="Sample budget")
    fig.tight_layout()
    fig.savefig(figure_dir / "budget_sensitivity_cost.png", dpi=180)
    plt.close(fig)


def write_report(
    report_dir: Path,
    manifest: dict[str, Any],
    p4_overall: pd.DataFrame,
    ablation: pd.DataFrame,
    budget_summary: pd.DataFrame,
) -> None:
    process_ablation = ablation[
        ablation["method"].isin(["BinomialOnlyAudit", "HypergeomOnlyAudit", "DualAudit", "ProcessAlert"])
    ].copy()
    key_budget = budget_summary[
        (budget_summary["sample_budget"].isin([50, 100, 200]))
        & (budget_summary["audit_budget"].isin([10, 20, 50]))
    ].copy()
    lines = [
        "# ProcessAlert Supplemental Audit Grid",
        "",
        "## Scope",
        "",
        "- This is an action/audit supplement only: no model training, no new detector, no multi-seed run.",
        "- ID: CIFAR-10; scorer: corrected kNN; tau=0.05; alpha=0.01.",
        "- OOD pools: CIFAR-100, TinyImageNet, MNIST, SVHN, Textures/DTD, Places365.",
        "- Synthetic provenance: 5 sources x 10 batches, equal and unequal source-size modes.",
        "",
        "## P4 Rate Curve",
        "",
        frame_to_markdown(p4_overall),
        "",
        "## Binomial/Hypergeometric Ablation",
        "",
        "The ablation rows isolate process-test triggers. `ProcessAlert` adds the full fallback action policy and cost execution.",
        "",
        frame_to_markdown(process_ablation, max_rows=80),
        "",
        "## Audit Budget Sensitivity",
        "",
        frame_to_markdown(key_budget),
        "",
        "## Interpretation Boundary",
        "",
        "- The P4 curve measures whether source-history evidence plus future top-h review blocks future pollution; it is not a model-accuracy result.",
        "- `BinomialOnlyAudit` tests abnormal burden only, while `HypergeomOnlyAudit` tests concentration given the global tail count. The dual rows require both.",
        "- Budget sensitivity changes review execution (`B` and `h`), not the underlying sample scorer or thresholds.",
        "- These results are controlled synthetic-provenance evidence and should not be written as production data-lake guarantees.",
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

    actions = build_action_rows(args)
    actions.to_csv(table_dir / "raw_action_grid.csv", index=False)

    p4_detail, p4_overall = summarize_p4_curve(actions)
    ablation = summarize_ablation(actions)
    budget_summary, budget_p4 = summarize_budget(actions)

    p4_detail.to_csv(table_dir / "p4_rate_curve_detail.csv", index=False)
    p4_overall.to_csv(table_dir / "p4_rate_curve_overall.csv", index=False)
    ablation.to_csv(table_dir / "audit_ablation_summary.csv", index=False)
    budget_summary.to_csv(table_dir / "budget_sensitivity_summary.csv", index=False)
    budget_p4.to_csv(table_dir / "budget_sensitivity_p4.csv", index=False)
    write_markdown_table(table_dir / "p4_rate_curve_overall.md", p4_overall)
    write_markdown_table(table_dir / "audit_ablation_summary.md", ablation, max_rows=200)
    write_markdown_table(table_dir / "budget_sensitivity_summary.md", budget_summary)
    write_markdown_table(table_dir / "budget_sensitivity_p4.md", budget_p4, max_rows=200)

    write_figures(args.report_dir, p4_overall, budget_summary)

    manifest = {
        "script": "experiments/run_processalert_supplemental_audits.py",
        "report_dir": str(args.report_dir),
        "score_table": str(args.score_table),
        "reference_table": str(args.reference_table),
        "seed": args.seed,
        "id_key": args.id_key,
        "score_column": args.score_column,
        "ood_pools": OOD_POOLS,
        "size_modes": SIZE_MODES,
        "protocols": PROTOCOLS,
        "ablation_methods": ABLATION_METHODS,
        "sample_budgets": SAMPLE_BUDGETS,
        "audit_budgets": AUDIT_BUDGETS,
        "costs": DEFAULT_COSTS,
        "tau": args.tau,
        "alpha": args.alpha,
        "elapsed_seconds": time.time() - start,
    }
    (args.report_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_report(args.report_dir, manifest, p4_overall, ablation, budget_summary)


if __name__ == "__main__":
    main()
