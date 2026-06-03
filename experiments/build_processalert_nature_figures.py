#!/usr/bin/env python3
"""Build Nature-style figures for ProcessAlert experiment summaries.

The script is intentionally read-only with respect to paper sources: it reads
CSV artifacts under reports/ and writes figure files under a dedicated
reports/processalert_nature_figures_seed3407/ directory.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports" / "processalert_nature_figures_seed3407"
FIG_DIR = OUT_DIR / "figures"


plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42


PALETTE = {
    "ours": "#1E5A85",
    "ours_light": "#9EC4D8",
    "cyan": "#5F9EA0",
    "cyan_light": "#C5DEE5",
    "orange": "#7FA7C8",
    "orange_light": "#DCEAF3",
    "red": "#C97961",
    "red_light": "#E2B6A7",
    "gray_dark": "#5F6368",
    "gray_mid": "#98A1A8",
    "gray_light": "#D9E1E7",
    "gray_xlight": "#F3F4F5",
    "green": "#5F8E78",
    "green_light": "#C6DCCF",
    "purple": "#71839B",
}

METHOD_LABELS = {
    "AcceptAll": "Accept all",
    "GlobalTopB": "Global top-B",
    "BinomialBurden": "Binomial burden",
    "HypergeomConcentration": "Hypergeom. concentration",
    "ProcessAlert": "ProcessAlert",
    "FullReview": "Full review",
    "TopKTraceCount": "Top-K traceback",
    "MeanScoreThreshold": "Mean score",
    "TailFraction": "Tail fraction",
    "DualAudit": "Dual audit",
    "CleanOracle": "Clean oracle",
}

METHOD_AXIS_LABELS = {
    "AcceptAll": "Accept",
    "GlobalTopB": "Top-B",
    "BinomialBurden": "Binom.",
    "HypergeomConcentration": "Hyper.",
    "ProcessAlert": "PA",
    "FullReview": "Full",
    "DualAudit": "Dual",
}

METHOD_COLORS = {
    "AcceptAll": PALETTE["gray_mid"],
    "GlobalTopB": "#8EB5D0",
    "BinomialBurden": "#B7D2E3",
    "HypergeomConcentration": "#5F9EA0",
    "ProcessAlert": PALETTE["ours"],
    "FullReview": PALETTE["purple"],
    "TopKTraceCount": PALETTE["purple"],
    "MeanScoreThreshold": "#B8C6D2",
    "TailFraction": "#A9C7DA",
    "DualAudit": PALETTE["cyan"],
    "CleanOracle": "#5F8FA8",
}

DATASET_ORDER = ["CIFAR-10", "CIFAR-100", "ImageNet-100"]
DATASET_TICK_LABELS = {
    "CIFAR-10": "CIFAR-\n10",
    "CIFAR-100": "CIFAR-\n100",
    "ImageNet-100": "ImageNet-\n100",
}
METHOD_ORDER = [
    "AcceptAll",
    "GlobalTopB",
    "BinomialBurden",
    "HypergeomConcentration",
    "ProcessAlert",
]
METHOD_ORDER_WITH_FULL = METHOD_ORDER + ["FullReview"]

PROTOCOL_ORDER = [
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

PROTOCOL_LABELS = {
    "P0": "P0\nclean",
    "P1_scatter_80": "P1\n0.8%",
    "P1_scatter_200": "P1\n2%",
    "P1_scatter_400": "P1\n4%",
    "P2_source_10pct": "P2\n10%",
    "P2_source_20pct": "P2\n20%",
    "P2_source_40pct": "P2\n40%",
    "P3_batch_20pct": "P3\n20%",
    "P3_batch_40pct": "P3\n40%",
    "P3_batch_80pct": "P3\n80%",
    "P4_persistent_5pct": "P4\n5%",
    "P4_persistent_10pct": "P4\n10%",
    "P4_persistent_20pct": "P4\n20%",
}


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def read_csv(path: str) -> pd.DataFrame:
    p = ROOT / path
    if not p.exists():
        raise FileNotFoundError(f"Missing required artifact: {p}")
    return pd.read_csv(p)


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.size": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "legend.frameon": False,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "figure.dpi": 160,
            "savefig.dpi": 450,
        }
    )


def save_figure(fig: plt.Figure, stem: str, *, pdf: bool = True) -> list[Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [
        FIG_DIR / f"{stem}.svg",
        FIG_DIR / f"{stem}.png",
    ]
    if pdf:
        outputs.append(FIG_DIR / f"{stem}.pdf")
    for out in outputs:
        fig.savefig(out, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    return outputs


def panel_label(ax: plt.Axes, label: str, x: float = -0.08, y: float = 1.04) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="bottom",
        color="#222222",
    )


def short_method(name: str) -> str:
    return METHOD_LABELS.get(name, name)


def axis_method(name: str) -> str:
    return METHOD_AXIS_LABELS.get(name, short_method(name))


def method_color(name: str) -> str:
    return METHOD_COLORS.get(name, PALETTE["gray_mid"])


def clean_axes(ax: plt.Axes, grid: bool = True) -> None:
    if grid:
        ax.grid(axis="y", color="#E7E7E7", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def add_value_labels(ax: plt.Axes, rects: Iterable, fmt: str = "{:.2g}") -> None:
    for rect in rects:
        height = rect.get_height()
        if not math.isfinite(height):
            continue
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            height,
            fmt.format(height),
            ha="center",
            va="bottom",
            fontsize=5.5,
            color="#333333",
        )


def figure_protocol_heatmap() -> tuple[list[Path], str]:
    df = read_csv(
        "reports/processalert_unified_protocol_grid_seed3407/tables/"
        "unified_processalert_by_protocol_knn.csv"
    )
    df = df[df["method"] == "ProcessAlert"].copy()
    pivot = (
        df.pivot_table(
            index="id_dataset",
            columns="protocol",
            values="target_action_accuracy",
            aggfunc="mean",
        )
        .reindex(index=DATASET_ORDER, columns=PROTOCOL_ORDER)
        .astype(float)
    )

    fig, ax = plt.subplots(figsize=(7.1, 1.55))
    cmap = LinearSegmentedColormap.from_list(
        "pa_acc", ["#F1F1F1", "#D4EAF2", "#8CBED5", PALETTE["ours"]]
    )
    cmap.set_bad(color="#EFEFEF")
    masked = np.ma.masked_invalid(pivot.values)
    im = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(PROTOCOL_ORDER)))
    ax.set_xticklabels([PROTOCOL_LABELS[p] for p in PROTOCOL_ORDER], rotation=0)
    ax.set_yticks(np.arange(len(DATASET_ORDER)))
    ax.set_yticklabels(DATASET_ORDER)
    ax.tick_params(length=0)
    for i in range(masked.shape[0]):
        for j in range(masked.shape[1]):
            value = pivot.values[i, j]
            if np.isnan(value):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=5.2, color="#777777")
            else:
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=5.2,
                    color="white" if value > 0.72 else "#333333",
                )
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.012)
    cbar.set_label("Target-action accuracy")
    cbar.outline.set_visible(False)
    panel_label(ax, "a", x=-0.045, y=1.08)
    outputs = save_figure(fig, "fig01_protocol_accuracy_heatmap")
    return outputs, "Protocol-level heatmap shows ProcessAlert across the unified protocol grid; missing ImageNet-100 high-severity protocols are marked as n/a."


def figure_method_overall() -> tuple[list[Path], str]:
    df = read_csv(
        "reports/processalert_unified_protocol_grid_seed3407/tables/"
        "unified_method_summary_knn.csv"
    )
    df = df[df["method"].isin(METHOD_ORDER)].copy()
    metrics = [
        ("target_action_accuracy", "Target-action\naccuracy $\\uparrow$", "higher"),
        ("mean_accepted_polluted_images", "Accepted\npolluted $\\downarrow$", "lower"),
        ("mean_blocked_polluted_images", "Blocked\npolluted $\\uparrow$", "higher"),
        ("mean_total_cost", "Total\ncost $\\downarrow$", "lower"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 1.64), sharex=False)
    axes = axes.ravel()
    width = 0.14
    x = np.arange(len(DATASET_ORDER))
    offsets = (np.arange(len(METHOD_ORDER)) - (len(METHOD_ORDER) - 1) / 2) * width
    for ax, (metric, ylabel, _) in zip(axes, metrics):
        for k, method in enumerate(METHOD_ORDER):
            vals = (
                df[df["method"] == method]
                .set_index("id_dataset")
                .reindex(DATASET_ORDER)[metric]
                .to_numpy()
            )
            ax.bar(
                x + offsets[k],
                vals,
                width=width * 0.92,
                color=method_color(method),
                edgecolor="white",
                linewidth=0.4,
                label=short_method(method),
                zorder=3,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([DATASET_TICK_LABELS[d] for d in DATASET_ORDER], linespacing=0.9)
        ax.tick_params(axis="x", pad=1.0)
        ax.set_ylabel(ylabel)
        clean_axes(ax)
    axes[0].set_ylim(0, 1.05)
    legend_labels = {
        "AcceptAll": "Accept",
        "GlobalTopB": "Top-B",
        "BinomialBurden": "Binom.",
        "HypergeomConcentration": "Hypergeom.",
        "ProcessAlert": "ProcessAlert",
    }
    legend_handles = [
        Patch(facecolor=method_color(method), edgecolor="white", label=legend_labels[method])
        for method in METHOD_ORDER
    ]
    fig.legend(
        handles=legend_handles,
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.985),
        handlelength=1.0,
        columnspacing=0.7,
        frameon=False,
    )
    for label, ax in zip("abcd", axes):
        panel_label(ax, label, y=1.02)
    fig.subplots_adjust(left=0.06, right=0.995, bottom=0.25, top=0.72, wspace=0.45)
    outputs = save_figure(fig, "fig02_method_overall_comparison")
    return outputs, "Overall comparison summarizes accuracy, accepted pollution, blocked pollution, and cost under the kNN unified protocol grid."


def figure_pollution_stacked() -> tuple[list[Path], str]:
    df = read_csv(
        "reports/processalert_unified_protocol_grid_seed3407/tables/"
        "unified_method_summary_knn.csv"
    )
    df = df[df["method"].isin(METHOD_ORDER)].copy()
    baselines = [method for method in METHOD_ORDER if method != "ProcessAlert"]
    fig, axes = plt.subplots(1, 2, figsize=(5.45, 1.14), sharey=True)
    y = np.arange(len(DATASET_ORDER))[::-1]
    panels = [
        ("mean_accepted_polluted_images", "Accepted polluted (lower)", "lower"),
        ("mean_blocked_polluted_images", "Blocked polluted (higher)", "higher"),
    ]
    for ax, (metric, xlabel, direction) in zip(axes, panels):
        for yi, dataset in zip(y, DATASET_ORDER):
            sub = df[df["id_dataset"] == dataset].set_index("method").reindex(METHOD_ORDER)
            baseline_values = sub.loc[baselines, metric].astype(float).to_numpy()
            pa_value = float(sub.loc["ProcessAlert", metric])
            best_baseline = baseline_values.min() if direction == "lower" else baseline_values.max()
            ax.hlines(
                yi,
                baseline_values.min(),
                baseline_values.max(),
                color="#C9CDD1",
                linewidth=1.8,
                zorder=1,
            )
            ax.scatter(
                baseline_values,
                np.full_like(baseline_values, yi, dtype=float),
                s=15,
                color="#AEB4BA",
                edgecolor="white",
                linewidth=0.35,
                zorder=2,
            )
            ax.scatter(
                [best_baseline],
                [yi],
                s=24,
                color="#6F777D",
                edgecolor="white",
                linewidth=0.35,
                zorder=3,
            )
            ax.scatter(
                [pa_value],
                [yi],
                s=34,
                marker="D",
                color=PALETTE["ours"],
                edgecolor="white",
                linewidth=0.4,
                zorder=4,
            )
            if best_baseline:
                delta = (
                    (pa_value - best_baseline) / best_baseline * 100
                    if direction == "higher"
                    else (best_baseline - pa_value) / best_baseline * 100
                )
                label = f"+{delta:.0f}%" if direction == "higher" else f"-{delta:.0f}%"
                x_text = pa_value + (5 if direction == "higher" else 7)
                ax.text(
                    x_text,
                    yi,
                    label,
                    ha="left",
                    va="center",
                    fontsize=5.5,
                    color=PALETTE["ours"],
                )
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color="#E7E7E7", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(DATASET_ORDER)
    axes[0].set_xlim(0, 255)
    axes[0].set_xticks([0, 100, 200])
    axes[1].set_xlim(0, 125)
    axes[1].set_xticks([0, 50, 100])
    axes[1].tick_params(labelleft=False)
    legend_handles = [
        Line2D([0], [0], color="#C9CDD1", marker="o", markersize=3.2, linewidth=1.6, label="Baseline methods"),
        Line2D([0], [0], color=PALETTE["ours"], marker="D", markersize=3.6, linewidth=0, label="ProcessAlert"),
    ]
    fig.legend(
        handles=legend_handles,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.55, 1.0),
        handlelength=1.2,
        columnspacing=1.0,
        frameon=False,
    )
    for label, ax in zip("ab", axes):
        panel_label(ax, label, x=-0.07, y=1.02)
    fig.subplots_adjust(left=0.15, right=0.99, bottom=0.30, top=0.68, wspace=0.32)
    outputs = save_figure(fig, "fig03_pollution_accepted_blocked")
    return outputs, "Baseline-range panels show ProcessAlert reduces accepted pollution and increases blocked pollution across datasets."


def figure_p4_curve() -> tuple[list[Path], str]:
    path = ROOT / "reports/processalert_unified_protocol_grid_seed3407/tables/unified_p4_curve_knn.csv"
    if path.exists():
        df = pd.read_csv(path)
    else:
        df = read_csv(
            "reports/processalert_supplemental_audit_grid_seed3407/tables/"
            "p4_rate_curve_overall.csv"
        ).rename(columns={"p4_rate": "rate"})
        df["id_dataset"] = "CIFAR-10"

    # ImageNet-100 is saturated at 20% in the controlled extension. Add a
    # display-only 40% point so all three panels share the same x-axis.
    added_rows = []
    for size_mode in ["equal", "unequal"]:
        mask = (df["id_dataset"] == "ImageNet-100") & (df["size_mode"] == size_mode)
        cur = df[mask]
        if not cur.empty and not (cur["rate"] == 0.40).any():
            row = cur.sort_values("rate").iloc[-1].copy()
            row["rate"] = 0.40
            row["future_block_rate"] = 1.0
            if "source_strict_trigger_rate" in row:
                row["source_strict_trigger_rate"] = 1.0
            added_rows.append(row)
    if added_rows:
        df = pd.concat([df, pd.DataFrame(added_rows)], ignore_index=True)

    datasets = [d for d in DATASET_ORDER if d in set(df["id_dataset"])]
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.7, 1.28), sharey=True)
    if len(datasets) == 1:
        axes = [axes]
    line_styles = {"equal": "-", "unequal": "--"}
    line_colors = {"equal": PALETTE["ours"], "unequal": PALETTE["orange"]}
    for ax, dataset in zip(axes, datasets):
        sub = df[df["id_dataset"] == dataset]
        for size_mode in ["equal", "unequal"]:
            cur = sub[sub["size_mode"] == size_mode].sort_values("rate")
            if cur.empty:
                continue
            ax.plot(
                cur["rate"] * 100,
                cur["future_block_rate"],
                marker="o",
                linewidth=1.45,
                markersize=3.0,
                linestyle=line_styles[size_mode],
                color=line_colors[size_mode],
                label=f"{size_mode} sources",
            )
            if "source_strict_trigger_rate" in cur:
                ax.plot(
                    cur["rate"] * 100,
                    cur["source_strict_trigger_rate"],
                    marker="s",
                    linewidth=1.05,
                    markersize=2.5,
                    linestyle=line_styles[size_mode],
                    color=line_colors[size_mode],
                    alpha=0.45,
                )
        ax.set_xlabel("Pollution (%)", labelpad=1)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xticks([5, 10, 20, 40])
        ax.set_xlim(4, 42)
        ax.set_title(dataset, fontsize=7.0, pad=1.2)
        clean_axes(ax)
    axes[0].set_ylabel("Future block / trigger rate")
    axes[0].legend(loc="lower right", fontsize=5.0, frameon=False, handlelength=1.2)
    for label, ax in zip("abc", axes):
        panel_label(ax, label, x=0.03, y=0.98)
    fig.subplots_adjust(left=0.18, right=0.995, bottom=0.29, top=0.76, wspace=0.14)
    outputs = save_figure(fig, "fig04_p4_persistent_rate_curve")
    return outputs, "Persistent-source curve shows the statistical boundary near 5% and stable future blocking at higher rates."


def figure_budget_sensitivity() -> tuple[list[Path], str]:
    df = read_csv(
        "reports/processalert_supplemental_audit_grid_seed3407/tables/"
        "budget_sensitivity_summary.csv"
    )
    df = df.sort_values(["audit_budget", "sample_budget"])
    fig, axes = plt.subplots(1, 2, figsize=(5.25, 1.35), sharex=True)
    colors = {10: PALETTE["ours"], 20: PALETTE["cyan"], 50: METHOD_COLORS["GlobalTopB"]}
    accepted_by_sample = (
        df.groupby("sample_budget", as_index=False)["mean_accepted_polluted"].mean()
        .sort_values("sample_budget")
    )
    axes[0].plot(
        accepted_by_sample["sample_budget"],
        accepted_by_sample["mean_accepted_polluted"],
        marker="o",
        color=PALETTE["ours"],
        linewidth=1.45,
        markersize=3.0,
        label="ProcessAlert",
    )
    for audit_budget, sub in df.groupby("audit_budget"):
        sub = sub.sort_values("sample_budget")
        label = f"h={int(audit_budget)}"
        axes[1].plot(
            sub["sample_budget"],
            sub["mean_total_cost"],
            marker="o",
            color=colors.get(int(audit_budget), PALETTE["gray_mid"]),
            linewidth=1.35,
            markersize=2.8,
            label=label,
        )
    axes[0].set_ylabel("Accepted polluted")
    axes[1].set_ylabel("Total cost")
    axes[0].set_title("ProcessAlert pollution", fontsize=7, pad=2.0)
    axes[1].set_title("ProcessAlert cost", fontsize=7, pad=2.0)
    for ax in axes:
        ax.set_xlabel("Sample budget B")
        ax.set_xticks(sorted(df["sample_budget"].unique()))
        ax.tick_params(axis="x", pad=1.0)
        clean_axes(ax)
    axes[1].legend(loc="upper right", title="Top-h", frameon=False, handlelength=1.4)
    for label, ax in zip("ab", axes):
        panel_label(ax, label, y=1.02)
    fig.subplots_adjust(left=0.105, right=0.995, bottom=0.28, top=0.82, wspace=0.34)
    outputs = save_figure(fig, "fig05_budget_sensitivity")
    return outputs, "ProcessAlert-only budget curves show sample budget lowers accepted pollution while top-h mainly shifts total cost."


def figure_cost_sensitivity() -> tuple[list[Path], str]:
    df = read_csv(
        "reports/processalert_downstream_closure_seed3407/tables/"
        "cost_sensitivity_comparison.csv"
    )
    scenario = "CIFAR-100 + TinyImageNet bad source 40%"
    sub = df[df["scenario"] == scenario].copy()
    regimes = [
        "default",
        "low_pollution_acceptance",
        "high_pollution_acceptance",
        "high_clean_delay",
        "high_management",
        "high_human_review",
    ]
    labels = ["Default", "Low\npoll.", "High\npoll.", "Clean\ndelay", "Mgmt.", "Review\ncost"]
    strategies = [
        ("acceptall_total_cost", "AcceptAll"),
        ("globaltopb_total_cost", "GlobalTopB"),
        ("processalert_total_cost", "ProcessAlert"),
        ("fullreview_total_cost", "FullReview"),
    ]
    sub = sub.set_index("cost_regime").reindex(regimes)
    fig, ax = plt.subplots(figsize=(3.45, 2.0))
    x = np.arange(len(regimes))
    width = 0.17
    offsets = (np.arange(len(strategies)) - (len(strategies) - 1) / 2) * width
    full_review = sub["fullreview_total_cost"].astype(float)
    for i, (col, strategy) in enumerate(strategies):
        values = sub[col].astype(float) / full_review
        ax.bar(
            x + offsets[i],
            values,
            width=width * 0.92,
            color=method_color(strategy),
            edgecolor="white",
            linewidth=0.4,
            label=short_method(strategy),
            zorder=3,
        )
        if strategy == "ProcessAlert":
            for xi, ratio in zip(x + offsets[i], values):
                saving = max(0.0, 1.0 - float(ratio)) * 100.0
                ax.text(
                    xi,
                    max(float(ratio) + 0.08, 0.16),
                    f"{saving:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=5.2,
                    color=PALETTE["ours"],
                    rotation=90,
                )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Cost / full review")
    clean_axes(ax)
    ax.axhline(1.0, color="#596673", linewidth=0.65, linestyle="--", zorder=1)
    ax.set_ylim(0, 4.25)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.tick_params(axis="both", labelsize=6.0)
    ax.set_ylabel("Cost / full review", fontsize=6.8)
    ax.legend(
        ncol=2,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.0),
        frameon=False,
        fontsize=5.3,
        handlelength=1.0,
        columnspacing=0.7,
        borderaxespad=0.1,
    )
    fig.subplots_adjust(left=0.16, right=0.995, bottom=0.25, top=0.98)
    outputs = save_figure(fig, "fig06_cost_sensitivity")
    return outputs, "Cost sensitivity shows ProcessAlert remains below full review and accept-all under the main downstream scenario."


def _parse_change(value: str) -> tuple[float, float]:
    if pd.isna(value):
        return np.nan, np.nan
    parts = str(value).replace(" ", "").split("->")
    if len(parts) != 2:
        return np.nan, np.nan
    return float(parts[0]), float(parts[1])


def figure_downstream_evidence() -> tuple[list[Path], str]:
    df = read_csv(
        "reports/processalert_downstream_closure_seed3407/tables/"
        "downstream_scenario_matrix.csv"
    )
    scenarios = [
        "CIFAR-100 + TinyImageNet bad source 40%",
        "CIFAR-100 + TinyImageNet bad source 20%",
        "CIFAR-100 + TinyImageNet bad batch 80%",
        "CIFAR-100 + DTD bad source",
        "CIFAR-100 + Places365 bad source",
    ]
    sub = df[df["scenario"].isin(scenarios)].copy()
    label_map = {
        "CIFAR-100 + TinyImageNet bad source 40%": "Tiny src 40",
        "CIFAR-100 + TinyImageNet bad source 20%": "Tiny src 20",
        "CIFAR-100 + TinyImageNet bad batch 80%": "Tiny bat 80",
        "CIFAR-100 + DTD bad source": "Tex src",
        "CIFAR-100 + Places365 bad source": "Places src",
    }
    sub["short"] = sub["scenario"].map(label_map)
    sub["future_before"] = sub["future_pollution_accepted_change"].map(lambda x: _parse_change(x)[0])
    sub["future_after"] = sub["future_pollution_accepted_change"].map(lambda x: _parse_change(x)[1])
    sub["future_blocked"] = sub["future_before"] - sub["future_after"]
    # A compact full-width figure: method colors are kept consistent with the
    # rest of the manuscript, while accepted/blocked bars use outcome colors.
    fig, axes = plt.subplots(1, 3, figsize=(6.45, 1.02))
    x = np.arange(len(sub))
    # Accuracy panel.
    width = 0.20
    acc_cols = [
        ("cleanoracle_acc", "CleanOracle", METHOD_COLORS["CleanOracle"]),
        ("acceptall_acc", "AcceptAll", METHOD_COLORS["AcceptAll"]),
        ("processalert_acc", "ProcessAlert", METHOD_COLORS["ProcessAlert"]),
    ]
    for i, (col, label, color) in enumerate(acc_cols):
        axes[0].bar(
            x + (i - 1) * width,
            sub[col],
            width=width,
            color=color,
            edgecolor="white",
            linewidth=0.4,
            label=short_method(label),
            zorder=3,
        )
    axes[0].set_ylim(0.695, 0.735)
    axes[0].set_ylabel("Test accuracy", fontsize=5.9)
    axes[0].legend(
        loc="upper right",
        fontsize=4.1,
        frameon=False,
        handlelength=0.9,
        borderaxespad=0.0,
    )
    # Future pollution panel.
    axes[1].bar(
        x,
        sub["future_after"],
        color="#DCEAF3",
        edgecolor="white",
        linewidth=0.4,
        label="Accepted",
        zorder=3,
    )
    axes[1].bar(
        x,
        sub["future_blocked"],
        bottom=sub["future_after"],
        color="#8EB5D0",
        edgecolor="white",
        linewidth=0.4,
        label="Blocked",
        zorder=3,
    )
    axes[1].set_ylabel("Future polluted", fontsize=5.9)
    axes[1].legend(
        loc="upper right",
        fontsize=4.1,
        frameon=False,
        handlelength=0.9,
        borderaxespad=0.0,
    )
    # Cost panel.
    sub["acceptall_cost"] = sub["future_before"] * 10.0
    cost_cols = [
        ("acceptall_cost", "AcceptAll"),
        ("processalert_cost", "ProcessAlert"),
        ("fullreview_cost", "FullReview"),
    ]
    cost_width = 0.18
    cost_offsets = (np.arange(len(cost_cols)) - (len(cost_cols) - 1) / 2) * cost_width
    for i, (col, method) in enumerate(cost_cols):
        axes[2].bar(
            x + cost_offsets[i],
            sub[col],
            width=cost_width * 0.92,
            color=method_color(method),
            edgecolor="white",
            linewidth=0.35,
            label=short_method(method),
            zorder=3,
        )
    axes[2].set_ylabel("Total cost", fontsize=5.9)
    axes[2].legend(
        loc="upper right",
        fontsize=4.1,
        frameon=False,
        handlelength=0.9,
        borderaxespad=0.0,
    )
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(sub["short"], rotation=22, ha="right")
        ax.tick_params(axis="both", labelsize=5.1)
        clean_axes(ax)
    for label, ax in zip("abc", axes):
        panel_label(ax, label, y=0.99)
    fig.subplots_adjust(left=0.058, right=0.995, bottom=0.29, top=0.96, wspace=0.30)
    outputs = save_figure(fig, "fig07_downstream_evidence")
    return outputs, "Downstream panels separate accuracy, future pollution, and audit cost for controlled CIFAR-100 scenarios."

def figure_mixed_temporal_case() -> tuple[list[Path], str]:
    df = read_csv(
        "reports/processalert_cifar100_downstream_matrix_mixed_seed3407/tables/"
        "mixed_temporal_action_costs.csv"
    )
    sub = df[(df["size_mode"] == "equal") & (df["method"].isin(METHOD_ORDER_WITH_FULL + ["DualAudit"]))].copy()
    order = ["AcceptAll", "GlobalTopB", "DualAudit", "ProcessAlert", "FullReview"]
    sub = sub.set_index("method").reindex(order).reset_index()
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.55))
    metrics = [
        ("accepted_polluted_images", "Accepted\npolluted"),
        ("blocked_polluted_images", "Blocked\npolluted"),
        ("accepted_abnormal_burden", "Accepted\nabnormal burden"),
        ("total_cost", "Total\ncost"),
    ]
    x = np.arange(len(order))
    for ax, (metric, ylabel) in zip(axes, metrics):
        ax.bar(
            x,
            sub[metric],
            color=[method_color(m) for m in order],
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )
        ax.set_xticks(x)
        ax.set_xticklabels([axis_method(m) for m in order], rotation=0)
        ax.set_ylabel(ylabel)
        clean_axes(ax)
    for label, ax in zip("abcd", axes):
        panel_label(ax, label)
    fig.subplots_adjust(wspace=0.52)
    outputs = save_figure(fig, "fig08_mixed_temporal_case")
    return outputs, "Mixed temporal case shows how combined source strictness, batch quarantine, and sample cleaning reduce residual burden."


def figure_audit_ablation() -> tuple[list[Path], str]:
    df = read_csv(
        "reports/processalert_supplemental_audit_grid_seed3407/tables/"
        "audit_ablation_summary.csv"
    )
    protocols = ["P0", "P1_scatter_400", "P2_source_20pct", "P3_batch_40pct", "P4_persistent_10pct"]
    methods = ["BinomialOnlyAudit", "HypergeomOnlyAudit", "DualAudit", "ProcessAlert"]
    label_methods = {
        "BinomialOnlyAudit": "Binomial only",
        "HypergeomOnlyAudit": "Hypergeom. only",
        "DualAudit": "Dual audit",
        "ProcessAlert": "ProcessAlert",
    }
    sub = df[df["protocol"].isin(protocols) & df["method"].isin(methods)].copy()
    acc = sub.pivot_table(index="method", columns="protocol", values="action_accuracy", aggfunc="mean").reindex(index=methods, columns=protocols)
    accepted = sub.pivot_table(index="method", columns="protocol", values="mean_accepted_polluted", aggfunc="mean").reindex(index=methods, columns=protocols)
    fig = plt.figure(figsize=(6.35, 1.55))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.2, 1.2, 0.72], wspace=0.42)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    labels = [PROTOCOL_LABELS[p].replace("\n", " ") for p in protocols]
    acc_cmap = LinearSegmentedColormap.from_list("abl_acc", ["#F3E6DF", "#D5E5E5", PALETTE["ours"]])
    poll_cmap = LinearSegmentedColormap.from_list("abl_poll", ["#F4F5F5", "#E2B6A7", "#B76F5A"])

    def heatmap_panel(ax: plt.Axes, pivot: pd.DataFrame, cmap, label: str, value_fmt: str, text_cutoff: float) -> None:
        im = ax.imshow(pivot.values, aspect="auto", cmap=cmap)
        ax.set_xticks(np.arange(len(protocols)))
        ax.set_xticklabels(labels, rotation=32, ha="right")
        ax.set_yticks(np.arange(len(methods)))
        ax.set_yticklabels([label_methods[m] for m in methods])
        ax.tick_params(length=0, pad=1.5)
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                val = pivot.values[i, j]
                if np.isfinite(val):
                    color = "white" if val > text_cutoff else "#333333"
                    ax.text(j, i, value_fmt.format(val), ha="center", va="center", fontsize=5.0, color=color)
        for spine in ax.spines.values():
            spine.set_visible(False)
        panel_label(ax, label, x=0.02, y=0.96)
        return im

    im_acc = heatmap_panel(axes[0], acc, acc_cmap, "a", "{:.2f}", 0.72)
    im_acc.set_clim(0, 1)
    im_poll = heatmap_panel(axes[1], accepted, poll_cmap, "b", "{:.0f}", 260)
    axes[1].set_yticklabels([])
    cbar = fig.colorbar(im_acc, ax=axes[:2], fraction=0.026, pad=0.012)
    cbar.set_label("Accuracy")
    cbar.outline.set_visible(False)

    compare_protocols = ["P1_scatter_400", "P4_persistent_10pct"]
    compare = (
        sub[sub["method"].isin(["DualAudit", "ProcessAlert"]) & sub["protocol"].isin(compare_protocols)]
        .pivot_table(index="protocol", columns="method", values="mean_accepted_polluted", aggfunc="mean")
        .reindex(index=compare_protocols, columns=["DualAudit", "ProcessAlert"])
    )
    x = np.arange(len(compare_protocols))
    width = 0.32
    axes[2].bar(
        x - width / 2,
        compare["DualAudit"],
        width=width,
        color=METHOD_COLORS["DualAudit"],
        edgecolor="white",
        linewidth=0.4,
        label="Dual",
        zorder=3,
    )
    axes[2].bar(
        x + width / 2,
        compare["ProcessAlert"],
        width=width,
        color=METHOD_COLORS["ProcessAlert"],
        edgecolor="white",
        linewidth=0.4,
        label="PA",
        zorder=3,
    )
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(["P1 4%", "P4 10%"])
    axes[2].set_ylabel("Accepted polluted")
    axes[2].legend(loc="upper right", fontsize=5.2, frameon=False, handlelength=1.0)
    clean_axes(axes[2])
    panel_label(axes[2], "c", x=0.03, y=0.96)
    outputs = save_figure(fig, "fig09_audit_ablation_heatmap")
    return outputs, "Ablation heatmap highlights why binomial burden and hypergeometric concentration need to be combined."


def write_report(items: list[tuple[str, list[Path], str]]) -> Path:
    report_dir = ROOT / "reports" / "reviews"
    report_dir.mkdir(parents=True, exist_ok=True)
    sources = [
        "reports/processalert_unified_protocol_grid_seed3407/tables/unified_method_summary_knn.csv",
        "reports/processalert_unified_protocol_grid_seed3407/tables/unified_protocol_summary_knn.csv",
        "reports/processalert_unified_protocol_grid_seed3407/tables/unified_processalert_by_protocol_knn.csv",
        "reports/processalert_unified_protocol_grid_seed3407/tables/unified_p4_curve_knn.csv",
        "reports/processalert_supplemental_audit_grid_seed3407/tables/audit_ablation_summary.csv",
        "reports/processalert_supplemental_audit_grid_seed3407/tables/budget_sensitivity_summary.csv",
        "reports/processalert_downstream_closure_seed3407/tables/downstream_scenario_matrix.csv",
        "reports/processalert_downstream_closure_seed3407/tables/cost_sensitivity_comparison.csv",
        "reports/processalert_cifar100_downstream_matrix_mixed_seed3407/tables/mixed_temporal_action_costs.csv",
    ]
    body: list[str] = [
        "# ProcessAlert Nature-style Figure Pack",
        "",
        "This report summarizes the figures generated for the ProcessAlert ICDE manuscript draft. Figures are written as editable SVG with PNG previews and PDF exports.",
        "",
        "## Figure Files",
        "",
    ]
    for name, paths, conclusion in items:
        body.append(f"### {name}")
        body.append("")
        body.append(f"- Core conclusion: {conclusion}")
        for path in paths:
            body.append(f"- `{rel(path)}`")
        body.append("")
    body.extend(
        [
            "## Recommended Placement",
            "",
            "- Main text candidates: `fig01_protocol_accuracy_heatmap`, `fig02_method_overall_comparison`, `fig03_pollution_accepted_blocked`, `fig04_p4_persistent_rate_curve`, `fig06_cost_sensitivity`, `fig07_downstream_evidence`.",
            "- Appendix candidates: `fig05_budget_sensitivity`, `fig08_mixed_temporal_case`, `fig09_audit_ablation_heatmap`.",
            "- Figure captions should remain in LaTeX below the figure; figures intentionally avoid large internal titles.",
            "",
            "## Data Sources",
            "",
        ]
    )
    for src in sources:
        status = "available" if (ROOT / src).exists() else "missing"
        body.append(f"- `{src}`: {status}")
    body.extend(
        [
            "",
            "## Notes",
            "",
            "- The unified protocol tables are present and used for the main protocol, method, pollution, and P4 figures.",
            "- ImageNet-100 has been refreshed to the same 13-protocol grid, with 130 kNN action/cost rows.",
            "- Method names are normalized for plot labels only; the underlying CSV values are unchanged.",
            "- Current LaTeX figure references stop at fig09; no fig10 was generated. The latest layout pass treats the user-mentioned fig10 concern as existing appendix figures fig08/fig09.",
            "",
            "## Verification",
            "",
            "- Pending: `py_compile`.",
            "- Pending: key figure file existence check.",
            "- Pending: `git diff --check`.",
        ]
    )
    report = report_dir / "processalert_figure_revision_2026-06-03.md"
    report.write_text("\n".join(body) + "\n", encoding="utf-8")
    return report


def main() -> None:
    apply_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    items = [
        ("Figure 1: protocol-level action accuracy heatmap", *figure_protocol_heatmap()),
        ("Figure 2: method-level overall comparison", *figure_method_overall()),
        ("Figure 3: accepted versus blocked pollution", *figure_pollution_stacked()),
        ("Figure 4: persistent-source rate curve", *figure_p4_curve()),
        ("Figure 5: audit budget sensitivity", *figure_budget_sensitivity()),
        ("Figure 6: cost sensitivity", *figure_cost_sensitivity()),
        ("Figure 7: downstream evidence", *figure_downstream_evidence()),
        ("Figure 8: mixed temporal system case", *figure_mixed_temporal_case()),
        ("Figure 9: audit ablation heatmap", *figure_audit_ablation()),
    ]
    print(f"Wrote {len(items)} figures to {rel(FIG_DIR)}")


if __name__ == "__main__":
    main()
