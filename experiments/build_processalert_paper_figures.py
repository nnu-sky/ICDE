"""Build paper-facing ProcessAlert figures from closure tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path("reports/processalert_downstream_closure_seed3407")
OUT = ROOT / "figures"

ACTION_COLORS = {
    "source_strict": "#3b7f5f",
    "sample_cleaning": "#5f8fb3",
    "batch_quarantine": "#8064a2",
    "accept": "#9aa0a6",
    "mixed protocol actions": "#6b7280",
    "mean_over_cifar10_protocols": "#6b7280",
}
ACTION_MARKERS = {
    "source_strict": "o",
    "sample_cleaning": "s",
    "batch_quarantine": "^",
    "accept": "X",
    "mixed protocol actions": "D",
    "mean_over_cifar10_protocols": "D",
}
ACTION_LABELS = {
    "source_strict": "Source strict",
    "sample_cleaning": "Sample clean",
    "batch_quarantine": "Batch delay",
    "accept": "Admit",
    "mixed protocol actions": "Mixed actions",
    "mean_over_cifar10_protocols": "Mixed actions",
}
ROLE_LABELS = {
    "主结果": "Main",
    "边界/支撑": "Boundary/support",
    "支撑/边界": "Support/boundary",
    "支撑": "Support",
    "边界": "Boundary",
}
SCENARIO_LABELS = {
    "CIFAR-100 + TinyImageNet bad source 40%": "TinyImageNet\nsource 40%",
    "CIFAR-100 + TinyImageNet random scatter": "TinyImageNet\nrandom scatter",
    "CIFAR-100 + TinyImageNet bad source 20%": "TinyImageNet\nsource 20%",
    "CIFAR-100 + TinyImageNet bad batch 80%": "TinyImageNet\nbatch 80%",
    "CIFAR-100 + DTD bad source": "Textures\nsource",
    "CIFAR-100 + Places365 bad source": "Places365\nsource",
    "CIFAR-10 complete protocol summary": "CIFAR-10\nP0-P4 avg.",
}


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "figure.dpi": 160,
        }
    )


def save_all(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        path = OUT / f"{stem}.{ext}"
        fig.savefig(path, bbox_inches="tight", dpi=600)
        if ext == "svg":
            lines = path.read_text().splitlines()
            path.write_text("\n".join(line.rstrip() for line in lines) + "\n")


def paper_display_name(value: str) -> str:
    """Normalize display names used in figures."""

    return str(value).replace("DTD/Textures", "Textures").replace("Textures/DTD", "Textures").replace("DTD", "Textures")


def scenario_label(value: str) -> str:
    return paper_display_name(SCENARIO_LABELS.get(str(value), str(value)))


def action_color(action: str) -> str:
    return ACTION_COLORS.get(str(action), "#4b5563")


def action_marker(action: str) -> str:
    return ACTION_MARKERS.get(str(action), "o")


def action_label(action: str) -> str:
    return ACTION_LABELS.get(str(action), str(action).replace("_", " ").title())


def format_change(left: float, right: float) -> str:
    if abs(left - round(left)) < 0.01 and abs(right - round(right)) < 0.01:
        return f"{left:.0f}->{right:.0f}"
    return f"{left:.1f}->{right:.1f}"


def load_scenario_table(*, include_cifar10: bool = True) -> pd.DataFrame:
    sc = pd.read_csv(ROOT / "tables/downstream_scenario_matrix.csv")
    if not include_cifar10:
        sc = sc[~sc["scenario"].eq("CIFAR-10 complete protocol summary")].copy()
    else:
        sc = sc.copy()
    sc[["future_before", "future_after"]] = pd.DataFrame(
        sc["future_pollution_accepted_change"].map(parse_change).tolist(),
        index=sc.index,
        columns=["future_before", "future_after"],
    )
    sc[["burden_before", "burden_after"]] = pd.DataFrame(
        sc["accepted_abnormal_burden_change"].map(parse_change).tolist(),
        index=sc.index,
        columns=["burden_before", "burden_after"],
    )
    sc["short"] = sc["scenario"].map(scenario_label)
    sc["role_label"] = sc["role"].map(lambda value: ROLE_LABELS.get(str(value), str(value)))
    sc["action_label"] = sc["processalert_action"].map(action_label)
    sc["cost_pct_fullreview"] = 100.0 * sc["processalert_cost"].astype(float) / sc["fullreview_cost"].astype(float)
    return sc


def add_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    wh: tuple[float, float],
    title: str,
    body: str,
    *,
    fc: str = "#ffffff",
    ec: str = "#2f4f5f",
    title_color: str = "#1f3b4d",
    lw: float = 1.0,
) -> None:
    x, y = xy
    w, h = wh
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(
        x + 0.02 * w,
        y + h - 0.23 * h,
        title,
        ha="left",
        va="top",
        fontsize=7.5,
        color=title_color,
        fontweight="bold",
    )
    ax.text(
        x + 0.02 * w,
        y + 0.14 * h,
        body,
        ha="left",
        va="bottom",
        fontsize=6.2,
        color="#25313b",
        linespacing=1.15,
    )


def add_arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], color: str = "#52616b") -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=10,
        linewidth=1.0,
        color=color,
        shrinkA=2,
        shrinkB=2,
    )
    ax.add_patch(arrow)


def build_framework() -> None:
    """Draw a reproducible vector schematic for the ProcessAlert framework."""

    fig, ax = plt.subplots(figsize=(7.2, 3.45))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    palette = {
        "input": "#e8f3f5",
        "evidence": "#edf2fb",
        "test": "#f7f7fb",
        "action": "#f8fbf8",
        "cost": "#fff7e8",
        "green": "#3b7f5f",
        "blue": "#466f9f",
        "amber": "#b7791f",
        "red": "#b4544f",
        "slate": "#334e5c",
    }

    ax.text(
        0.01,
        0.965,
        "ProcessAlert visual ingestion audit",
        ha="left",
        va="top",
        fontsize=9,
        fontweight="bold",
        color=palette["slate"],
    )
    ax.text(
        0.99,
        0.965,
        "from image evidence to costed ingestion action",
        ha="right",
        va="top",
        fontsize=6.5,
        color="#5f6c72",
    )

    # Inputs.
    add_box(
        ax,
        (0.02, 0.62),
        (0.18, 0.22),
        "Incoming window",
        "images, labels\nsource, batch, time\nnew data to admit",
        fc=palette["input"],
        ec="#3c7d86",
    )
    add_box(
        ax,
        (0.02, 0.34),
        (0.18, 0.18),
        "Clean ID reference",
        "reference scores\nclean-tail threshold\nat level $\\tau$",
        fc="#eef7ef",
        ec=palette["green"],
    )

    # Pipeline.
    x0 = 0.225
    w = 0.095
    h = 0.27
    gap = 0.017
    y = 0.535
    stages = [
        ("Score", "MSP, Energy,\nor kNN", palette["evidence"], palette["blue"]),
        ("Tail event", "a_i >= q_tau\nclean tail", palette["evidence"], palette["blue"]),
        ("ETB", "K_R - n_R tau\nper region", "#f1f6f2", palette["green"]),
        ("Burden", "binomial\nexcess test", palette["test"], palette["amber"]),
        ("Concentration", "hypergeometric\nregion test", palette["test"], palette["red"]),
    ]
    for i, (title, body, fc, ec) in enumerate(stages):
        x = x0 + i * (w + gap)
        add_box(ax, (x, y), (w, h), title, body, fc=fc, ec=ec, title_color=ec)
        if i > 0:
            add_arrow(ax, (x - gap + 0.004, y + h / 2), (x - 0.004, y + h / 2))

    add_arrow(ax, (0.20, 0.73), (x0 - 0.006, y + h / 2))
    add_arrow(ax, (0.20, 0.43), (x0 + w + gap - 0.006, y + 0.05), color=palette["green"])

    # Region family lane.
    ax.text(
        0.225,
        0.455,
        "Admissible regions: global, source, source × batch",
        ha="left",
        va="center",
        fontsize=6.5,
        color="#4a5560",
    )
    ax.plot([0.225, 0.93], [0.43, 0.43], color="#cad2d7", linewidth=0.8, linestyle="--")

    # Action outputs.
    action_x = 0.805
    action_w = 0.17
    action_h = 0.105
    action_rows = [
        (0.775, "PASS", "admit window", palette["green"]),
        (0.645, "Sample cleaning", "review global top-$B$", palette["blue"]),
        (0.515, "Batch delay", "review top-$h$ in batch", palette["amber"]),
        (0.385, "Source strict review", "future batches audited", palette["red"]),
    ]
    for yy, title, body, color in action_rows:
        add_box(
            ax,
            (action_x, yy),
            (action_w, action_h),
            title,
            body,
            fc=palette["action"],
            ec=color,
            title_color=color,
            lw=0.9,
        )
    add_arrow(ax, (x0 + 5 * (w + gap) - gap, y + h / 2), (action_x - 0.01, 0.70))

    # Cost/output lane.
    cost_y = 0.09
    cost_h = 0.20
    add_box(
        ax,
        (0.02, cost_y),
        (0.20, cost_h),
        "Audit report",
        "n_R, K_R, ETB\np-values, q-values\nrepresentative samples",
        fc="#f5f7f8",
        ec="#6b7280",
    )
    cost_items = [
        (0.25, "Checked\nimages", "c_img I", "#4f7f9f"),
        (0.39, "Delayed\nbatches", "c_batch Q", "#b7791f"),
        (0.53, "Strict\nsources", "c_source S", "#b4544f"),
        (0.67, "Accepted\npollution", "c_bad P", "#9b2c2c"),
        (0.83, "Total\ncost", "sum", "#334e5c"),
    ]
    for x, title, body, color in cost_items:
        width = 0.13 if x < 0.8 else 0.13
        add_box(ax, (x, cost_y), (width, cost_h), title, body, fc=palette["cost"], ec=color, title_color=color)
    for x in [0.235, 0.375, 0.515, 0.655, 0.815]:
        add_arrow(ax, (x, cost_y + cost_h / 2), (x + 0.03, cost_y + cost_h / 2), color="#8a8f94")
    ax.plot([0.895, 0.895], [0.385, 0.295], color="#8a8f94", linewidth=0.8, linestyle=":")
    add_arrow(ax, (0.895, 0.295), (0.895, cost_y + cost_h + 0.004), color="#8a8f94")

    fig.tight_layout(pad=0.15)
    save_all(fig, "processalert_framework")
    plt.close(fig)


def build_cost_sensitivity() -> None:
    cost = pd.read_csv(ROOT / "tables/cost_sensitivity_comparison.csv")
    main = cost[cost["scenario"].eq("CIFAR-100 + TinyImageNet bad source 40%")].copy()
    labels = {
        "default": "Default",
        "low_pollution_acceptance": "Low pollution\ncost",
        "high_pollution_acceptance": "High pollution\ncost",
        "high_clean_delay": "High clean\ndelay",
        "high_management": "High mgmt.\ncost",
        "high_human_review": "High review\ncost",
    }
    main["regime_label"] = main["cost_regime"].map(labels)
    strategies = [
        ("acceptall_total_cost", "AcceptAll", "#9aa0a6"),
        ("globaltopb_total_cost", "GlobalTopB", "#7aa6c2"),
        ("processalert_total_cost", "ProcessAlert", "#3b7f5f"),
        ("fullreview_total_cost", "FullReview", "#c7665a"),
    ]

    fig, ax = plt.subplots(figsize=(7.2, 2.55))
    x = np.arange(len(main))
    width = 0.18
    for j, (col, name, color) in enumerate(strategies):
        vals = main[col].astype(float).to_numpy()
        ax.bar(
            x + (j - 1.5) * width,
            vals,
            width=width,
            label=name,
            color=color,
            edgecolor="white",
            linewidth=0.4,
        )
    ax.set_yscale("log")
    ax.set_ylabel("Total cost (log scale)")
    ax.set_xticks(x)
    ax.set_xticklabels(main["regime_label"], ha="center")
    ax.set_title(
        "Cost sensitivity in the main bad-source ingestion scenario",
        loc="left",
        fontweight="bold",
        pad=6,
    )
    ax.grid(axis="y", color="#dddddd", linewidth=0.5, alpha=0.7)
    ax.legend(
        ncol=4,
        bbox_to_anchor=(1, 1.18),
        loc="upper right",
        columnspacing=1.1,
        handlelength=1.1,
    )

    pa_vals = main["processalert_total_cost"].astype(float).to_numpy()
    for xi, yi in zip(x, pa_vals):
        ax.text(
            xi + (2 - 1.5) * width,
            yi * 1.12,
            f"{yi:.0f}",
            ha="center",
            va="bottom",
            fontsize=6,
            color="#24553f",
        )
    fig.tight_layout(pad=0.4)
    save_all(fig, "cost_sensitivity_main")
    plt.close(fig)


def parse_change(value: str) -> tuple[float, float]:
    left, right = value.split("->")
    return float(left.strip()), float(right.strip())


def build_scenario_matrix() -> None:
    sc = load_scenario_table(include_cifar10=False)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 2.7),
        gridspec_kw={"width_ratios": [1.05, 1]},
    )
    ax = axes[0]
    y = np.arange(len(sc))[::-1]
    for i, row in sc.reset_index(drop=True).iterrows():
        yi = y[i]
        color = action_color(row["processalert_action"])
        marker = action_marker(row["processalert_action"])
        ax.plot(
            [row["future_before"], row["future_after"]],
            [yi, yi],
            color=color,
            linewidth=2.2,
            alpha=0.85,
        )
        ax.scatter(
            [row["future_before"]],
            [yi],
            color="white",
            edgecolor=color,
            s=34,
            linewidth=1.0,
            zorder=3,
        )
        ax.scatter([row["future_after"]], [yi], color=color, marker=marker, s=42, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels(sc["short"])
    ax.set_xlabel("Future polluted images accepted")
    ax.set_title("Future contamination after action", loc="left", fontweight="bold", pad=6)
    ax.grid(axis="x", color="#dddddd", linewidth=0.5, alpha=0.7)
    ax.set_xlim(left=-10)

    ax2 = axes[1]
    labels_added: set[str] = set()
    for i, row in sc.reset_index(drop=True).iterrows():
        yi = y[i]
        action = str(row["processalert_action"])
        color = action_color(action)
        marker = action_marker(action)
        label = action_label(action) if action not in labels_added else None
        labels_added.add(action)
        ax2.scatter(row["processalert_cost"], yi, color=color, marker=marker, s=50, label=label)
        ax2.plot([row["processalert_cost"], row["fullreview_cost"]], [yi, yi], color="#cccccc", linewidth=1.0, zorder=0)
        ax2.scatter(row["fullreview_cost"], yi, color="#c7665a", marker="|", s=80, linewidth=1.3)
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlabel("Cost (ProcessAlert dot; FullReview tick)")
    ax2.set_title("Governance cost by scenario", loc="left", fontweight="bold", pad=6)
    ax2.grid(axis="x", color="#dddddd", linewidth=0.5, alpha=0.7)
    handles, labels = ax2.get_legend_handles_labels()
    if handles:
        ax2.legend(
            handles,
            labels,
            ncol=2,
            bbox_to_anchor=(1, 1.23),
            loc="upper right",
            columnspacing=1.0,
            handlelength=1.0,
        )

    fig.suptitle(
        "Scenario matrix: actions, future prevention, and cost",
        x=0.01,
        y=1.03,
        ha="left",
        fontweight="bold",
        fontsize=8,
    )
    fig.tight_layout(pad=0.5)
    save_all(fig, "scenario_action_outcome_matrix")
    plt.close(fig)


def shade_rows(axes: list[plt.Axes], y_values: np.ndarray) -> None:
    for i, yi in enumerate(y_values):
        if i % 2:
            for ax in axes:
                ax.axhspan(yi - 0.45, yi + 0.45, color="#f6f7f8", linewidth=0, zorder=-5)


def draw_change_panel(
    ax: plt.Axes,
    sc: pd.DataFrame,
    y_values: np.ndarray,
    before_col: str,
    after_col: str,
    title: str,
    xlabel: str,
) -> None:
    max_x = float(max(sc[before_col].max(), sc[after_col].max()))
    max_x = max(max_x, 1.0)
    text_pad = max_x * 0.025
    for i, row in sc.reset_index(drop=True).iterrows():
        yi = y_values[i]
        action = str(row["processalert_action"])
        color = action_color(action)
        before = float(row[before_col])
        after = float(row[after_col])
        ax.plot([before, after], [yi, yi], color=color, linewidth=2.2, alpha=0.82, zorder=2)
        ax.scatter(
            before,
            yi,
            color="white",
            edgecolor=color,
            s=32,
            linewidth=1.0,
            zorder=3,
        )
        ax.scatter(
            after,
            yi,
            color=color,
            edgecolor="white",
            marker=action_marker(action),
            s=46,
            linewidth=0.45,
            zorder=4,
        )
        ax.text(
            max(before, after) + text_pad,
            yi,
            format_change(before, after),
            ha="left",
            va="center",
            fontsize=5.8,
            color="#4b5563",
        )
    ax.set_title(title, loc="left", fontweight="bold", pad=6)
    ax.set_xlabel(xlabel)
    ax.set_xlim(left=-max_x * 0.025, right=max_x * 1.25)
    ax.set_yticks(y_values)
    ax.set_yticklabels([])
    ax.grid(axis="x", color="#dddddd", linewidth=0.5, alpha=0.75)


def build_scenario_mechanism_matrix() -> None:
    """Show the scenario-level mechanism chain rather than only one metric."""

    sc = load_scenario_table(include_cifar10=True)
    y = np.arange(len(sc))[::-1]
    fig, axes = plt.subplots(
        1,
        4,
        figsize=(7.35, 3.7),
        gridspec_kw={"width_ratios": [1.35, 1.15, 1.1, 0.9]},
        sharey=True,
    )
    ax_labels, ax_future, ax_etb, ax_cost = axes
    for ax in axes:
        ax.set_ylim(-0.5, len(sc) - 0.5)
    shade_rows(list(axes), y)

    ax_labels.set_xlim(0, 1)
    ax_labels.axis("off")
    ax_labels.text(0.0, len(sc) - 0.12, "Scenario and selected action", ha="left", va="bottom", fontweight="bold")
    for i, row in sc.reset_index(drop=True).iterrows():
        yi = y[i]
        action = str(row["processalert_action"])
        role = str(row["role_label"])
        role_color = "#2f6f52" if role == "Main" else ("#8a6a1f" if "Boundary" in role else "#4b5563")
        ax_labels.text(
            0.0,
            yi + 0.13,
            row["short"],
            ha="left",
            va="center",
            fontsize=6.7,
            fontweight="bold" if role == "Main" else "normal",
            color="#202833",
        )
        ax_labels.text(0.0, yi - 0.20, role, ha="left", va="center", fontsize=5.7, color=role_color)
        ax_labels.text(
            0.53,
            yi - 0.20,
            row["action_label"],
            ha="left",
            va="center",
            fontsize=5.7,
            color=action_color(action),
        )

    draw_change_panel(
        ax_future,
        sc,
        y,
        "future_before",
        "future_after",
        "Future pollution",
        "accepted images",
    )
    draw_change_panel(
        ax_etb,
        sc,
        y,
        "burden_before",
        "burden_after",
        "Accepted ETB",
        "tail burden",
    )

    cost_values = sc["cost_pct_fullreview"].astype(float).to_numpy()
    ax_cost.barh(
        y,
        cost_values,
        height=0.48,
        color=[action_color(action) for action in sc["processalert_action"]],
        alpha=0.84,
        edgecolor="white",
        linewidth=0.35,
    )
    ax_cost.axvline(100, color="#c7665a", linewidth=1.0, linestyle="--")
    for yi, pct in zip(y, cost_values):
        if pct > 85:
            ax_cost.text(pct - 2.0, yi, f"{pct:.0f}%", ha="right", va="center", fontsize=5.9, color="white")
        else:
            ax_cost.text(pct + 2.0, yi, f"{pct:.0f}%", ha="left", va="center", fontsize=5.9, color="#374151")
    ax_cost.set_xlim(0, 105)
    ax_cost.set_xticks([0, 50, 100])
    ax_cost.set_yticks(y)
    ax_cost.set_yticklabels([])
    ax_cost.set_title("PA cost", loc="left", fontweight="bold", pad=6)
    ax_cost.set_xlabel("% of FullReview")
    ax_cost.grid(axis="x", color="#dddddd", linewidth=0.5, alpha=0.75)

    before_after = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#4b5563", label="before"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#4b5563", markeredgecolor="white", label="after PA"),
    ]
    ax_future.legend(handles=before_after, ncol=2, loc="upper right", bbox_to_anchor=(1.0, 1.23), handletextpad=0.4)
    fig.suptitle(
        "Scenario mechanism matrix: evidence shape changes action, residual risk, and cost",
        x=0.01,
        y=1.02,
        ha="left",
        fontweight="bold",
        fontsize=8.2,
    )
    fig.tight_layout(pad=0.45, w_pad=0.7)
    save_all(fig, "scenario_mechanism_matrix")
    plt.close(fig)


def build_review_prevention_tradeoff() -> None:
    """Compare review load and pollution prevention under the default cost regime."""

    components = pd.read_csv(ROOT / "tables/cost_sensitivity_components.csv")
    default = components[components["cost_regime"].eq("default")].copy()
    order = {"AcceptAll": 0, "GlobalTopB": 1, "ProcessAlert": 2, "FullReview": 3}
    default["strategy_order"] = default["strategy"].map(order)
    default["short"] = default["scenario"].map(lambda value: scenario_label(value).replace("\n", " "))

    fig, ax = plt.subplots(figsize=(7.2, 3.15))
    for _, group in default.groupby("scenario", sort=False):
        group = group.sort_values("strategy_order")
        ax.plot(
            group["checked_images"].astype(float),
            group["blocked_polluted_images"].astype(float),
            color="#cfd6dc",
            linewidth=0.8,
            zorder=0,
        )

    baseline_styles = {
        "AcceptAll": ("#9aa0a6", "x", 35),
        "GlobalTopB": ("#7aa6c2", "s", 32),
        "FullReview": ("#c7665a", "|", 95),
    }
    for strategy, (color, marker, size) in baseline_styles.items():
        sub = default[default["strategy"].eq(strategy)]
        ax.scatter(
            sub["checked_images"].astype(float),
            sub["blocked_polluted_images"].astype(float),
            color=color,
            marker=marker,
            s=size,
            linewidth=1.1,
            label=strategy,
            alpha=0.9,
            zorder=2,
        )

    pa = default[default["strategy"].eq("ProcessAlert")].copy()
    for action, group in pa.groupby("decision_action", sort=False):
        ax.scatter(
            group["checked_images"].astype(float),
            group["blocked_polluted_images"].astype(float),
            color=action_color(action),
            marker=action_marker(action),
            s=58,
            edgecolor="white",
            linewidth=0.45,
            label=f"PA: {action_label(action)}",
            zorder=4,
        )

    label_offsets = {
        "CIFAR-100 + DTD bad source": (5, 0),
        "CIFAR-100 + TinyImageNet bad source 40%": (5, -3),
        "CIFAR-100 + TinyImageNet bad batch 80%": (5, 2),
        "CIFAR-100 + TinyImageNet bad source 20%": (5, 0),
        "CIFAR-10 complete protocol summary": (5, 0),
        "CIFAR-100 + TinyImageNet random scatter": (5, 6),
        "CIFAR-100 + Places365 bad source": (5, 7),
    }
    for _, row in pa.iterrows():
        dx, dy = label_offsets.get(str(row["scenario"]), (5, 0))
        ax.annotate(
            row["short"],
            (float(row["checked_images"]), float(row["blocked_polluted_images"])),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=5.7,
            color="#374151",
        )

    ax.set_xscale("symlog", linthresh=20, linscale=0.7)
    ax.set_xlim(-0.5, 6500)
    ax.set_xticks([0, 40, 100, 5000])
    ax.set_xticklabels(["0", "40", "100", "5,000"])
    ax.set_ylim(-30, max(default["blocked_polluted_images"].astype(float)) * 1.12)
    ax.set_xlabel("Images reviewed before admission")
    ax.set_ylabel("Polluted images blocked")
    ax.set_title(
        "Audit-load tradeoff: process actions can block future pollution without full review",
        loc="left",
        fontweight="bold",
        pad=6,
    )
    ax.grid(color="#dddddd", linewidth=0.5, alpha=0.75)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.52, 1.22), columnspacing=1.0)
    fig.tight_layout(pad=0.45)
    save_all(fig, "review_prevention_tradeoff")
    plt.close(fig)


def main() -> None:
    set_style()
    build_framework()
    build_cost_sensitivity()
    build_scenario_matrix()
    build_scenario_mechanism_matrix()
    build_review_prevention_tradeoff()
    print(f"Wrote figures to {OUT}")


if __name__ == "__main__":
    main()
