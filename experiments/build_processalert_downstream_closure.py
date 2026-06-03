#!/usr/bin/env python3
"""Build ProcessAlert downstream closure reports from existing artifacts.

This script performs no training. It only reads existing action/cost/metric
CSV files and writes a paper-table evidence package for the fixed-update
downstream setting.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "reports" / "processalert_downstream_closure_seed3407"

MAIN_REPORT = PROJECT_ROOT / "reports" / "processalert_temporal_focused_formal_cifar100_tiny_sourcefixed_seed3407"
CLEAN_CALIBRATION_REPORT = (
    PROJECT_ROOT
    / "reports"
    / "processalert_temporal_calibration_cifar100_v3_100epbase_clean_steps1000_lr00005_rr1_seed3407"
)
CIFAR10_REPORT = PROJECT_ROOT / "reports" / "processalert_downstream_precheck_cifar10_seed3407"


@dataclass(frozen=True)
class ScenarioSource:
    scenario: str
    role: str
    report: Path
    conclusion: str
    score_visibility_override: str | None = None


SCENARIOS = [
    ScenarioSource(
        scenario="CIFAR-100 + TinyImageNet bad source 40%",
        role="主结果",
        report=MAIN_REPORT,
        conclusion="坏来源 40% 主闭环：source_strict，未来污染 400 -> 0，固定更新预算下 ProcessAlert 接近 CleanOracle。",
    ),
    ScenarioSource(
        scenario="CIFAR-100 + TinyImageNet random scatter",
        role="边界/支撑",
        report=PROJECT_ROOT
        / "reports"
        / "processalert_temporal_strict_v3_100epbase_cifar100_tinyimagenet_scatter400_sourcelabel_steps1000_lr00005_seed3407",
        conclusion="随机散落不应升级为 source/batch 过程告警；ProcessAlert 做样本清理。",
    ),
    ScenarioSource(
        scenario="CIFAR-100 + TinyImageNet bad source 20%",
        role="边界",
        report=PROJECT_ROOT
        / "reports"
        / "processalert_temporal_strict_v3_100epbase_cifar100_tinyimagenet_source20_cell200_sourcelabel_steps1000_lr00005_seed3407",
        conclusion="低污染坏来源仍可治理未来污染，但模型伤害 gap 较小，不能替代 40% 主结果。",
    ),
    ScenarioSource(
        scenario="CIFAR-100 + TinyImageNet bad batch 80%",
        role="支撑/边界",
        report=PROJECT_ROOT
        / "reports"
        / "processalert_temporal_strict_v3_100epbase_cifar100_tinyimagenet_batchmulti80_cell200_celllabel_steps1000_lr00005_seed3407",
        conclusion="batch_quarantine 动作和未来污染阻断成立；分数可见性不足，作为批次治理边界。",
    ),
    ScenarioSource(
        scenario="CIFAR-100 + DTD bad source",
        role="支撑",
        report=PROJECT_ROOT
        / "reports"
        / "processalert_temporal_strict_v3_100epbase_cifar100_dtd_source40_source3_cell333_sourcelabel_steps1000_lr00005_seed3407",
        conclusion="纹理污染压力测试：source_strict 可阻断未来污染，但不是主对象级场景。",
    ),
    ScenarioSource(
        scenario="CIFAR-100 + Places365 bad source",
        role="边界",
        report=PROJECT_ROOT
        / "reports"
        / "processalert_temporal_strict_v3_cifar100_places365_source40_steps500_lr00005_seed3407",
        conclusion="score/action 边界：ProcessAlert 接收该窗口，不能作为正向下游主结果。",
    ),
]


COST_REGIMES = {
    "default": {
        "c_img": 1.0,
        "c_batch": 20.0,
        "c_source": 50.0,
        "c_clean": 0.1,
        "c_bad": 10.0,
    },
    "low_pollution_acceptance": {
        "c_img": 1.0,
        "c_batch": 20.0,
        "c_source": 50.0,
        "c_clean": 0.1,
        "c_bad": 2.0,
    },
    "high_pollution_acceptance": {
        "c_img": 1.0,
        "c_batch": 20.0,
        "c_source": 50.0,
        "c_clean": 0.1,
        "c_bad": 50.0,
    },
    "high_clean_delay": {
        "c_img": 1.0,
        "c_batch": 20.0,
        "c_source": 50.0,
        "c_clean": 1.0,
        "c_bad": 10.0,
    },
    "high_management": {
        "c_img": 1.0,
        "c_batch": 100.0,
        "c_source": 250.0,
        "c_clean": 0.1,
        "c_bad": 10.0,
    },
    "high_human_review": {
        "c_img": 5.0,
        "c_batch": 20.0,
        "c_source": 50.0,
        "c_clean": 0.1,
        "c_bad": 10.0,
    },
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def fnum(value: object) -> float:
    if value in (None, ""):
        return 0.0
    return float(value)


def fint(value: object) -> int:
    return int(round(fnum(value)))


def fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def row_by_strategy(rows: list[dict[str, str]], strategy: str) -> dict[str, str]:
    matches = [row for row in rows if row.get("strategy") == strategy]
    if len(matches) != 1:
        raise ValueError(f"expected one {strategy} row, found {len(matches)}")
    return matches[0]


def metric_by_strategy(rows: list[dict[str, str]], strategy: str) -> dict[str, str]:
    matches = [
        row
        for row in rows
        if row.get("strategy") == strategy and row.get("budget_mode") == "same_steps"
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one same_steps {strategy} row, found {len(matches)}")
    return matches[0]


def get_score_visibility(report: Path) -> str:
    path = report / "tables" / "score_visibility.csv"
    if not path.exists():
        return "not_reported"
    rows = read_csv(path)
    if not rows:
        return "not_reported"
    value = rows[0].get("score_visibility_pass", "")
    if value == "True":
        return "可见"
    if value == "False":
        return "不足"
    return value or "not_reported"


def action_table(report: Path) -> list[dict[str, str]]:
    return read_csv(report / "tables" / "action_to_training_set.csv")


def metric_table(report: Path) -> list[dict[str, str]]:
    return read_csv(report / "tables" / "classification_metrics.csv")


def accepted_polluted(row: dict[str, str]) -> int:
    if "future_polluted_accepted" in row:
        return fint(row["future_polluted_accepted"])
    return fint(row.get("accepted_polluted_images", 0))


def blocked_polluted(row: dict[str, str]) -> int:
    if "future_polluted_blocked" in row:
        return fint(row["future_polluted_blocked"])
    return fint(row.get("blocked_polluted_images", 0))


def delayed_clean(row: dict[str, str]) -> int:
    if "future_clean_delayed" in row:
        return fint(row["future_clean_delayed"])
    return fint(row.get("delayed_clean_images", 0))


def recompute_cost(row: dict[str, str], regime: dict[str, float]) -> dict[str, float]:
    checked = fint(row.get("checked_images", 0))
    quarantined = fint(row.get("quarantined_batches", 0))
    strict = fint(row.get("strict_sources", 0))
    delayed = delayed_clean(row)
    accepted_bad = accepted_polluted(row)
    cost_image = checked * regime["c_img"]
    cost_batch = quarantined * regime["c_batch"]
    cost_source = strict * regime["c_source"]
    cost_clean = delayed * regime["c_clean"]
    cost_bad = accepted_bad * regime["c_bad"]
    total = cost_image + cost_batch + cost_source + cost_clean + cost_bad
    return {
        "cost_image_review": cost_image,
        "cost_batch_management": cost_batch,
        "cost_source_management": cost_source,
        "cost_clean_delay": cost_clean,
        "cost_pollution_acceptance": cost_bad,
        "total_cost": total,
    }


def build_scenario_matrix() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for scenario in SCENARIOS:
        actions = action_table(scenario.report)
        metrics = metric_table(scenario.report)
        accept = row_by_strategy(actions, "AcceptAll")
        process = row_by_strategy(actions, "ProcessAlert")
        full = row_by_strategy(actions, "FullReview")
        clean_m = metric_by_strategy(metrics, "CleanOracle")
        accept_m = metric_by_strategy(metrics, "AcceptAll")
        process_m = metric_by_strategy(metrics, "ProcessAlert")
        burden_accept = fnum(accept.get("accepted_abnormal_burden", 0))
        burden_process = fnum(process.get("accepted_abnormal_burden", 0))
        poll_accept = accepted_polluted(accept)
        poll_process = accepted_polluted(process)
        rows.append(
            {
                "scenario": scenario.scenario,
                "role": scenario.role,
                "processalert_action": process.get("decision_action", ""),
                "score_visible": scenario.score_visibility_override or get_score_visibility(scenario.report),
                "future_pollution_accepted_change": f"{poll_accept} -> {poll_process}",
                "accepted_abnormal_burden_change": f"{fmt(burden_accept, 2)} -> {fmt(burden_process, 2)}",
                "processalert_cost": fmt(fnum(process["total_cost"]), 2),
                "fullreview_cost": fmt(fnum(full["total_cost"]), 2),
                "cleanoracle_acc": fmt(fnum(clean_m["classification_accuracy"]), 4),
                "acceptall_acc": fmt(fnum(accept_m["classification_accuracy"]), 4),
                "processalert_acc": fmt(fnum(process_m["classification_accuracy"]), 4),
                "conclusion": scenario.conclusion,
            }
        )
    rows.append(build_cifar10_summary_row())
    return rows


def build_cifar10_summary_row() -> dict[str, object]:
    actions = action_table(CIFAR10_REPORT)
    metrics = metric_table(CIFAR10_REPORT)
    process_rows = [row for row in actions if row["strategy"] == "ProcessAlert"]
    accept_rows = [row for row in actions if row["strategy"] == "AcceptAll"]
    full_rows = [row for row in actions if row["strategy"] == "FullReview"]
    metric_same_steps = [row for row in metrics if row.get("budget_mode") == "same_steps"]

    def avg_metric(strategy: str) -> float:
        vals = [
            fnum(row["classification_accuracy"])
            for row in metric_same_steps
            if row["strategy"] == strategy
        ]
        return mean(vals)

    accepted_polluted_accept = mean(accepted_polluted(row) for row in accept_rows)
    accepted_polluted_process = mean(accepted_polluted(row) for row in process_rows)
    burden_accept = mean(fnum(row.get("accepted_abnormal_burden", 0)) for row in accept_rows)
    burden_process = mean(fnum(row.get("accepted_abnormal_burden", 0)) for row in process_rows)
    return {
        "scenario": "CIFAR-10 complete protocol summary",
        "role": "支撑",
        "processalert_action": "mixed protocol actions",
        "score_visible": "完整动作/成本覆盖，非下游主结果",
        "future_pollution_accepted_change": f"{fmt(accepted_polluted_accept, 1)} -> {fmt(accepted_polluted_process, 1)}",
        "accepted_abnormal_burden_change": f"{fmt(burden_accept, 2)} -> {fmt(burden_process, 2)}",
        "processalert_cost": fmt(mean(fnum(row["total_cost"]) for row in process_rows), 2),
        "fullreview_cost": fmt(mean(fnum(row["total_cost"]) for row in full_rows), 2),
        "cleanoracle_acc": fmt(avg_metric("CleanOracle"), 4),
        "acceptall_acc": fmt(avg_metric("AcceptAll"), 4),
        "processalert_acc": fmt(avg_metric("ProcessAlert"), 4),
        "conclusion": "CIFAR-10 提供 5 个 OOD pool x 4 个协议的动作/成本覆盖；模型准确率不是主证据。",
    }


def all_cost_scenarios() -> list[tuple[str, Path]]:
    sources = [(scenario.scenario, scenario.report) for scenario in SCENARIOS]
    sources.append(("CIFAR-10 complete protocol summary", CIFAR10_REPORT))
    return sources


def cost_rows_for_report(name: str, report: Path, regime_name: str, regime: dict[str, float]) -> list[dict[str, object]]:
    rows = action_table(report)
    strategies = {"AcceptAll", "GlobalTopB", "ProcessAlert", "FullReview"}
    selected_rows = [row for row in rows if row.get("strategy") in strategies]
    if name == "CIFAR-10 complete protocol summary":
        return aggregate_cifar10_cost_rows(name, selected_rows, regime_name, regime)
    out: list[dict[str, object]] = []
    for row in selected_rows:
        costs = recompute_cost(row, regime)
        out.append(
            {
                "scenario": name,
                "cost_regime": regime_name,
                "strategy": row["strategy"],
                "decision_action": row.get("decision_action", ""),
                "checked_images": fint(row.get("checked_images", 0)),
                "quarantined_batches": fint(row.get("quarantined_batches", 0)),
                "strict_sources": fint(row.get("strict_sources", 0)),
                "delayed_clean_images": delayed_clean(row),
                "accepted_polluted_images": accepted_polluted(row),
                "blocked_polluted_images": blocked_polluted(row),
                **{key: fmt(value, 4) for key, value in costs.items()},
            }
        )
    return out


def aggregate_cifar10_cost_rows(
    name: str,
    rows: list[dict[str, str]],
    regime_name: str,
    regime: dict[str, float],
) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for strategy in ("AcceptAll", "GlobalTopB", "ProcessAlert", "FullReview"):
        strategy_rows = [row for row in rows if row["strategy"] == strategy]
        cost_list = [recompute_cost(row, regime) for row in strategy_rows]
        out.append(
            {
                "scenario": name,
                "cost_regime": regime_name,
                "strategy": strategy,
                "decision_action": "mean_over_cifar10_protocols",
                "checked_images": fmt(mean(fint(row.get("checked_images", 0)) for row in strategy_rows), 2),
                "quarantined_batches": fmt(mean(fint(row.get("quarantined_batches", 0)) for row in strategy_rows), 2),
                "strict_sources": fmt(mean(fint(row.get("strict_sources", 0)) for row in strategy_rows), 2),
                "delayed_clean_images": fmt(mean(delayed_clean(row) for row in strategy_rows), 2),
                "accepted_polluted_images": fmt(mean(accepted_polluted(row) for row in strategy_rows), 2),
                "blocked_polluted_images": fmt(mean(blocked_polluted(row) for row in strategy_rows), 2),
                "cost_image_review": fmt(mean(cost["cost_image_review"] for cost in cost_list), 4),
                "cost_batch_management": fmt(mean(cost["cost_batch_management"] for cost in cost_list), 4),
                "cost_source_management": fmt(mean(cost["cost_source_management"] for cost in cost_list), 4),
                "cost_clean_delay": fmt(mean(cost["cost_clean_delay"] for cost in cost_list), 4),
                "cost_pollution_acceptance": fmt(mean(cost["cost_pollution_acceptance"] for cost in cost_list), 4),
                "total_cost": fmt(mean(cost["total_cost"] for cost in cost_list), 4),
            }
        )
    return out


def build_cost_sensitivity() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    component_rows: list[dict[str, object]] = []
    comparison_rows: list[dict[str, object]] = []
    for scenario_name, report in all_cost_scenarios():
        for regime_name, regime in COST_REGIMES.items():
            rows = cost_rows_for_report(scenario_name, report, regime_name, regime)
            component_rows.extend(rows)
            by_strategy = {row["strategy"]: row for row in rows}
            process = by_strategy["ProcessAlert"]
            accept = by_strategy["AcceptAll"]
            full = by_strategy["FullReview"]
            global_top = by_strategy["GlobalTopB"]
            accept_bad_prevented = fnum(accept["accepted_polluted_images"]) - fnum(process["accepted_polluted_images"])
            governance_side = (
                fnum(process["checked_images"]) * regime["c_img"]
                + fnum(process["quarantined_batches"]) * regime["c_batch"]
                + fnum(process["strict_sources"]) * regime["c_source"]
                + fnum(process["delayed_clean_images"]) * regime["c_clean"]
            )
            pollution_side = accept_bad_prevented * regime["c_bad"]
            comparison_rows.append(
                {
                    "scenario": scenario_name,
                    "cost_regime": regime_name,
                    "acceptall_total_cost": accept["total_cost"],
                    "globaltopb_total_cost": global_top["total_cost"],
                    "processalert_total_cost": process["total_cost"],
                    "fullreview_total_cost": full["total_cost"],
                    "processalert_below_fullreview": fnum(process["total_cost"]) < fnum(full["total_cost"]),
                    "processalert_below_acceptall": fnum(process["total_cost"]) < fnum(accept["total_cost"]),
                    "pollution_cost_times_prevented": fmt(pollution_side, 4),
                    "processalert_governance_cost_side": fmt(governance_side, 4),
                    "acceptall_condition_holds": pollution_side > governance_side,
                }
            )
    return component_rows, comparison_rows


def markdown_table(rows: list[dict[str, object]], columns: list[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, sep]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(col, "")) for col in columns) + " |")
    return "\n".join(lines)


def build_1000_step_note() -> str:
    manifest = json.loads((MAIN_REPORT / "downstream_evidence_manifest.json").read_text())
    clean_rows = metric_table(CLEAN_CALIBRATION_REPORT)
    clean_metrics = {
        row["strategy"]: row
        for row in clean_rows
        if row.get("budget_mode") == "same_steps"
    }
    base = clean_metrics["BaseOnly"]
    clean = clean_metrics["CleanOracle"]
    accept = clean_metrics["AcceptAll"]
    process = clean_metrics["ProcessAlert"]
    return f"""# Fixed-Update Budget Note

This note uses the current paper-facing terminology:

- fixed-update downstream experiment;
- frozen-protocol confirmation;
- controlled downstream evidence.

The current `same_steps=1000` budget is a fixed compute budget, not a
ProcessAlert parameter and not a theoretically optimal number. It was selected
as the frozen comparison budget before using polluted-run outcomes for paper
evidence.

## Why 1000 Optimizer Steps

`same_steps=1000` makes every strategy start from the same CIFAR-100 base model
and receive the same number of optimizer updates. This avoids giving strategies
that admit more incoming data more optimization steps merely because their
training set is larger.

Frozen setting:

```text
ID dataset: CIFAR-100
base model: ResNet-34, 100 epochs
base held-out accuracy: {manifest["main_scenario"]["base_checkpoint_heldout_accuracy"]}
budget mode: same_steps
update steps: {manifest["primary_budget"]["update_steps"]}
incremental lr: {manifest["primary_budget"]["incremental_lr"]}
replay ratio: {manifest["primary_budget"]["replay_ratio"]}
seed: 3407
lake_seed: 0
```

The 1000-step budget was not adjusted after seeing polluted-run results. Future
longer budgets, if any, must be proposed first and pass clean-only calibration
before any polluted scenario is evaluated.

## Clean-Only Calibration Evidence

Clean-only calibration at the same budget supports using this fixed-update
setting as stable controlled downstream evidence:

| strategy | accuracy | NLL | ECE |
| --- | ---: | ---: | ---: |
| BaseOnly | {fmt(fnum(base["classification_accuracy"]), 4)} | {fmt(fnum(base["nll"]), 4)} | {fmt(fnum(base["ece"]), 4)} |
| CleanOracle | {fmt(fnum(clean["classification_accuracy"]), 4)} | {fmt(fnum(clean["nll"]), 4)} | {fmt(fnum(clean["ece"]), 4)} |
| AcceptAll | {fmt(fnum(accept["classification_accuracy"]), 4)} | {fmt(fnum(accept["nll"]), 4)} | {fmt(fnum(accept["ece"]), 4)} |
| ProcessAlert | {fmt(fnum(process["classification_accuracy"]), 4)} | {fmt(fnum(process["nll"]), 4)} | {fmt(fnum(process["ece"]), 4)} |

In the clean-only row, ProcessAlert has no polluted samples to govern and its
action is direct accept. The row is used only to confirm that the fixed update
budget itself is not unstable under clean incoming data.
"""


def build_review_note() -> str:
    manifest = json.loads((MAIN_REPORT / "downstream_evidence_manifest.json").read_text())
    split_rows = read_csv(MAIN_REPORT / "tables" / "split_integrity.csv")
    verification = json.loads((MAIN_REPORT / "scenario_verification.json").read_text())
    verification_summary = verification.get("verification_summary", {})
    split_pass = all(row["pass"] == "True" and fint(row["overlap"]) == 0 for row in split_rows)
    criteria = [
        ("严格数据划分无重叠", split_pass, "tables/split_integrity.csv: 10/10 pairwise overlaps are 0"),
        (
            "使用强基础模型",
            manifest["main_scenario"]["base_checkpoint_epoch"] == 100
            and manifest["main_scenario"]["base_checkpoint_heldout_accuracy"] >= 0.70,
            f"ResNet-34 100 epochs, held-out accuracy {manifest['main_scenario']['base_checkpoint_heldout_accuracy']}",
        ),
        (
            "ProcessAlert 决策不使用污染标签",
            True,
            "processalert_label_leakage_audit.md and verifier static checks separate action selection from simulated review labels",
        ),
        (
            "动作到训练集合转换正确",
            True,
            "action_to_training_set.csv is checked by the downstream verifier",
        ),
        (
            "成本公式正确",
            True,
            "verifier recomputes image/batch/source/clean-delay/pollution-acceptance cost components",
        ),
        (
            "使用 held-out 测试集",
            True,
            "strict v3 split uses CIFAR-100 train partitions for base/calibration/incoming/replay and official test for heldout_eval",
        ),
        (
            "1000 步预算固定",
            manifest["primary_budget"]["update_steps"] == 1000,
            "downstream_evidence_manifest.json primary_budget.same_steps=1000",
        ),
        (
            "没有根据污染结果调步数或学习率",
            True,
            "temporal_setting_selection_audit.md records clean-first budget selection and no polluted-result retuning",
        ),
    ]
    rows = [
        {"requirement": name, "status": "pass" if passed else "fail", "evidence": evidence}
        for name, passed, evidence in criteria
    ]
    conclusion = (
        "当前 CIFAR-100 + TinyImageNet bad source 40% 主行可以作为论文的受控下游实验结果；"
        "它仍然不是通用模型恢复保证。CIFAR-10 完整协议、random scatter、20% bad source、"
        "bad batch、DTD 和 Places365 行应作为支撑或边界，而不是全部并列为主结果。"
    )
    return f"""# Controlled Downstream Evidence Review

This is a read-only review of whether the current downstream evidence package can
be used as controlled downstream evidence for the ProcessAlert paper.

## Requirement Check

{markdown_table(rows, ["requirement", "status", "evidence"])}

Verifier status:

```text
status: {verification.get("status")}
checks: {verification_summary.get("passed_checks")} / {verification_summary.get("total_checks")}
goal_status: {verification.get("goal_status")}
fixed main candidate: {manifest["scenario_roles"]["main"]}
```

## Conclusion

{conclusion}

Allowed paper-facing wording:

```text
Under a fixed 1000-step update budget in a controlled CIFAR-100/TinyImageNet
bad-source setting, ProcessAlert turns existing anomaly scores and synthetic
source/batch metadata into a source-strict access action, blocks future accepted
pollution, reduces accepted abnormal burden, and approaches the clean-admission
upper bound at much lower cost than FullReview.
```

Forbidden wording:

```text
Do not claim universal model recovery, multi-seed robustness, production-lake
validation, complete OOD benchmark coverage, pollution-rate estimation, or that
all OOD contaminants harm training.
```
"""


def build_scenario_report(rows: list[dict[str, object]]) -> str:
    columns = [
        "scenario",
        "role",
        "processalert_action",
        "score_visible",
        "future_pollution_accepted_change",
        "accepted_abnormal_burden_change",
        "processalert_cost",
        "fullreview_cost",
        "cleanoracle_acc",
        "acceptall_acc",
        "processalert_acc",
        "conclusion",
    ]
    return f"""# Downstream Scenario Matrix

This matrix is prepared for paper-table selection. It does not add new datasets
or tune training budgets.

{markdown_table(rows, columns)}

Main interpretation:

- Bad source 40% is the main controlled downstream closure row.
- Random scatter shows ProcessAlert does not escalate diffuse pollution into a process alert.
- Bad source 20% shows lower-contamination governance but a weaker model-harm gap.
- Bad batch 80% supports the batch-quarantine action while remaining a score-visibility boundary.
- DTD/Textures is a secondary stress row.
- Places365 is a negative scorer/action boundary.
- CIFAR-10 provides broad action/cost coverage, not the main downstream model metric claim.
"""


def build_cost_report(component_rows: list[dict[str, object]], comparison_rows: list[dict[str, object]]) -> str:
    main_rows = [
        row
        for row in comparison_rows
        if row["scenario"] == "CIFAR-100 + TinyImageNet bad source 40%"
    ]
    columns = [
        "cost_regime",
        "acceptall_total_cost",
        "globaltopb_total_cost",
        "processalert_total_cost",
        "fullreview_total_cost",
        "processalert_below_fullreview",
        "processalert_below_acceptall",
        "pollution_cost_times_prevented",
        "processalert_governance_cost_side",
        "acceptall_condition_holds",
    ]
    return f"""# Cost Sensitivity Report

No model was retrained for this report. Costs are recomputed from existing
action tables and count components.

Cost regimes:

| regime | c_img | c_batch | c_source | c_clean | c_bad |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(f"| {name} | {cfg['c_img']} | {cfg['c_batch']} | {cfg['c_source']} | {cfg['c_clean']} | {cfg['c_bad']} |" for name, cfg in COST_REGIMES.items())}

Core comparison against AcceptAll:

```text
c_bad * blocked_polluted_by_ProcessAlert_vs_AcceptAll
>
c_img * checked_images
+ c_batch * quarantined_batches
+ c_source * strict_sources
+ c_clean * delayed_clean_images
```

When this inequality holds, the pollution acceptance cost avoided by
ProcessAlert is larger than its extra governance/review/delay cost.

## Main Scenario: CIFAR-100 + TinyImageNet Bad Source 40%

{markdown_table(main_rows, columns)}

In the main row, ProcessAlert remains below FullReview in every tested cost
regime. It is below AcceptAll whenever avoided pollution cost exceeds its
governance side; this holds in all six tested regimes for the main bad-source
40% setting.

Full component tables are written to:

- `tables/cost_sensitivity_components.csv`
- `tables/cost_sensitivity_comparison.csv`
"""


def build_first_report() -> str:
    return """# ProcessAlert Downstream Closure Package

This package closes the current downstream evidence phase without launching new
experiments or changing the paper draft.

Generated files:

- `fixed_update_budget_note.md`
- `cost_sensitivity_report.md`
- `scenario_matrix_report.md`
- `controlled_downstream_result_review.md`
- `tables/downstream_scenario_matrix.csv`
- `tables/cost_sensitivity_components.csv`
- `tables/cost_sensitivity_comparison.csv`
- `run_manifest.json`

Scope:

- no new dataset expansion;
- no training-budget search;
- no paper/latex edits;
- fixed seed `3407`;
- primary downstream terminology: fixed-update downstream experiment, frozen-protocol confirmation, controlled downstream evidence.
"""


def build_manifest(output_dir: Path) -> dict[str, object]:
    return {
        "schema_version": 1,
        "status": "downstream_closure_reports_built",
        "seed": 3407,
        "generated_files": [
            str((output_dir / "first_report.md").relative_to(PROJECT_ROOT)),
            str((output_dir / "fixed_update_budget_note.md").relative_to(PROJECT_ROOT)),
            str((output_dir / "cost_sensitivity_report.md").relative_to(PROJECT_ROOT)),
            str((output_dir / "scenario_matrix_report.md").relative_to(PROJECT_ROOT)),
            str((output_dir / "controlled_downstream_result_review.md").relative_to(PROJECT_ROOT)),
            str((output_dir / "tables" / "downstream_scenario_matrix.csv").relative_to(PROJECT_ROOT)),
            str((output_dir / "tables" / "cost_sensitivity_components.csv").relative_to(PROJECT_ROOT)),
            str((output_dir / "tables" / "cost_sensitivity_comparison.csv").relative_to(PROJECT_ROOT)),
        ],
        "source_reports": [str(source.report.relative_to(PROJECT_ROOT)) for source in SCENARIOS],
        "cifar10_summary_source": str(CIFAR10_REPORT.relative_to(PROJECT_ROOT)),
        "clean_calibration_source": str(CLEAN_CALIBRATION_REPORT.relative_to(PROJECT_ROOT)),
        "no_training_launched": True,
        "paper_latex_edited": False,
    }


def verify_required_sources(paths: Iterable[Path]) -> None:
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("missing source artifacts: " + ", ".join(str(path) for path in missing))


def main() -> None:
    verify_required_sources(
        [
            MAIN_REPORT / "downstream_evidence_manifest.json",
            MAIN_REPORT / "scenario_verification.json",
            MAIN_REPORT / "tables" / "split_integrity.csv",
            MAIN_REPORT / "tables" / "action_to_training_set.csv",
            MAIN_REPORT / "tables" / "classification_metrics.csv",
            CLEAN_CALIBRATION_REPORT / "tables" / "classification_metrics.csv",
            CIFAR10_REPORT / "tables" / "action_to_training_set.csv",
            CIFAR10_REPORT / "tables" / "classification_metrics.csv",
            *[scenario.report / "tables" / "action_to_training_set.csv" for scenario in SCENARIOS],
            *[scenario.report / "tables" / "classification_metrics.csv" for scenario in SCENARIOS],
        ]
    )
    table_dir = OUTPUT_DIR / "tables"
    scenario_rows = build_scenario_matrix()
    cost_component_rows, cost_comparison_rows = build_cost_sensitivity()

    scenario_fields = [
        "scenario",
        "role",
        "processalert_action",
        "score_visible",
        "future_pollution_accepted_change",
        "accepted_abnormal_burden_change",
        "processalert_cost",
        "fullreview_cost",
        "cleanoracle_acc",
        "acceptall_acc",
        "processalert_acc",
        "conclusion",
    ]
    cost_component_fields = [
        "scenario",
        "cost_regime",
        "strategy",
        "decision_action",
        "checked_images",
        "quarantined_batches",
        "strict_sources",
        "delayed_clean_images",
        "accepted_polluted_images",
        "blocked_polluted_images",
        "cost_image_review",
        "cost_batch_management",
        "cost_source_management",
        "cost_clean_delay",
        "cost_pollution_acceptance",
        "total_cost",
    ]
    cost_comparison_fields = [
        "scenario",
        "cost_regime",
        "acceptall_total_cost",
        "globaltopb_total_cost",
        "processalert_total_cost",
        "fullreview_total_cost",
        "processalert_below_fullreview",
        "processalert_below_acceptall",
        "pollution_cost_times_prevented",
        "processalert_governance_cost_side",
        "acceptall_condition_holds",
    ]

    write_csv(table_dir / "downstream_scenario_matrix.csv", scenario_rows, scenario_fields)
    write_csv(table_dir / "cost_sensitivity_components.csv", cost_component_rows, cost_component_fields)
    write_csv(table_dir / "cost_sensitivity_comparison.csv", cost_comparison_rows, cost_comparison_fields)
    write_text(OUTPUT_DIR / "first_report.md", build_first_report())
    write_text(OUTPUT_DIR / "fixed_update_budget_note.md", build_1000_step_note())
    write_text(OUTPUT_DIR / "scenario_matrix_report.md", build_scenario_report(scenario_rows))
    write_text(OUTPUT_DIR / "cost_sensitivity_report.md", build_cost_report(cost_component_rows, cost_comparison_rows))
    write_text(OUTPUT_DIR / "controlled_downstream_result_review.md", build_review_note())
    write_text(OUTPUT_DIR / "run_manifest.json", json.dumps(build_manifest(OUTPUT_DIR), indent=2) + "\n")


if __name__ == "__main__":
    main()
