# ProcessAlert Nature-style Figure Pack

This report summarizes the figures generated for the ProcessAlert ICDE manuscript draft. Figures are written as editable SVG with PNG previews and PDF exports.

## Figure Files

### Figure 1: protocol-level action accuracy heatmap

- Core conclusion: Protocol-level heatmap shows ProcessAlert across the unified protocol grid; missing ImageNet-100 high-severity protocols are marked as n/a.
- `reports/processalert_nature_figures_seed3407/figures/fig01_protocol_accuracy_heatmap.svg`
- `reports/processalert_nature_figures_seed3407/figures/fig01_protocol_accuracy_heatmap.png`
- `reports/processalert_nature_figures_seed3407/figures/fig01_protocol_accuracy_heatmap.pdf`

### Figure 2: method-level overall comparison

- Core conclusion: Overall comparison summarizes accuracy, accepted pollution, blocked pollution, and cost under the kNN unified protocol grid.
- `reports/processalert_nature_figures_seed3407/figures/fig02_method_overall_comparison.svg`
- `reports/processalert_nature_figures_seed3407/figures/fig02_method_overall_comparison.png`
- `reports/processalert_nature_figures_seed3407/figures/fig02_method_overall_comparison.pdf`

### Figure 3: accepted versus blocked pollution

- Core conclusion: Stacked bars show that action accuracy is paired with lower accepted pollution and higher blocked pollution.
- `reports/processalert_nature_figures_seed3407/figures/fig03_pollution_accepted_blocked.svg`
- `reports/processalert_nature_figures_seed3407/figures/fig03_pollution_accepted_blocked.png`
- `reports/processalert_nature_figures_seed3407/figures/fig03_pollution_accepted_blocked.pdf`

### Figure 4: persistent-source rate curve

- Core conclusion: Persistent-source curve shows the statistical boundary near 5% and stable future blocking at higher rates.
- `reports/processalert_nature_figures_seed3407/figures/fig04_p4_persistent_rate_curve.svg`
- `reports/processalert_nature_figures_seed3407/figures/fig04_p4_persistent_rate_curve.png`
- `reports/processalert_nature_figures_seed3407/figures/fig04_p4_persistent_rate_curve.pdf`

### Figure 5: audit budget sensitivity

- Core conclusion: Budget curves show the tradeoff between sample review budget, accepted pollution, and total audit cost.
- `reports/processalert_nature_figures_seed3407/figures/fig05_budget_sensitivity.svg`
- `reports/processalert_nature_figures_seed3407/figures/fig05_budget_sensitivity.png`
- `reports/processalert_nature_figures_seed3407/figures/fig05_budget_sensitivity.pdf`

### Figure 6: cost sensitivity

- Core conclusion: Cost sensitivity shows ProcessAlert remains below full review and accept-all under the main downstream scenario.
- `reports/processalert_nature_figures_seed3407/figures/fig06_cost_sensitivity.svg`
- `reports/processalert_nature_figures_seed3407/figures/fig06_cost_sensitivity.png`
- `reports/processalert_nature_figures_seed3407/figures/fig06_cost_sensitivity.pdf`

### Figure 7: downstream evidence

- Core conclusion: Downstream panels separate accuracy, future pollution, and audit cost for controlled CIFAR-100 scenarios.
- `reports/processalert_nature_figures_seed3407/figures/fig07_downstream_evidence.svg`
- `reports/processalert_nature_figures_seed3407/figures/fig07_downstream_evidence.png`
- `reports/processalert_nature_figures_seed3407/figures/fig07_downstream_evidence.pdf`

### Figure 8: mixed temporal system case

- Core conclusion: Mixed temporal case shows how combined source strictness, batch quarantine, and sample cleaning reduce residual burden.
- `reports/processalert_nature_figures_seed3407/figures/fig08_mixed_temporal_case.svg`
- `reports/processalert_nature_figures_seed3407/figures/fig08_mixed_temporal_case.png`
- `reports/processalert_nature_figures_seed3407/figures/fig08_mixed_temporal_case.pdf`

### Figure 9: audit ablation heatmap

- Core conclusion: Ablation heatmap highlights why binomial burden and hypergeometric concentration need to be combined.
- `reports/processalert_nature_figures_seed3407/figures/fig09_audit_ablation_heatmap.svg`
- `reports/processalert_nature_figures_seed3407/figures/fig09_audit_ablation_heatmap.png`
- `reports/processalert_nature_figures_seed3407/figures/fig09_audit_ablation_heatmap.pdf`

## Recommended Placement

- Main text candidates: `fig01_protocol_accuracy_heatmap`, `fig02_method_overall_comparison`, `fig03_pollution_accepted_blocked`, `fig04_p4_persistent_rate_curve`, `fig06_cost_sensitivity`, `fig07_downstream_evidence`.
- Appendix candidates: `fig05_budget_sensitivity`, `fig08_mixed_temporal_case`, `fig09_audit_ablation_heatmap`.
- Figure captions should remain in LaTeX below the figure; figures intentionally avoid large internal titles.

## Data Sources

- `reports/processalert_unified_protocol_grid_seed3407/tables/unified_method_summary_knn.csv`: available
- `reports/processalert_unified_protocol_grid_seed3407/tables/unified_protocol_summary_knn.csv`: available
- `reports/processalert_unified_protocol_grid_seed3407/tables/unified_processalert_by_protocol_knn.csv`: available
- `reports/processalert_unified_protocol_grid_seed3407/tables/unified_p4_curve_knn.csv`: available
- `reports/processalert_supplemental_audit_grid_seed3407/tables/audit_ablation_summary.csv`: available
- `reports/processalert_supplemental_audit_grid_seed3407/tables/budget_sensitivity_summary.csv`: available
- `reports/processalert_downstream_closure_seed3407/tables/downstream_scenario_matrix.csv`: available
- `reports/processalert_downstream_closure_seed3407/tables/cost_sensitivity_comparison.csv`: available
- `reports/processalert_cifar100_downstream_matrix_mixed_seed3407/tables/mixed_temporal_action_costs.csv`: available

## Notes

- The unified protocol tables are present and used for the main protocol, method, pollution, and P4 figures.
- ImageNet-100 has been refreshed to the same 13-protocol grid, with 130 kNN action/cost rows.
- Method names are normalized for plot labels only; the underlying CSV values are unchanged.
- Current LaTeX figure references stop at fig09; no fig10 was generated. The latest layout pass treats the user-mentioned fig10 concern as existing appendix figures fig08/fig09.

## Verification

- Pending: `py_compile`.
- Pending: key figure file existence check.
- Pending: `git diff --check`.
