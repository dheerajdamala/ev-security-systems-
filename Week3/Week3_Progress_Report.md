# Week 3 — Progress Report & Exit Criteria Check

**Date:** 30 November 2026  
**Deliverables Created in `E:\final\Week3\`:** All 9 required documents (`Week3_Consistency_Audit.md` through `Week3_Progress_Report.md`), including the mathematical-to-algorithm traceability table, Mermaid execution flowchart, Mermaid dependency diagram, and unresolved research decisions.

---

## 1. Week 3 Exit Criteria Verification

| Exit Criterion | Status | Evidence |
| :--- | :--- | :--- |
| Mathematical assumptions map consistently to algorithmic operations | **Complete** | `Week3_Consistency_Audit.md` (7-point audit + traceability matrix, using corrected factor-32 $n_{\min}$, anchored rollback, retention switch). |
| All major algorithms have complete pseudocode | **Complete** | `Week3_Algorithm_Specification.md` (Modules A–E) + `Week3_End_to_End_Pseudocode.md` (11-stage round-by-round pseudocode + flowchart). |
| Dataset feasibility is established | **Complete** | `Week3_Dataset_Feasibility_Report.md` (VeReMi-Extension 19 attack classes, explicit separation of real vs. derived vs. simulated RSU vs. synthetic FL labels, ID-disjoint split). |
| Baselines have reproducibility specifications | **Complete** | `Week3_Baseline_Reproducibility.md` (7 baselines with known deviations explicitly documented). |
| Attack scenarios are formally configurable | **Complete** | `Week3_Attack_Simulator_Specification.md` (S1–S7 + deterministic YAML schema). |
| Software architecture is finalized | **Complete** | `Week3_Software_Architecture.md` (13-folder modular PyTorch layout + dependency diagram). |
| Unit tests and validation criteria are specified | **Complete** | `Week3_Testing_and_Validation_Plan.md` (12 unit/property test suites + edge-case & leakage assertions). |
| Unresolved mathematical & engineering issues documented | **Complete** | Listed below (UD-1, UD-2, UD-3). |

---

## 2. List of Unresolved Research Decisions (Carried into Week 4 Pilot)

1. **UD-1 (Non-IID Honest Calibration):** Decide between *no-harm gating* ($s(i,c) \ge -\tau_{\text{nonIID}}$) vs. *local-support-conditioned scoring* for honest RSUs lacking rare class-$c$ samples.
2. **UD-2 (Tightness of $n_{\min}$ for Rare VeReMi Classes):** Factor-32 Hoeffding can require $>10{,}000$ samples for small $\gamma_c$; evaluate **empirical Bernstein** or **soft-margin loss** bounds in the Week 4 pilot while keeping Proposition 2-Revised intact.
3. **UD-3 (Backbone Weighting $w_i^\phi$):** Select between uniform clipped FedAvg ($1/K$), coordinate-wise median, or $\min_c \alpha(i,c)$ via pilot ablation.

---

## 3. Week 4 Engineering Plan
1. Scaffold the Python/PyTorch package under `E:\final\Week3\` and implement all 12 `pytest` suites first.
2. Verify all unit tests and data-leakage assertions pass (`pytest -v`).
3. Run a small-scale pilot ($K=10$, 5 VeReMi classes) to resolve UD-1, UD-2, and UD-3 before launching full 5-seed experiments.

