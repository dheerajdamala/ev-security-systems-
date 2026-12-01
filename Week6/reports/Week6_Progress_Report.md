# Week 6 — Progress Report & Week 7 Readiness

**Date:** 30 November 2026  
**Environment:** `E:\final\Week6\` (Week 4 and Week 5 remain frozen and untouched).

---

## 1. Exit Criteria Checklist
- [x] Week 5 findings independently verified (`Week6_Experimental_Audit.md`).
- [x] Exact cause of honest head starvation identified (`Week6_Honest_Update_Starvation_Analysis.md`).
- [x] Proposition 2 mathematically revalidated with decoupled OvR bounded loss (`Week6_Proposition2_Revalidation.md`).
- [x] Recovery candidates A/B/C analyzed (`Week6_Honest_Recovery_Design.md`).
- [x] FLTrust root-data procedure corrected (`Week6_FLTrust_Root_Correction.md` — though class-balance skew in `d_root_full` still limits `fltrust_corr`).
- [x] Clean performance & security regression evaluated across 5 seeds (`Week6_Security_Regression_Report.md`).
- [x] Statistical validation completed with honest power disclosure (`Week6_Statistical_Validation.md`).
- [x] H1–H5 reassessed honestly (`Week6_Hypothesis_Reassessment.md`).

## 2. Key Open Engineering Items for Week 7
1. **Tighten `candidate_a_ovr` Security Margin:** Add calibrated $-\tau_{\text{conf}}\eta_{\text{loss}}$ subtraction so `tgt_mal_w` drops toward `0.000` without re-introducing honest starvation.
2. **Fix `FLTrust` Root-Set Class Balance:** Sample `d_root_full` to match natural class priors (`~50%` class 0, `~50%` attacks) rather than equal `250` per class.
3. **Increase Confirmatory Seeds ($n \ge 10$) & Rounds ($T \ge 25$):** Required for Wilcoxon $p < 0.05$ statistical power and to observe full `TF-reputation` divergence on `global_rep`.
4. **Mount Real VeReMi-Extension CSVs** for H5 imbalanced V2X validation.

