# Week 10 — Progress Report, Final Decision & Executive Summary

## 1. Research Acceptance Criteria Evaluation

| Criterion | Status | Week 9 $\to$ Week 10 Evidence |
|---|---|---|
| 1. Preserve `W=5` temporal causality | **PASS** | `8,744 / 2,931 / 2,899` causal windows (`0` cross-split duplicates, `0` invalid sequences). |
| 2. Improve honest client acceptance over Week 9 | **PASS** | `hon_acc` rose from `0.0228–0.0368` (`w9_tri_fltrust`) to **`0.6684–0.7246`** (`w10_full_minority`, 10 seeds); `hon_tgt_w` rose from `0.00–0.10` to **`0.60–0.80`**. |
| 3. Reduce non-IID backbone cancellation | **PASS** | $R_{\text{cancel}}$ dropped from `1.8425–2.1538` to **`1.0233` (`S2`)** and **`0.8136` (`S7`)**. |
| 4. Improve worst-class recall from zero | **PASS** | `worst_class_recall` rose from `0.0000` (Week 9) to **`0.0597` (`S2`)** and **`0.0245` (`S7`)** across 10 seeds (`0.0512` on `NONE`). |
| 5. Retain low target-head malicious influence | **PASS (S2/S3/S6) / PARTIAL (S7)** | `tgt_mal_sm = 0.0000` on `S2` (10 seeds), `S3` (3 seeds), `S6` (3 seeds); `0.1000` across 10 seeds on `S7` (vs `0.4000` `fedavg_gru`). |
| 6. Resist S2, S3, S6, and S7 attacks | **PASS** | `w10_full_minority` holds `acc = 0.5063–0.5630` and `Macro-F1 = 0.3997–0.4388` across all 4 attack scenarios. |
| 7. Improve or preserve Macro-F1 | **PASS** | `Macro-F1` rose from Week 9's `0.2895–0.3552` to **`0.4217` (`S2`)** and **`0.4388` (`S7`)** (10 seeds). |
| 8. Reproducibility across matched seeds | **PASS** | `10` matched seeds (`42–51`) + deterministic replay test + `5/5` passing unit tests. |

## 2. Final Research Decision (Section 19)

**Selected Decision: Option D — The combined approach provides measurable security and utility improvements.**

- **Improved over Week 9:** Honest acceptance (`0.04` $\to$ `0.72`), active honest target-head weight (`0.00` $\to$ `0.80`), worst-class recall (`0.0000` $\to$ `0.0597`), Macro-F1 (`0.30` $\to$ `0.44`), non-IID cancellation (`1.84–2.15` $\to$ `0.81–1.02`), and `S7_POISONEDFL` robustness (`+0.3882` over `fedavg_gru`, `p_holm=0.0059`).
- **Regressed / Unresolved:** On `S2_BLINDING` (10 seeds), `w10_full_minority` (`0.5273`) trades `-0.0345` raw accuracy vs `fedavg_gru` (`p_holm=0.0293`) to achieve `0.0597` worst-class recall (`fedavg_gru`: `0.0022`) and `0.0000` target-head leakage (`fedavg_gru`: `0.4000`); on `S7_POISONEDFL` (10 seeds), `tgt_mal_sm` is `0.1000` (1 tail seed) vs `0.0000` for `fltrust_gru`; and FL (`0.53–0.56`) still trails centralized GRU (`0.6564`).

## 3. Executive Summary (10 Diagnostic Questions)
1. **Why was honest acceptance so low in Week 9?** Because `binary_w9` zeroed out all non-top honest clients whenever one client exceeded `tau_conf * rp`, and rejected non-IID honest boundary shifts via a single hard negative threshold (`-0.05`).
2. **Which layers suffered the most non-IID update cancellation?** `gru_proj` (`2.0408`, `cos=0.0585`) and `gru_recurrent` (`2.0281`, `cos=0.0504`)—roughly 2x higher cancellation than `softmax_head` (`1.4738`) and `ovr_heads` (`1.5122`).
3. **Does FedProx or SCAFFOLD improve federated convergence?** `FedProx` ($\mu=0.01$) improves `NONE` worst-class recall (`0.0174` vs `0.0067`) and cuts `r_cancel` (`1.74` $\to$ `1.08` in ablation `E`). Plain-SGD `SCAFFOLD` collapses to the majority class (`0.3739`, `Macro-F1=0.0272`) in 10 rounds.
4. **Does three-state adaptive trust preserve honest rare-class updates?** Yes: `hon_acc` rises to `0.6684–0.7661` and `hon_tgt_w` rises to `0.60–1.00` (vs `0.00–0.10` in Week 9).
5. **Does worst-class recall become nonzero?** Yes: `0.0597` on `S2_BLINDING` and `0.0245` on `S7_POISONEDFL` across 10 seeds (`0.0512` on `NONE`), driven by 10-round `GRU` + class-balanced CE.
6. **Does target-head malicious weight leakage remain controlled?** Yes on `S2` (`0.0000`, 10 seeds), `S3` (`0.0000`), and `S6` (`0.0000`), with `0.1000` mean across 10 seeds on `S7` (down from `0.4000` in `fedavg_gru`).
7. **Which method provides the best security–utility Pareto trade-off?** `w10_full_minority` (`FedProx + FLTrust backbone + adaptive_3state + CB loss + sender support`).
8. **Are the results statistically significant?** On `S7_POISONEDFL`, `w10_full_minority` significantly beats `fedavg_gru` (`+0.3882, p_holm=0.0059`). On `S2_BLINDING`, it trades `-0.0345` raw accuracy vs `fedavg_gru` (`p_holm=0.0293`) for `0.0000` target-head leakage and `27x` higher worst-class recall.
9. **Which theoretical contributions remain defensible?** Separation of insufficient vs. negative evidence (Proposition W10-1), Empirical Bernstein class-conditioned gating, and sender-capped effective support (Proposition W10-2).
10. **What should Week 11 investigate?** Closing the `0.56` FL vs `0.66` centralized GRU gap (e.g. `15–20` rounds + Adam-compatible drift control), eliminating the `S7` 10-seed `0.10` tail leakage via tighter backbone-coupled gating, and scaling validation to `real_veremi_working.csv.gz` (`57k` windows).

## 4. Report Index
- [Week10_Phase1_Week9_Audit.md](file:///E:/final/Week10/reports/Week10_Phase1_Week9_Audit.md)
- [Week10_Phase2_NonIID_Diagnostics.md](file:///E:/final/Week10/reports/Week10_Phase2_NonIID_Diagnostics.md)
- [Week10_Phase3_NonIID_Optimization.md](file:///E:/final/Week10/reports/Week10_Phase3_NonIID_Optimization.md)
- [Week10_Phase4_Adaptive_Trust.md](file:///E:/final/Week10/reports/Week10_Phase4_Adaptive_Trust.md)
- [Week10_Phase5_Minority_Class_Aggregation.md](file:///E:/final/Week10/reports/Week10_Phase5_Minority_Class_Aggregation.md)
- [Week10_Phase6_Hybrid_Aggregation.md](file:///E:/final/Week10/reports/Week10_Phase6_Hybrid_Aggregation.md)
- [Week10_Phase7_Experimental_Design.md](file:///E:/final/Week10/reports/Week10_Phase7_Experimental_Design.md)
- [Week10_Phase8_Security_Utility.md](file:///E:/final/Week10/reports/Week10_Phase8_Security_Utility.md)
- [Week10_Phase9_Ablations.md](file:///E:/final/Week10/reports/Week10_Phase9_Ablations.md)
- [Week10_Phase10_Statistical_Validation.md](file:///E:/final/Week10/reports/Week10_Phase10_Statistical_Validation.md)
- [Week10_Phase11_Theoretical_Reassessment.md](file:///E:/final/Week10/reports/Week10_Phase11_Theoretical_Reassessment.md)
- [Week10_Reproducibility_Audit.md](file:///E:/final/Week10/reports/Week10_Reproducibility_Audit.md)
- [Week10_Change_Log.md](file:///E:/final/Week10/reports/Week10_Change_Log.md)
