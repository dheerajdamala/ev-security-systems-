# Week 8 — Progress Report & Executive Decision

## 1. Executive Summary (9 Key Diagnostic Questions)

1. **Were all Week 7 results accurately reproduced?** Yes. [Week8_Phase1_Forensic_Reproduction.md](file:///E:/final/Week8/reports/Week8_Phase1_Forensic_Reproduction.md) verified `218` confirmatory log directories matching `real_veremi_10seed_raw.csv`, `21` ablation log directories, and `82,260,045` raw rows (`2,480` full-BSM duplicates; `82,257,565` unique BSMs; `45,773,981` `(sender, sendTime)` repeats).
2. **Why did Week 7 models collapse to ~5% accuracy?** Two compounding causes:
   - **Extreme kinematic outliers:** Phase 2 found `dt` (`max=26,601.03s`), `e_pv` (`max=45,703.65`), and `e_va` (`max=82,465.45`) compress 99.9% of z-score inputs near zero.
   - **Single-frame ambiguity + strict gating:** Single-frame BSM features cap centralized MLP `Macro-F1` at `0.1864` (`MLP_256_ce_weighted`), while Week 7's strict dual gate (`zp > tau_conf * rp`) rejected honest updates (`hon_acc = 0.18–0.23`).
3. **Can the dataset and model learn the 20-class task?** Partially. Centrally, `HistGradientBoosting` reaches `acc = 0.5217, macro_f1 = 0.3409`, `log1p+clip` single-frame MLP (`h=128, pw=3.0`) reaches `acc = 0.4317, macro_f1 = 0.2062`, and `W=5` sender-disjoint temporal windows reach `macro_f1 = 0.3233, worst_class_recall = 0.0323` (`19/19` nonzero attack classes).
4. **Why did FedAvg underperform centralized models?** Phase 4 showed `FedAvg` exhibits `3.03x` non-IID parameter-update cancellation (`mean_client_phi_norm = 1.1041` vs `agg_phi_norm = 0.3640`) across sender-disjoint clients.
5. **Did Week 8 recovery improve OvR FL accuracy?** Yes: OvR accuracy more than doubled from Week 7's `0.0503–0.0526` to **`0.1109–0.1397`** (`0.2469` under `S6_COMBINED`), and `soft_dual_0.05` recovered honest acceptance from `0.18–0.23` to **`0.3733–0.6000`**.
6. **Does OvR match Softmax FL (`FedAvg` / `FLTrust`) utility?** No. `fedavg` (`0.2615–0.3058`) and `fltrust_corr` (`0.2219–0.3267`) remain ~2x higher in overall accuracy across `NONE`, `S2`, `S3`, and `S7` (`diff_acc = -0.0822` to `-0.2029`), because 20 binary OvR heads over-predict rare attack classes.
7. **What happens to security when the dual gate is softened?** On `S7_POISONEDFL`, `soft_dual_0.05` holds `tgt_mal_w = 0.0000` with `acc = 0.1397`. On `S2_BLINDING` and `S3_TF_REPUTATION`, however, `neg_tol=0.05` re-admits target-head malicious weight (`0.4994` and `0.5970`), whereas hard `dual_t0.0` (`0.0000` on `S2`) and `dual_w7_t0.1` (`0.0000` on `S3`) block it at lower honest acceptance.
8. **Are any Pareto accuracy differences statistically significant?** No (`p_holm >= 0.2500` across all 20 comparisons at `n=5` seeds).
9. **Is worst-class recall solved in FL?** No (`0.0000` across all 175 Pareto runs and 12 ablations in 8-round single-frame FL).

## 2. Research Decision (Options A–E)

**Selected Decision: Option D (Hybrid Softmax-Backbone + Class-Conditioned Per-Head Architecture, paired with `W=5` Temporal Windows for Week 9).**

- **Why not Option A (Accept current OvR dual-gate as-is):** OvR still trails `FedAvg`/`FLTrust` by `0.13–0.20` accuracy and either over-rejects honest clients (`dual_t0.0`) or leaks target-head malicious weight on `S2`/`S3` (`soft_dual_0.05`).
- **Why Option D:** Phase 3–6 proved that (1) Softmax CE (`FedAvg`/`FLTrust`) provides ~2x higher overall accuracy (`0.26–0.33`) than 20 independent OvR binary heads (`0.11–0.14`), while (2) `W=5` temporal windows are required to lift `Macro-F1` to `0.3233` and `worst_class_recall > 0` (`19/19` nonzero attack classes). Moving to a shared temporal backbone with softmax utility calibration plus class-conditioned head-level gating directly addresses both bottlenecks.

## 3. Complete Week 8 Report Index
- [Week8_Phase1_Forensic_Reproduction.md](file:///E:/final/Week8/reports/Week8_Phase1_Forensic_Reproduction.md)
- [Week8_Phase2_Dataset_Diagnostics.md](file:///E:/final/Week8/reports/Week8_Phase2_Dataset_Diagnostics.md)
- [Week8_Phase3_Centralized_Upper_Bound.md](file:///E:/final/Week8/reports/Week8_Phase3_Centralized_Upper_Bound.md)
- [Week8_Phase4_FedAvg_Diagnostics.md](file:///E:/final/Week8/reports/Week8_Phase4_FedAvg_Diagnostics.md)
- [Week8_Phase5_Model_Recovery.md](file:///E:/final/Week8/reports/Week8_Phase5_Model_Recovery.md)
- [Week8_Phase6_Security_Utility_Pareto.md](file:///E:/final/Week8/reports/Week8_Phase6_Security_Utility_Pareto.md)
- [Week8_Phase7_Statistical_Validation.md](file:///E:/final/Week8/reports/Week8_Phase7_Statistical_Validation.md)
- [Week8_Phase8_Ablation_Report.md](file:///E:/final/Week8/reports/Week8_Phase8_Ablation_Report.md)
- [Week8_Hypothesis_Reassessment.md](file:///E:/final/Week8/reports/Week8_Hypothesis_Reassessment.md)
- [Week8_Reproducibility_Audit.md](file:///E:/final/Week8/reports/Week8_Reproducibility_Audit.md)
- [Week8_Change_Log.md](file:///E:/final/Week8/reports/Week8_Change_Log.md)

