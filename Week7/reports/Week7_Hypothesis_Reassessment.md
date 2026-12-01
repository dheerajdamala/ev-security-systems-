# Week 7 — Phase 8: Hypothesis Reassessment (H1–H5) on Real VeReMi-Extension

**Note:** Original hypotheses are preserved verbatim; verdicts reflect actual 10-seed measurements on `real_veremi_15k.csv.gz` (`20` classes, `8` rounds).

| Hypothesis | Week 6 Status | Week 7 Status | Supporting Evidence & Remaining Limitations |
| :--- | :--- | :---: | :--- |
| **H1** (Global vs. class-conditioned under multi-class blinding) | Partially supported | **Partially Supported (Security Confirmed, Utility Not Supported)** | `confidence_calibrated` achieved `tgt_mal = 0.0000` on `S2_BLINDING` (vs `0.4010` `global_rep`, `0.4000` `fedavg`/`fltrust_corr`), **but** did not improve `worst_class_recall` (`0.0000` across all methods) and had lower accuracy (`0.0510` vs `0.3377`, $p_{\text{holm}} = 0.0078$). |
| **H2** (Trust farming breaks reputation without refresh) | Inconclusive | **Partially Supported (Weight Leakage Confirmed)** | On `S3_TF_REPUTATION`, `global_rep` accepted `0.2039` malicious weight (`tgt_mal = 0.2039`) vs `0.1000` (`mal_acc = 0.0238`) for `confidence_calibrated`, though `global_rep` accuracy did not collapse in 8 rounds (`0.3095`). |
| **H3** (RSU physical evidence resistance) | Not yet supported | **Inconclusive** | `S6_COMBINED` triggered safe `INSUFFICIENT_EVIDENCE` freeze (`tgt_mal = 0.0000`, `hon = 0.0000`), preventing poisoning without demonstrating active learning recovery under physical noise. |
| **H4** (Evidence-quality gating under label noise) | Partially supported | **Not Supported (on 20-Class Real VeReMi Utility)** | Dual-gate Empirical Bernstein eliminated `candidate_a_ovr`'s target-head leakage (`0.8853 -> 0.0000` on `S2`), **but** caused statistically significant utility loss (`acc = 0.0503`, $p_{\text{holm}} = 0.0078$). |
| **H5** (Benefits under imbalanced V2X attacks) | Inconclusive | **Not Supported (Under Current 32-Unit MLP & 8-Round Horizon)** | On 20-class real VeReMi-Extension, `worst_class_recall = 0.0000` for all 7 methods; requires deeper sequence model (Bi-LSTM per `paper 10.pdf`) and $T \ge 30$ rounds. |
