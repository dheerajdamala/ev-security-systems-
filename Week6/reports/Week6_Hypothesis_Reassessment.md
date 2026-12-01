# Week 6 — Hypothesis Reassessment (H1–H5)

**Basis:** 5-seed confirmatory experiments (`E:\final\Week6\outputs\metrics\confirmatory_5seed_summary.csv` & `statistical_tests.csv`).

| Hypothesis | Week 5 Status | Week 6 Status | Supporting Measurements & Statistical Evidence | Remaining Limitations |
| :--- | :--- | :--- | :--- | :--- |
| **H1** (Global vs. class-conditioned under multi-class blinding) | Inconclusive | **Partially Supported (Mixed)** | On `S2_BLINDING`, `candidate_a_ovr` achieved the **highest worst-class recall (`0.2463`)** of all 6 methods (vs. `0.2293` `global_rep`, `0.1200` `lfighter`, `0.0000` `fltrust_corr`), **but** had lower overall accuracy (`0.7346` vs `0.8651`) and `tgt_mal_w = 0.6097`; `p_wr_holm = 1.000` ($n=5$). | Needs $n \ge 10$ seeds and tighter $\eta_{\text{loss}}$ margin to eliminate `tgt_mal_w`. |
| **H2** (Trust farming breaks reputation without refresh) | Partially Supported | **Inconclusive / Not Yet Supported** | On `S3_TF_REPUTATION`, `global_rep` retained `mal_acc = 0.1976`, **yet** maintained `acc = 0.8616, wr = 0.2280` because `poison_scale = 2.0` over 8 rounds did not collapse `global_rep` (while `lfighter` achieved `0.000` malicious weight and `acc = 0.8693`). | Need stronger `TF-reputation` attack intensity / longer horizon ($T \ge 30$ rounds) to test if `global_rep` collapses. |
| **H3** (RSU physical evidence resistance) | Inconclusive | **Inconclusive** | On `S6_COMBINED` (`eps_c = 0.31 >= gamma_c/4`), `candidate_a_ovr` safely froze (`mal_acc = 0.000`), preventing poisoning **but** also halting learning (`wr = 0.000`). | Requires $q \ge 2$ quorum filtering to keep $\epsilon_c < \gamma_c / 4$ under $f_{\text{ref}} = 0.2$. |
| **H4** (Evidence-quality gating under label noise) | Inconclusive | **Partially Supported (Utility Recovery Confirmed)** | Switching from `original` to `candidate_a_ovr` improved clean `NONE` accuracy (`0.5352 -> 0.7215`, $d=0.734$) and `S2` worst-class recall (`0.0059 -> 0.2463`, $d=2.824$), **but** removing $-\eta_c$ increased `tgt_mal_w`. | Must re-introduce calibrated $-\tau_{\text{conf}}\eta_{\text{loss}}$ margin. |
| **H5** (Benefits under imbalanced V2X attacks) | Inconclusive | **Inconclusive** | Tested only on synthetic balanced-ish schema (`~15%` per attack class); real imbalanced VeReMi-Extension CSVs not yet mounted. | Mount real VeReMi-Extension dataset in Week 7. |

