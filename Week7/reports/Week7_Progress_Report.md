# Week 7 — Final Progress Report

**Date:** 1 December 2026  
**Status:** **ALL PHASES (1–9) COMPLETE ON REAL VeReMi-EXTENSION (`38/38` attack archives; `MixAll_0024.zip` excluded).**

## Key Outcomes
1. **Real Dataset Acquisition & Audit:** Acquired and verified `82,260,045` real VeReMi-Extension BSM rows across all 20 classes (`0..19`) via Kaggle (`dheerajdamala/veremi-extension-dataset-acquisition-processing`), audited duplicates (`2,480` full-BSM duplicates vs `45,773,981` `(sender, sendTime)` repeats), and built sender-disjoint splits (`real_veremi_working.csv.gz`, `real_veremi_15k.csv.gz`).
2. **Security vs. Utility Finding (`218` Confirmatory Runs + `21` Ablations):**
   - `confidence_calibrated` (Empirical Bernstein dual-gate OvR) **eliminated** `candidate_a_ovr`'s target-head malicious weight leakage (`0.8853 → 0.0000` on `S2_BLINDING`; `0.8875 → 0.1000` on `S3_TF_REPUTATION`).
   - However, on 20-class real VeReMi-Extension over 8 rounds with a 32-unit MLP, strict dual-gate filtering reduced honest acceptance (`0.18–0.23`) and accuracy (`0.050–0.053` vs `0.362` `FedAvg`, $p_{\text{holm}} = 0.0078$).
3. **Next Steps (If Extending Beyond Week 7):** Replace the 32-unit single-frame MLP with a multi-frame Bi-LSTM/1D-CNN (`paper 10.pdf`) over $T \ge 30$ rounds so honest updates consistently clear Empirical Bernstein thresholds on 20-class VeReMi-Extension.
