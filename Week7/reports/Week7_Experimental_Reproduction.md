# Week 7 — Phase 1: Week 6 Forensic Reproduction

**Date:** 1 December 2026  
**Frozen Week 6 Source:** `E:\final\Week6\` (untouched; `pytest` verified `15 passed in 8.02s`).

---

## 1. Independent Recalculation from `Week6/outputs/metrics/confirmatory_5seed_raw.csv` (120 rows)

| Scenario | Method | Acc Mean | Worst-Class Recall | Honest Accept Rate | Target-Head Malicious Weight |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **NONE** | `original` | `0.5352` | `0.2090` | `0.3600` | `0.0000` |
| **NONE** | `candidate_a_ovr` | `0.7215` | `0.1314` | `0.8400` | `0.0000` |
| **NONE** | `fltrust_corr` | `0.4951` | `0.0000` | `1.0000` | `0.0000` |
| **S2_BLINDING** | `original` | `0.2657` | `0.0059` | `0.0788` | `0.0000` |
| **S2_BLINDING** | `candidate_a_ovr` | `0.7346` | `0.2463` | `0.5040` | **`0.6097`** |
| **S3_TF_REPUTATION** | `original` | `0.4086` | `0.0896` | `0.1757` | `0.0000` |
| **S3_TF_REPUTATION** | `candidate_a_ovr` | `0.7220` | `0.1957` | `0.4728` | **`0.3221`** |
| **S6_COMBINED** | `candidate_a_ovr` | `0.6697` | `0.0000` | `0.0000` | `0.0000` |

**Verification Verdict:** Every Week 6 number (including the target-head malicious weight leakage `0.6097` on `S2_BLINDING` and `0.3221` on `S3_TF_REPUTATION`, and `p_acc_holm >= 0.3125` across 5 seeds) is **independently confirmed**.

