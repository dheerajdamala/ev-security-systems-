# Week 7 — Controlled Security Experiments on Real VeReMi-Extension

**Date:** 1 December 2026  
**Dataset:** `E:\final\Week7\outputs\metrics\real_veremi_15k.csv.gz` (`15,000` deduplicated real VeReMi-Extension BSM rows, 20 classes `0..19`, sender-disjoint `65/18/26` senders).  
**Raw Results:** `E:\final\Week7\outputs\metrics\real_veremi_10seed_raw.csv` & `real_veremi_summary.csv` (`218` runs).

---

## 1. Real VeReMi-Extension Results Summary

| Scenario | Method | $n$ | Overall Acc | Macro-F1 | Worst-Class Recall | Honest Accept | Mal. Accept | Target-Head Mal. Weight |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NONE** | `fedavg` | 10 | `0.3624 ± 0.0279` | `0.0680` | `0.0000` | `1.0000` | `0.0000` | `0.0000` |
| **NONE** | `global_rep` | 10 | `0.3609 ± 0.0210` | `0.0669` | `0.0000` | `1.0000` | `0.0000` | `0.0000` |
| **NONE** | `lfighter` | 10 | `0.3328 ± 0.0598` | `0.0667` | `0.0000` | `1.0000` | `0.0000` | `0.0000` |
| **NONE** | `fltrust_corr` | 3 | `0.3704 ± 0.0054` | `0.0353` | `0.0000` | `1.0000` | `0.0000` | `0.0000` |
| **NONE** | `candidate_a_ovr` | 10 | `0.0731 ± 0.0086` | `0.0685` | `0.0000` | `0.7263` | `0.0000` | `0.0000` |
| **NONE** | `confidence_calibrated` | 10 | `0.0503 ± 0.0059` | `0.0297` | `0.0000` | `0.2263` | `0.0000` | `0.0000` |
| **NONE** | `original` | 3 | `0.0418 ± 0.0085` | `0.0382` | `0.0000` | `0.2456` | `0.0000` | `0.0000` |
| **S2_BLINDING** | `confidence_calibrated` | 10 | `0.0510 ± 0.0061` | `0.0313` | `0.0000` | `0.1847` | `0.0469` | **`0.0000`** |
| **S2_BLINDING** | `candidate_a_ovr` | 10 | `0.0895 ± 0.0427` | `0.0716` | `0.0000` | `0.4379` | `0.2989` | `0.8853` |
| **S2_BLINDING** | `lfighter` | 10 | `0.3325 ± 0.0588` | `0.0604` | `0.0000` | `0.6167` | `0.3833` | `0.3833` |
| **S2_BLINDING** | `global_rep` | 10 | `0.3377 ± 0.0587` | `0.0613` | `0.0000` | `0.5990` | `0.4010` | `0.4010` |
| **S2_BLINDING** | `fedavg` | 10 | `0.3396 ± 0.0581` | `0.0602` | `0.0000` | `0.6000` | `0.4000` | `0.4000` |
| **S2_BLINDING** | `fltrust_corr` | 3 | `0.3713 ± 0.0047` | `0.0360` | `0.0000` | `0.6000` | `0.4000` | `0.4000` |
| **S3_TF_REPUTATION** | `confidence_calibrated` | 10 | `0.0526 ± 0.0061` | `0.0327` | `0.0000` | `0.1848` | `0.0238` | **`0.1000`** |
| **S3_TF_REPUTATION** | `candidate_a_ovr` | 10 | `0.0827 ± 0.0206` | `0.0749` | `0.0000` | `0.4221` | `0.1952` | `0.8875` |
| **S3_TF_REPUTATION** | `lfighter` | 10 | `0.2902 ± 0.0930` | `0.0607` | `0.0000` | `0.6282` | `0.1420` | `0.1420` |
| **S3_TF_REPUTATION** | `global_rep` | 10 | `0.3095 ± 0.0743` | `0.0517` | `0.0000` | `0.5961` | `0.2039` | `0.2039` |
| **S6_COMBINED** | `confidence_calibrated` | 10 | `0.0603 ± 0.0277` | `0.0290` | `0.0000` | `0.0000` | `0.0000` | **`0.0000`** |
| **S7_POISONEDFL** | `confidence_calibrated` | 3 | `0.0320 ± 0.0173` | `0.0197` | `0.0000` | `0.2105` | `0.0526` | `0.3333` |

## 2. Honest Scientific Interpretation
1. **Target-Head Security Achieved:** `confidence_calibrated` reduced target-head malicious weight from `0.8853` (`candidate_a_ovr`) / `0.4010` (`global_rep`) down to **`0.0000`** on `S2_BLINDING` and from `0.8875` down to **`0.1000`** on `S3_TF_REPUTATION`.
2. **Classification Utility Deficit (Negative Finding):** On 20-class real VeReMi-Extension (`19` subtle attack types + `0` normal) with a 32-unit MLP over 8 rounds, even `FedAvg` only reached `Macro-F1 = 0.0680` (`worst_class_recall = 0.0000`), and `confidence_calibrated` over-rejected honest updates (`hon = 0.1847–0.2263`), yielding `overall_acc = 0.0503–0.0526`.
