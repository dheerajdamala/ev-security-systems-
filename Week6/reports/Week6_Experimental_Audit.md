# Week 6 — Forensic Audit of Week 5 Stage C Experiments

**Audit Date:** 30 November 2026  
**Audited Artifacts:** `E:\final\Week5\outputs\logs\stage_c\stage_c_raw_results.csv`, `stage_c_summary.csv`, and per-round `metrics.jsonl`.

---

## 1. Independent Metric Recalculation
All 105 rows (`7 baselines × 5 scenarios × 3 seeds`) in `stage_c_raw_results.csv` were independently re-aggregated:
- **`NONE` (`class_conditioned`):** Seeds `[42, 43, 44]` gave `overall_acc = [0.2663, 0.8023, 0.2873]`, mean `0.4520 ± 0.3036` — **matches** Week 5 report.
- **`S2_BLINDING` (`class_conditioned`):** `mal_acc_mean = 0.046385` (seeds `[0.0696, 0.0695, 0.0000]`).
- **`S3_TF_REPUTATION` (`class_conditioned`):** `mal_acc_mean = 0.033626` (seeds `[0.0438, 0.0571, 0.0000]`).
- **`S6_COMBINED` (`class_conditioned`):** `mal_acc_mean = 0.000000` (all 3 seeds `0.0000`).

## 2. Critical Measurement Scope Finding
In `Week5/src/experiments/run_fl.py` (line 112), `client_weights = alpha.mean(axis=1)` and `malicious_acceptance_rate = sum(client_weights[spenders])`.
- **What `0.046`, `0.034`, `0.000` actually represent:** The **mean normalized aggregation weight assigned to active spenders averaged across all $C$ heads** (including non-target heads where spenders behaved honestly!). They do **not** isolate **target-head malicious weight leakage** ($\max_{c \in S}\sum_{i \in B_{\text{spend}}} \alpha(i,c)$), nor do they measure update acceptance rate when heads are frozen (`alpha_sum = 0`).
- **Action for Week 6:** Log both `malicious_acceptance_rate` (mean across heads) and **`target_head_malicious_weight`** (max across $c \in S$) separately, plus `honest_acceptance_rate`.

