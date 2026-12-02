# Week 9 — Phase 9: Statistical Validation Report

## 1. Experimental Unit & Design
Each independent federated run (unique random seed controlling client/malicious sampling, local shuffling, and `D_ref` sampling) is treated as the statistical unit (never individual BSM windows). Paired Wilcoxon signed-rank tests (`scipy.stats.wilcoxon`) with Holm-Bonferroni (`p_holm`) correction compare `hybrid_tri_state` against `fedavg_full`, `fltrust_temporal`, `hybrid_ungated`, and `hybrid_soft_w8`.
- **Exploratory / Screening:** `5` matched seeds (`42–46`) across all `5` scenarios.
- **Confirmatory:** `10` matched seeds (`42–51`) on `S2_BLINDING` and `S7_POISONEDFL`.

Source: [week9_stats.csv](file:///E:/final/Week9/outputs/metrics/week9_stats.csv).

## 2. Results Summary

### 2.1 Confirmatory 10-Seed Comparisons (`hybrid_tri_state` vs. Baselines)

| Scenario | Comparison (`vs`) | Mean Acc Diff | Cohen's $d$ | Raw $p$ | Holm-Adjusted $p$ |
|---|---|---:|---:|---:|---:|
| `S2_BLINDING` | `fedavg_full` | -0.0117 | -0.473 | 0.1836 | 0.3672 |
| `S2_BLINDING` | `fltrust_temporal` | -0.0155 | -0.388 | 0.4316 | 0.4316 |
| `S2_BLINDING` | `hybrid_ungated` | -0.0204 | -0.896 | 0.0352 | 0.1094 |
| `S2_BLINDING` | `hybrid_soft_w8` | -0.0197 | -0.847 | 0.0273 | 0.1094 |
| `S7_POISONEDFL` | `fedavg_full` | **+0.1775** | **+4.254** | 0.0020 | **0.0078** |
| `S7_POISONEDFL` | `fltrust_temporal` | **-0.1862** | **-3.359** | 0.0020 | **0.0078** |
| `S7_POISONEDFL` | `hybrid_ungated` | **-0.1723** | **-4.691** | 0.0020 | **0.0078** |
| `S7_POISONEDFL` | `hybrid_soft_w8` | +0.0055 | +0.141 | 0.6523 | 0.6523 |

### 2.2 Exploratory 5-Seed Comparisons (`NONE`, `S3_TF_REPUTATION`, `S6_COMBINED`)
Across `NONE`, `S3_TF_REPUTATION`, and `S6_COMBINED`, no accuracy difference between `hybrid_tri_state` and the 4 baselines reaches statistical significance (`p_holm >= 0.2500`; `diff_acc` ranges from `-0.0255` to `+0.0158`).

## 3. Statistical Interpretation
1. Under `S2_BLINDING`, `NONE`, `S3_TF_REPUTATION`, and `S6_COMBINED`, `hybrid_tri_state` achieves **statistically indistinguishable accuracy** from `fedavg_full` and `fltrust_temporal` (`p_holm >= 0.3672`) while eliminating target-head malicious weight (`0.0000` vs `0.275–0.404`).
2. Under `S7_POISONEDFL` (10 seeds), `hybrid_tri_state` significantly outperforms `fedavg_full` (`+0.1775, p_holm=0.0078`) but significantly trails `fltrust_temporal` (`-0.1862, p_holm=0.0078`) and `hybrid_ungated` (`-0.1723, p_holm=0.0078`).

