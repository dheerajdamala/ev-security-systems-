# Week 8 — Phase 7: Statistical Validation Report

## 1. Methodology
Paired Wilcoxon signed-rank tests (`scipy.stats.wilcoxon`) were run across the `n = 5` paired seeds (`42, 43, 44, 45, 46`) from [week8_pareto_raw.csv](file:///E:/final/Week8/outputs/metrics/week8_pareto_raw.csv), comparing `soft_dual_0.05` against `fedavg`, `fltrust_corr`, `candidate_a_ovr`, and `dual_w7_t0.1` within each of the 5 scenarios, with Holm-Bonferroni (`p_holm`) correction across the 4 comparisons per scenario.

Source output: [week8_stats.csv](file:///E:/final/Week8/outputs/metrics/week8_stats.csv).

## 2. Paired Comparison Results (`soft_dual_0.05` vs. Baselines)

| Scenario | Comparison (`vs`) | Mean Acc Diff (`soft_dual_0.05 - vs`) | Cohen's $d$ | Raw $p$ | Holm-Adjusted $p$ |
|---|---|---:|---:|---:|---:|
| `NONE` | `fedavg` | -0.1508 | -3.923 | 0.0625 | 0.2500 |
| `NONE` | `fltrust_corr` | -0.2029 | -2.849 | 0.0625 | 0.2500 |
| `NONE` | `candidate_a_ovr` | +0.0021 | +0.198 | 1.0000 | 1.0000 |
| `NONE` | `dual_w7_t0.1` | +0.0111 | +0.457 | 0.3125 | 0.6250 |
| `S2_BLINDING` | `fedavg` | -0.1443 | -3.579 | 0.0625 | 0.2500 |
| `S2_BLINDING` | `fltrust_corr` | -0.1714 | -2.819 | 0.0625 | 0.2500 |
| `S2_BLINDING` | `candidate_a_ovr` | -0.0052 | -0.220 | 0.6250 | 0.6250 |
| `S2_BLINDING` | `dual_w7_t0.1` | +0.0161 | +0.866 | 0.1875 | 0.3750 |
| `S3_TF_REPUTATION` | `fedavg` | -0.1333 | -2.042 | 0.0625 | 0.2500 |
| `S3_TF_REPUTATION` | `fltrust_corr` | -0.1726 | -2.306 | 0.0625 | 0.2500 |
| `S3_TF_REPUTATION` | `candidate_a_ovr` | +0.0065 | +0.275 | 0.8125 | 0.8125 |
| `S3_TF_REPUTATION` | `dual_w7_t0.1` | +0.0153 | +0.952 | 0.1875 | 0.3750 |
| `S6_COMBINED` | `fedavg` | -0.0145 | -0.135 | 1.0000 | 1.0000 |
| `S6_COMBINED` | `fltrust_corr` | -0.0539 | -0.417 | 0.3125 | 1.0000 |
| `S6_COMBINED` | `candidate_a_ovr` | 0.0000 | 0.000 | 1.0000 | 1.0000 |
| `S6_COMBINED` | `dual_w7_t0.1` | 0.0000 | 0.000 | 1.0000 | 1.0000 |
| `S7_POISONEDFL` | `fedavg` | -0.1661 | -3.943 | 0.0625 | 0.2500 |
| `S7_POISONEDFL` | `fltrust_corr` | -0.0822 | -0.930 | 0.1875 | 0.5625 |
| `S7_POISONEDFL` | `candidate_a_ovr` | +0.0226 | +0.573 | 0.3125 | 0.6250 |
| `S7_POISONEDFL` | `dual_w7_t0.1` | +0.0093 | +0.158 | 0.6250 | 0.6250 |

## 3. Statistical Power & Interpretation
1. **No comparison reaches `p_holm < 0.05`:** At `n = 5` paired seeds, the minimum possible two-sided Wilcoxon signed-rank p-value is $2 / 2^5 = 0.0625$. After Holm-Bonferroni correction across 4 comparisons, the smallest possible `p_holm` is `0.2500`.
2. **Consistent large negative accuracy gap vs. Softmax FL:** Across `NONE`, `S2_BLINDING`, `S3_TF_REPUTATION`, and `S7_POISONEDFL`, `soft_dual_0.05` trails `fedavg` by `-0.1333` to `-0.1661` (`d = -2.042` to `-3.943`) and `fltrust_corr` by `-0.0822` to `-0.2029` (`d = -0.930` to `-2.849`).
3. **Modest positive, non-significant accuracy gains vs. Week 7 OvR (`dual_w7_t0.1`):** `soft_dual_0.05` shows `+0.0093` to `+0.0161` accuracy improvement (`d = 0.158` to `0.952`, `p_holm = 0.375–0.625`) with substantially higher honest acceptance.

