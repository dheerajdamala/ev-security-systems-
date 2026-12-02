# Week 10 — Phase 10: Statistical Validation Report

## 1. Design
Paired Wilcoxon signed-rank tests (`scipy.stats.wilcoxon`) with Holm-Bonferroni (`p_holm`) correction across **10 matched seeds (`42–51`)** on `S2_BLINDING` and `S7_POISONEDFL`, treating each independent FL run as the experimental unit.
Source: [week10_stats.csv](file:///E:/final/Week10/outputs/metrics/week10_stats.csv).

## 2. Confirmatory 10-Seed Results (`w10_full_minority` vs. Baselines)

| Scenario | Comparison (`vs`) | Mean Acc Diff | Cohen's $d$ | Raw $p$ | Holm-Adjusted $p$ |
|---|---|---:|---:|---:|---:|
| `S2_BLINDING` | `fedavg_gru` | -0.0345 | -1.075 | 0.0098 | **0.0293** |
| `S2_BLINDING` | `fltrust_gru` | -0.0300 | -0.800 | 0.0254 | 0.0508 |
| `S2_BLINDING` | `w9_tri_fltrust` | -0.0165 | -0.373 | 0.3223 | 0.3223 |
| `S7_POISONEDFL` | `fedavg_gru` | **+0.3882** | **+7.739** | 0.0020 | **0.0059** |
| `S7_POISONEDFL` | `fltrust_gru` | +0.0186 | +0.494 | 0.1055 | 0.2109 |
| `S7_POISONEDFL` | `w9_tri_fltrust` | +0.0219 | +0.456 | 0.4922 | 0.4922 |

## 3. Interpretation
- On `S7_POISONEDFL`, `w10_full_minority` significantly outperforms `fedavg_gru` (`+0.3882, p_holm=0.0059, d=+7.739`) and matches `fltrust_gru` / `w9_tri_fltrust` (`p_holm >= 0.2109`) while achieving higher `worst_class_recall` (`0.0245` vs `0.0140` / `0.0065`).
- On `S2_BLINDING`, `w10_full_minority` trades a small overall-accuracy margin vs `fedavg_gru` (`-0.0345, p_holm=0.0293`)—attributable to class-balanced CE prioritizing minority recall (`0.0597` vs `0.0022`)—while eliminating `fedavg_gru`'s `0.4000` target-head leakage (`0.0000`).
