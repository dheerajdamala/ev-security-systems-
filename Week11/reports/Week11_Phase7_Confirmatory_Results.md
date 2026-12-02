# Week 11 — Phase 7: Confirmatory Results (10 Matched Seeds)

Executed via [run_week11_phases7_and_8.py](file:///E:/final/Week11/src/experiments/run_week11_phases7_and_8.py) (`GRU W=5`, `10` rounds, seeds `42–51`).
Sources: [phase7_confirmatory_summary.csv](file:///E:/final/Week11/outputs/metrics/phase7_confirmatory_summary.csv), [phase7_stats.csv](file:///E:/final/Week11/outputs/metrics/phase7_stats.csv).

## 1. 10-Seed Summary

| Scenario | Method | Acc (±95% CI) | Macro-F1 | Worst Recall | Hon Acc | Hon Tgt W | Tgt Mal (SM) | $R_{\text{cancel}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `S2_BLINDING` | `fedavg_gru` | 0.5617 (±0.0158) | 0.4040 | 0.0022 | 1.0000 | 0.6000 | 0.4000 | 2.1538 |
| `S2_BLINDING` | `fedprox_gru` | 0.5508 (±0.0124) | 0.4106 | 0.0000 | 1.0000 | 0.6000 | 0.4000 | 2.0885 |
| `S2_BLINDING` | `w9_tri_fltrust` | 0.5438 (±0.0178) | 0.4086 | 0.0116 | 0.0368 | 0.0000 | 0.0000 | 1.8425 |
| `S2_BLINDING` | `w10_full_minority` | 0.5273 (±0.0260) | **0.4217** | **0.0597** | **0.7246** | **0.8000** | **0.0000** | **1.0233** |
| `S2_BLINDING` | `w11_valsel_best` | 0.5121 (±0.0232) | 0.4154 | 0.0554 | **0.7246** | **0.8000** | **0.0000** | **1.0233** |
| `S7_POISONEDFL` | `fedavg_gru` | 0.1747 (±0.0215) | 0.0442 | 0.0000 | 1.0000 | 0.6000 | 0.4000 | 1.8796 |
| `S7_POISONEDFL` | `fedprox_gru` | 0.1966 (±0.0415) | 0.0455 | 0.0000 | 1.0000 | 0.6000 | 0.4000 | 1.9584 |
| `S7_POISONEDFL` | `w9_tri_fltrust` | 0.5410 (±0.0221) | 0.4179 | 0.0065 | 0.0228 | 0.1000 | **0.0000** | 1.4028 |
| `S7_POISONEDFL` | `w10_full_minority` | **0.5630** (±0.0283) | **0.4388** | 0.0245 | **0.6684** | **0.6000** | 0.1000 | **0.8136** |
| `S7_POISONEDFL` | `w11_valsel_best` | 0.5436 (±0.0268) | 0.4258 | **0.0295** | **0.6684** | **0.6000** | 0.1000 | **0.8136** |

## 2. Paired Wilcoxon + Holm-Bonferroni (`w11_valsel_best` vs. Baselines)
- **`S2_BLINDING`:** vs `fedavg_gru` (`-0.0496, d=-1.263, p_holm=0.0234`), vs `fedprox_gru` (`-0.0387, d=-0.963, p_holm=0.0410`), vs `w9_tri_fltrust` (`-0.0316, p_holm=0.0977`), vs `w10_full_minority` (`-0.0151, p_holm=0.3750`).
- **`S7_POISONEDFL`:** vs `fedavg_gru` (`+0.3688, d=+8.042, p_holm=0.0078`), vs `fedprox_gru` (`+0.3470, d=+5.490, p_holm=0.0078`), vs `w9_tri_fltrust` (`+0.0025, p_holm=0.9219`), vs `w10_full_minority` (`-0.0194, p_holm=0.6016`).
