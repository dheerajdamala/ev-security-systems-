# Week 10 — Phase 8: Security, Utility & Optimization Evaluation

## 1. 10-Seed Confirmatory Results (`S2_BLINDING` & `S7_POISONEDFL`, `GRU W=5`, `10` Rounds)
Source: [week10_confirmatory_10seed.csv](file:///E:/final/Week10/outputs/metrics/week10_confirmatory_10seed.csv).

| Scenario | Method | Acc (±95% CI) | Macro-F1 | Worst Recall | Hon Acc | Hon Tgt W | Tgt Mal (SM) | $R_{\text{cancel}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `S2_BLINDING` | `fedavg_gru` | 0.5617 (±0.0158) | 0.4040 | 0.0022 | 1.0000 | 0.6000 | 0.4000 | 2.1538 |
| `S2_BLINDING` | `fltrust_gru` | 0.5573 (±0.0143) | 0.4227 | 0.0000 | 1.0000 | 0.6000 | 0.2992 | 1.8921 |
| `S2_BLINDING` | `w9_tri_fltrust` | 0.5438 (±0.0178) | 0.4086 | 0.0116 | 0.0368 | 0.0000 | 0.0000 | 1.8425 |
| `S2_BLINDING` | `w10_full_minority` | 0.5273 (±0.0260) | 0.4217 | **0.0597** | **0.7246** | **0.8000** | **0.0000** | **1.0233** |
| `S7_POISONEDFL` | `fedavg_gru` | 0.1747 (±0.0215) | 0.0442 | 0.0000 | 1.0000 | 0.6000 | 0.4000 | 1.8796 |
| `S7_POISONEDFL` | `fltrust_gru` | 0.5444 (±0.0251) | 0.4136 | 0.0140 | 1.0000 | 0.6000 | **0.0000** | 1.3088 |
| `S7_POISONEDFL` | `w9_tri_fltrust` | 0.5410 (±0.0221) | 0.4179 | 0.0065 | 0.0228 | 0.1000 | **0.0000** | 1.4028 |
| `S7_POISONEDFL` | `w10_full_minority` | **0.5630** (±0.0283) | **0.4388** | **0.0245** | **0.6684** | **0.6000** | 0.1000 | **0.8136** |

## 2. Exploratory 3-Seed Results Across All 5 Scenarios
Source: [week10_main_summary_3seed.csv](file:///E:/final/Week10/outputs/metrics/week10_main_summary_3seed.csv).
- **`NONE`:** `w10_adaptive_trust` reached `acc=0.5661, Macro-F1=0.4589, worst_recall=0.1196`; `w10_full_minority` reached `0.5392 / 0.4206 / 0.0512` with `hon_acc=0.7193, hon_tgt_w=1.0000, r_cancel=0.9179` (`mal_acc` and `tgt_mal` reported as `N/A` since no malicious clients exist).
- **`S3_TF_REPUTATION`:** `w10_full_minority` reached `acc=0.5517, Macro-F1=0.4273, worst_recall=0.0516, hon_acc=0.7193, hon_tgt_w=1.0000, tgt_mal_ovr=0.0000, tgt_mal_sm=0.0000`.
- **`S6_COMBINED` (20% `D_ref` label noise):** `w10_full_minority` held `acc=0.5063, Macro-F1=0.3997, worst_recall=0.0167, hon_acc=0.4503, hon_tgt_w=0.3333, tgt_mal_sm=0.0000` (vs `w9_tri_fltrust` `hon_acc=0.0000, hon_tgt_w=0.0000`, and `fltrust_gru` `tgt_mal_sm=0.6246`).

## 3. Pareto Frontier ([week10_security_utility_pareto.png](file:///E:/final/Week10/outputs/plots/week10_security_utility_pareto.png))
`w10_full_minority` is the only evaluated method that jointly achieves nonzero worst-class recall (`0.0245–0.0597`), high honest acceptance (`0.6684–0.7246`), strong active target-head weight (`0.60–0.80`), low cancellation (`0.81–1.02`), and `0.0000` target-head leakage on `S2`/`S3`/`S6` (with one tail seed on `S7` yielding `0.1000` mean across 10 seeds).
