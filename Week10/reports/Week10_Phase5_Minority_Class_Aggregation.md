# Week 10 — Phase 5: Minority-Class-Aware Aggregation

Executed via [run_phase3_to_5_screening.py](file:///E:/final/Week10/src/experiments/run_phase3_to_5_screening.py) (`GRU`, `W=5`, `10` rounds, `FedProx mu=0.01`, `fltrust` backbone, `adaptive_3state` trust, `3` seeds `42–44`).
Source: [phase5_minority_summary.csv](file:///E:/final/Week10/outputs/metrics/phase5_minority_summary.csv).

## Results (3-Seed Mean)

| Scenario | Method | Acc | Macro-F1 | Worst Recall | Hon Acc | Hon Tgt W | Tgt Mal (SM) | $R_{\text{cancel}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `NONE` | `w10_adaptive_base` | 0.5595 | 0.4284 | 0.0240 | 0.7123 | 1.0000 | N/A | 1.0212 |
| `NONE` | `w10_cb_loss` | **0.5651** | **0.4437** | 0.0423 | **0.7228** | 1.0000 | N/A | 0.9189 |
| `NONE` | `w10_sender_sup` | 0.5418 | 0.4079 | 0.0278 | 0.7018 | 1.0000 | N/A | 0.9729 |
| `NONE` | `w10_full_minority` | 0.5392 | 0.4206 | **0.0512** | 0.7193 | 1.0000 | N/A | **0.9179** |
| `S2_BLINDING` | `w10_adaptive_base` | 0.5197 | 0.3779 | 0.0180 | 0.7251 | 0.6667 | 0.3333 | 0.8441 |
| `S2_BLINDING` | `w10_cb_loss` | **0.5519** | **0.4298** | **0.0668** | 0.7427 | 0.3333 | **0.0000** | 0.9792 |
| `S2_BLINDING` | `w10_sender_sup` | 0.5378 | 0.4017 | 0.0209 | 0.7310 | 0.3333 | **0.0000** | 0.9319 |
| `S2_BLINDING` | `w10_full_minority` | 0.5331 | 0.4179 | 0.0633 | **0.7661** | **1.0000** | **0.0000** | 1.0838 |

## Findings
1. **Honest Acceptance Recovery:** `adaptive_3state` lifts `hon_acc` from Week 9's `0.0175–0.0526` to **`0.7018–0.7661`** across both `NONE` and `S2_BLINDING`.
2. **True Selective Filtering (`w10_full_minority`):** Under `S2_BLINDING`, `w10_full_minority` achieves **`hon_tgt_w = 1.0000`** and **`tgt_mal_sm = 0.0000`** (eliminating target-head leakage without freezing the target head!).
3. **Minority-Class Recall & Cancellation:** Class-balanced CE + sender-level effective support (`m_cap=10`) lifts `worst_class_recall` to **`0.0512` (`NONE`)** and **`0.0633–0.0668` (`S2_BLINDING`)**, while reducing `r_cancel` from `2.34` (`fedavg_gru`) to **`0.92–1.08`**.
