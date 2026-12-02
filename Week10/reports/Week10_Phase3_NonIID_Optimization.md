# Week 10 — Phase 3: Non-IID Optimization Baselines

Executed via [run_phase3_to_5_screening.py](file:///E:/final/Week10/src/experiments/run_phase3_to_5_screening.py) (`GRU`, `W=5`, `hidden_dim=128`, `10` rounds, `local_epochs=2`, `3` matched seeds `42–44`).
Source: [phase3_noniid_summary.csv](file:///E:/final/Week10/outputs/metrics/phase3_noniid_summary.csv).

## Results (3-Seed Mean)

| Scenario | Method | Acc | Macro-F1 | Worst Recall | Hon Acc | Hon Tgt W | Tgt Mal (SM) | $R_{\text{cancel}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `NONE` | `fedavg_gru` | 0.5388 | 0.4013 | 0.0067 | 1.0000 | 1.0000 | N/A | 2.3441 |
| `NONE` | `fedprox_mu0.001` | 0.5328 | 0.3953 | 0.0072 | 1.0000 | 1.0000 | N/A | 2.3569 |
| `NONE` | `fedprox_mu0.01` | 0.5248 | 0.3866 | 0.0174 | 1.0000 | 1.0000 | N/A | 2.3420 |
| `NONE` | `fedprox_mu0.05` | 0.4679 | 0.3224 | 0.0072 | 1.0000 | 1.0000 | N/A | 2.2202 |
| `NONE` | `scaffold_gru` | 0.3739 | 0.0272 | 0.0000 | 1.0000 | 1.0000 | N/A | 1.0220 |
| `NONE` | `w9_tri_fltrust` | 0.5516 | 0.4096 | 0.0177 | 0.0526 | 0.3333 | N/A | 1.8058 |
| `NONE` | `w9_tri_state` | 0.5679 | 0.4226 | 0.0411 | 0.0526 | 0.0000 | N/A | 1.9817 |
| `S2_BLINDING` | `fedavg_gru` | 0.5607 | 0.4042 | 0.0072 | 1.0000 | 0.6000 | 0.4000 | 2.1226 |
| `S2_BLINDING` | `fedprox_mu0.001` | 0.5613 | 0.4013 | 0.0000 | 1.0000 | 0.6000 | 0.4000 | 2.1536 |
| `S2_BLINDING` | `fedprox_mu0.01` | 0.5459 | 0.4055 | 0.0000 | 1.0000 | 0.6000 | 0.4000 | 2.0916 |
| `S2_BLINDING` | `fedprox_mu0.05` | 0.4852 | 0.3187 | 0.0000 | 1.0000 | 0.6000 | 0.4000 | 2.1087 |
| `S2_BLINDING` | `scaffold_gru` | 0.3739 | 0.0272 | 0.0000 | 1.0000 | 0.6000 | 0.4000 | 1.0224 |
| `S2_BLINDING` | `w9_tri_fltrust` | 0.5475 | 0.4139 | 0.0205 | 0.0175 | 0.0000 | 0.0000 | 1.7677 |
| `S2_BLINDING` | `w9_tri_state` | 0.5818 | 0.4317 | 0.0323 | 0.0409 | 0.0000 | 0.0000 | 1.9833 |

## Findings
1. **FedProx ($\mu=0.01$):** Preserves convergence (`0.5248 / 0.5459`) while improving `worst_class_recall` on `NONE` (`0.0174` vs `0.0067` for `fedavg_gru`); $\mu=0.05$ over-regularizes (`0.4679`).
2. **SCAFFOLD (Negative Result):** Plain SGD (`lr=0.05`) with control variates collapses to the majority class-0 prior (`0.3739`, `Macro-F1=0.0272`) within 10 rounds on imbalanced 20-class GRU trajectories.
3. **Week 9 Head-Freeze Confirmed:** `w9_tri_state` and `w9_tri_fltrust` achieved `tgt_mal_sm = 0.0000` under `S2_BLINDING` only by freezing the target head (`hon_tgt_w = 0.0000`, `hon_acc = 0.0175–0.0409`).
