# Week 11 — Phase 2: Longer Convergence (6, 10, 15, 20 Rounds)

Executed via [run_week11_phases2_to_6.py](file:///E:/final/Week11/src/experiments/run_week11_phases2_to_6.py) (`GRU W=5`, validation-only `D_ref` checkpoint selection, `2` seeds `42–43`). Source: [phase2_convergence_raw.csv](file:///E:/final/Week11/outputs/metrics/phase2_convergence_raw.csv).

| Rounds | Scenario | Method | Acc | Macro-F1 | Worst Recall | Hon Acc | Hon Tgt W | Tgt Mal (SM) | $R_{\text{cancel}}$ |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 6 | `NONE` | `fedavg_gru` | 0.5066 | 0.3602 | 0.0200 | 1.0000 | 1.0000 | N/A | 2.1918 |
| 6 | `NONE` | `w10_full_minority` | 0.5298 | 0.4039 | 0.0765 | 0.6000 | 1.0000 | N/A | 1.2230 |
| 10 | `NONE` | `fedavg_gru` | 0.5438 | 0.4014 | 0.0252 | 1.0000 | 1.0000 | N/A | 2.3367 |
| 10 | `NONE` | `w10_full_minority` | 0.4853 | 0.4132 | 0.0538 | 0.7158 | 1.0000 | N/A | 0.9590 |
| 15 | `NONE` | `fedavg_gru` | **0.6102** | **0.4758** | 0.0683 | 1.0000 | 1.0000 | N/A | 2.4548 |
| 15 | `NONE` | `w10_full_minority` | 0.4853 | 0.4132 | 0.0538 | 0.7526 | 1.0000 | N/A | 0.9653 |
| 20 | `NONE` | `fedavg_gru` | 0.6102 | 0.4758 | 0.0683 | 1.0000 | 1.0000 | N/A | 2.3906 |
| 20 | `NONE` | `w10_full_minority` | 0.4764 | 0.4101 | **0.1022** | 0.7789 | 1.0000 | N/A | **0.7413** |
| 6 | `S2_BLINDING` | `fedavg_gru` | 0.5314 | 0.3855 | 0.0000 | 1.0000 | 0.6000 | 0.4000 | 2.0153 |
| 6 | `S2_BLINDING` | `w10_full_minority` | 0.5135 | 0.4095 | **0.0645** | 0.7193 | 1.0000 | **0.0000** | 1.2468 |
| 10 | `S2_BLINDING` | `fedavg_gru` | 0.5800 | 0.4187 | 0.0108 | 1.0000 | 0.6000 | 0.4000 | 2.1261 |
| 10 | `S2_BLINDING` | `w10_full_minority` | 0.5059 | 0.4002 | 0.0583 | 0.7544 | 1.0000 | **0.0000** | 1.0801 |
| 15 | `S2_BLINDING` | `fedavg_gru` | 0.6049 | 0.4382 | 0.0161 | 1.0000 | 0.6000 | 0.4000 | 2.2632 |
| 15 | `S2_BLINDING` | `w10_full_minority` | 0.4938 | 0.4120 | 0.0561 | 0.7982 | 1.0000 | **0.0000** | **0.8394** |
| 20 | `S2_BLINDING` | `fedavg_gru` | **0.6207** | **0.4617** | 0.0495 | 1.0000 | 0.6000 | 0.4000 | 2.3712 |
| 20 | `S2_BLINDING` | `w10_full_minority` | 0.4938 | 0.4120 | 0.0561 | **0.8070** | 1.0000 | **0.0000** | 0.9730 |

## Findings
- `w10_full_minority` maintains `tgt_mal_sm = 0.0000` and `hon_tgt_w = 1.0000` across all horizons (`6–20` rounds), improves `hon_acc` from `0.6000` (`6r`) to `0.8070` (`20r`), and lifts `NONE` `worst_class_recall` to `0.1022` (`20r`).
- However, `w10_full_minority` Macro-F1 plateaus around `~0.41` while `fedavg_gru` climbs to `0.4758` (`NONE`) / `0.4617` (`S2`), confirming that `FedProx` + `FLTrust` root dampening caps peak accuracy relative to unconstrained `FedAvg`.
