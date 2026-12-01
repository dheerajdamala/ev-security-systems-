# Week 8 — Phase 4: FedAvg Failure Diagnosis

**Source:** `E:\final\Week8\outputs\diagnostics\phase4_fedavg_diagnostics.csv` (`15` rounds, `K=10` RSUs, Dirichlet $\alpha = 0.5$, `MLP_32_ovr_balanced`).

| Round | Overall Acc | Macro-F1 | Worst-Class Recall | Mean Client $\|\Delta_i^\phi\|_2$ | Aggregated $\|\bar{\Delta}^\phi\|_2$ | Mean Client Head Norm |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `0.3667` | `0.0268` | `0.0000` | `1.7137` | `1.3890` | `1.2770` |
| `5` | `0.3670` | `0.0278` | `0.0000` | `1.2797` | `0.6081` | `1.0355` |
| `8` | `0.3573` | `0.0488` | `0.0000` | `1.2094` | `0.5102` | `1.0679` |
| `12` | `0.3487` | `0.0501` | `0.0000` | `1.1253` | `0.3972` | `1.0803` |
| `15` | `0.3523` | `0.0670` | `0.0000` | `1.1041` | `0.3640` | `1.0894` |

## Diagnosis
1. **Majority-Class Collapse in Rounds 1–6:** `0.3667` is literally the class-`0` prior (`1,100 / 3,000 = 0.3667`). For the first 6 rounds, `FedAvg` predicts almost exclusively class `0` (`Macro-F1 = 0.0268`).
2. **Non-IID Client Direction Cancellation:** By Round 15, `mean_client_phi_norm = 1.1041` while `agg_phi_norm = 0.3640` — a **$3.03\times$ norm cancellation** due to Dirichlet non-IID disagreement across RSUs, slowing convergence to `Macro-F1 = 0.0670` by Round 15 (`worst_rec = 0.0000`).

