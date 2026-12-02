# Week 10 — Phase 9: Controlled Ablation Studies

All 9 ablations were executed for 3 matched seeds (`42–44`) under `S2_BLINDING` (`10` rounds, `GRU`), starting from `w10_full_minority` (`acc=0.5331, f1=0.4179, wr=0.0633, hon_acc=0.7661, hon_tgt_w=1.0000, tgt_mal_sm=0.0000, r_cancel=1.0838`).
Source: [week10_ablations.csv](file:///E:/final/Week10/outputs/metrics/week10_ablations.csv).

| Ablation | Acc | Macro-F1 | Worst Recall | Hon Acc | Hon Tgt W | Tgt Mal (SM) | $R_{\text{cancel}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A_disable_adaptive_trust` | 0.5464 | 0.4237 | 0.0000 | 1.0000 | 0.5485 | **0.4515** | 1.0509 |
| `B_binary_w9_trust` | 0.5264 | 0.4076 | 0.0143 | **0.0585** | **0.0000** | 0.0000 | 1.0296 |
| `C_no_neg_evidence` | 0.4974 | 0.4044 | 0.0000 | 1.0000 | 0.7736 | **0.2264** | 1.0925 |
| `D_no_pos_evidence` | 0.5310 | 0.4346 | 0.0693 | 0.8070 | 0.6667 | 0.0000 | 1.1109 |
| `E_disable_fedprox` | 0.5587 | 0.4600 | 0.0626 | 0.6491 | 0.6667 | 0.0000 | **1.7401** |
| `F_disable_cb_loss` | 0.5378 | 0.4017 | 0.0209 | 0.7310 | 0.3333 | 0.0000 | 0.9319 |
| `G_disable_sender_sup` | 0.5519 | 0.4298 | 0.0668 | 0.7427 | 0.3333 | 0.0000 | 0.9792 |
| `H_W1_single_frame` | **0.3251** | **0.1757** | 0.0000 | 0.6199 | 0.6667 | 0.0000 | 1.2672 |
| `J_fedavg_backbone` | 0.4827 | 0.4004 | 0.0430 | 0.7836 | 1.0000 | 0.0000 | **2.3265** |

## Component Attribution
1. **Adaptive Trust (`A`, `B`, `C`):** Removing adaptive trust (`A`) leaks `0.4515`; reverting to Week 9 binary gating (`B`) collapses `hon_acc` to `0.0585` and freezes `hon_tgt_w=0.0000`; removing negative evidence (`C`) leaks `0.2264`.
2. **FedProx (`E`) & FLTrust Backbone (`J`):** Removing `FedProx` (`E`) raises `r_cancel` from `1.0838` to `1.7401`; replacing `FLTrust` backbone with `FedAvg` (`J`) raises `r_cancel` to `2.3265` and drops accuracy to `0.4827`.
3. **Minority-Aware Components (`F`, `G`):** Disabling CB loss (`F`) drops `worst_class_recall` from `0.0633` to `0.0209`; disabling either CB loss or sender support drops `hon_tgt_w` from `1.0000` to `0.3333`.
4. **Temporal `W=5` (`H`):** Dropping to `W=1` collapses accuracy (`0.3251`), `Macro-F1` (`0.1757`), and `worst_class_recall` (`0.0000`).
