# Week 11 — Phase 8: Controlled Ablations

Executed via [run_week11_phases7_and_8.py](file:///E:/final/Week11/src/experiments/run_week11_phases7_and_8.py) (`S2_BLINDING`, `10` rounds, `val_select=True`, `3` seeds `42–44`). Source: [phase8_ablations.csv](file:///E:/final/Week11/outputs/metrics/phase8_ablations.csv).

| Ablation | Acc | Macro-F1 | Worst Recall | Hon Acc | Hon Tgt W | Tgt Mal (SM) | $R_{\text{cancel}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `no_adaptive_trust` | 0.5843 | 0.4593 | 0.0000 | 1.0000 | 0.5485 | **0.4515** | 1.0509 |
| `no_cb_loss` | 0.5274 | 0.4095 | 0.0215 | 0.7310 | 0.3333 | 0.0000 | 0.9319 |
| `no_fedprox` | 0.5587 | 0.4600 | 0.0626 | 0.6491 | 0.6667 | 0.0000 | **1.7401** |
| `no_fltrust_bb` | 0.4827 | 0.4004 | 0.0430 | 0.7836 | 1.0000 | 0.0000 | **2.3265** |
| `no_sender_support` | 0.5636 | 0.4561 | 0.0740 | 0.7427 | 0.3333 | 0.0000 | 0.9792 |
| `part_0.5` | 0.4978 | 0.4097 | 0.0177 | 0.5965 | 1.0000 | 0.0000 | 0.8565 |

- Removing adaptive trust leaks `0.4515` and drops `worst_recall` to `0.0000`.
- Removing `FedProx` (`1.7401`) or `FLTrust` backbone (`2.3265`) restores high update cancellation.
- Removing `CB loss` cuts `worst_recall` from `~0.06` to `0.0215`; `part_0.5` at `K=5` preserves `0.0000` leakage and `1.0000` `hon_tgt_w`.
