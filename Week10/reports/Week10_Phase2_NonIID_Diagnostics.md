# Week 10 — Phase 2: Non-IID Optimization & Per-Layer Cancellation Diagnostics

Executed via [phase2_noniid_diagnostics.py](file:///E:/final/Week10/src/evaluation/phase2_noniid_diagnostics.py) on `real_veremi_15k` (`W=5`, `GRU` `hidden_dim=128`, `10` rounds, `NONE` scenario, seed `42`).

## 1. Client Heterogeneity ([phase2_client_stats.csv](file:///E:/final/Week10/outputs/diagnostics/phase2_client_stats.csv))

| Client | Windows | Unique Senders | Classes Present | Normal (`0`) Fraction |
|---:|---:|---:|---:|---:|
| 0 | 1,997 | 28 | 15 / 20 | 0.4672 |
| 1 | 657 | 18 | 20 / 20 | 0.4764 |
| 2 | 1,367 | 33 | 20 / 20 | 0.4009 |
| 3 | 3,307 | 34 | 20 / 20 | 0.4106 |
| 4 | 1,416 | 22 | 20 / 20 | 0.0763 |

Client sample volume varies by `5.03x` (`657` vs `3,307`), Client 0 is missing 5 classes, and Client 4 is 92.4% attack traffic.

## 2. Per-Layer Cancellation ([phase2_layer_cancellation.csv](file:///E:/final/Week10/outputs/diagnostics/phase2_layer_cancellation.csv))

| Layer Group | Mean Client Norm | Aggregated Norm | $R_{\text{cancel}}$ | Mean Pairwise Cosine |
|---|---:|---:|---:|---:|
| `gru_proj` | 3.8364 | 1.9855 | **2.0408** | **0.0585** |
| `gru_recurrent` | 6.8308 | 3.4758 | **2.0281** | **0.0504** |
| `ovr_heads` | 2.4449 | 1.6483 | 1.5122 | 0.2998 |
| `softmax_head` | 2.1868 | 1.4836 | 1.4738 | 0.3164 |

**Key finding:** Update cancellation is concentrated in the **GRU projection (`2.0408`) and GRU recurrent (`2.0281`) layers**, where client updates are nearly orthogonal (`pairwise_cos ~ 0.05`), whereas classification heads (`softmax_head`, `ovr_heads`) remain aligned (`cos ~ 0.30–0.32`).

## 3. Round-by-Round Convergence ([phase2_round_diagnostics.csv](file:///E:/final/Week10/outputs/diagnostics/phase2_round_diagnostics.csv))

| Round | Val Loss | Val Acc | Val Macro-F1 | Val Worst Recall | Nonzero Classes |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.8363 | 0.3777 | 0.0654 | 0.0000 | 6 |
| 3 | 2.3293 | 0.3323 | 0.2382 | 0.0000 | 14 |
| 6 | 1.2441 | 0.6349 | 0.5348 | 0.0000 | 18 |
| 7 | 1.1729 | 0.6704 | 0.5774 | **0.0400** | **19** |
| 10 | **1.0565** | **0.7216** | **0.6203** | **0.1064** | **19** |

**Key finding:** Week 9 stopped at Round 6 (`worst_recall=0.0000`, `18/19` classes); GRU crosses the minority-class threshold at Round 7 (`0.0400`) and reaches `val_acc=0.7216, val_macro_f1=0.6203, val_worst_recall=0.1064` at Round 10.
