# Week 11 — Phase 3: Non-IID Generalization

Executed via [run_week11_phases2_to_6.py](file:///E:/final/Week11/src/experiments/run_week11_phases2_to_6.py) (`w10_full_minority`, `10` rounds, `S2_BLINDING`, `2` seeds `42–43`, sender-disjoint `Dirichlet(alpha)` partitions). Source: [phase3_noniid_gen_raw.csv](file:///E:/final/Week11/outputs/metrics/phase3_noniid_gen_raw.csv).

| Condition | Acc | Macro-F1 | Worst Recall | Hon Acc | Hon Tgt W | Tgt Mal (SM) | $R_{\text{cancel}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dirichlet=0.2_K5` | 0.4934 | 0.3969 | 0.0051 | 0.4123 | 1.0000 | 0.0000 | 1.0225 |
| `dirichlet=0.5_K5` | 0.5319 | 0.3632 | 0.0056 | 0.5175 | 1.0000 | 0.0000 | 1.1881 |
| `part=0.25_K8_dir0.5` | 0.1776 | 0.2004 | 0.0000 | 0.5263 | 0.0000 | 0.0000 | 0.6901 |
| `part=0.5_K8_dir0.5` | 0.3593 | 0.3273 | 0.0000 | 0.5439 | 0.0000 | 0.0000 | 0.9611 |
| `part=0.75_K8_dir0.5` | 0.2509 | 0.2680 | 0.0000 | 0.5395 | 0.5000 | 0.0000 | 1.1285 |
| `part=1.0_K8_dir0.5` | 0.3217 | 0.2577 | 0.0000 | 0.5053 | 0.6375 | **0.3625** | 1.2561 |

## Findings (Negative / Generalization Boundary)
1. At `K=5`, `w10_full_minority` generalizes well to severe Dirichlet skew (`alpha=0.2, 0.5`): `acc = 0.4934–0.5319`, `hon_tgt_w = 1.0000`, `tgt_mal_sm = 0.0000`, though `hon_acc` drops from `~0.75` to `0.41–0.52` and `worst_recall` drops to `~0.005`.
2. At `K=8` + `dirichlet=0.5` + partial participation (`0.25–1.00`), splitting `62` train senders across `8` skewed clients starves per-client sender support, degrading accuracy (`0.1776–0.3593`), collapsing `worst_recall` to `0.0000`, and allowing `0.3625` leakage at `part=1.0`.
