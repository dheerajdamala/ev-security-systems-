# Week 11 — Phase 5: Scalability & Computational Overhead

Executed via [run_week11_phases2_to_6.py](file:///E:/final/Week11/src/experiments/run_week11_phases2_to_6.py) (`6` rounds, `GRU W=5`, `S2_BLINDING`, seed `42`). Source: [phase5_scalability.csv](file:///E:/final/Week11/outputs/metrics/phase5_scalability.csv).

| $K$ Clients | Method | Total Time (s) | Client Time (s) | Agg Time (s) | Trust Time (s) | Comm/Round (bytes) | Model Bytes | Ckpt Bytes | Peak RSS (MB) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | `fedavg_gru` | 17.83 | 17.17 | 0.18 | 0.06 | 3,042,840 | 304,284 | 319,661 | 2.80 |
| 5 | `fedprox_gru` | 20.29 | 19.50 | 0.19 | 0.06 | 3,042,840 | 304,284 | 319,713 | 2.68 |
| 5 | `w10_full_minority` | 36.26 | 17.47 | 18.19 | **15.46** | 3,042,840 | 304,284 | 320,089 | 2.88 |
| 10 | `fedavg_gru` | 17.00 | 16.24 | 0.25 | 0.08 | 6,085,680 | 304,284 | 319,713 | 2.76 |
| 10 | `fedprox_gru` | 18.54 | 17.91 | 0.18 | 0.06 | 6,085,680 | 304,284 | 319,765 | 2.64 |
| 10 | `w10_full_minority` | 45.91 | 15.26 | 29.94 | **27.78** | 6,085,680 | 304,284 | 320,141 | 2.93 |
| 15 | `fedavg_gru` | 21.48 | 20.69 | 0.26 | 0.08 | 9,128,520 | 304,284 | 319,713 | 2.79 |
| 15 | `fedprox_gru` | 24.01 | 23.25 | 0.26 | 0.09 | 9,128,520 | 304,284 | 319,765 | 2.79 |
| 15 | `w10_full_minority` | **77.78** | 20.93 | 56.38 | **53.65** | 9,128,520 | 304,284 | 320,141 | 2.98 |

## Findings
- **Lightweight footprint:** Model size is `304 KB`, checkpoints are `320 KB`, peak traced Python RAM is `< 3 MB`, and communication scales linearly (`3.04 -> 6.09 -> 9.13 MB/round`).
- **Server trust bottleneck:** `trust_time_s` scales linearly with $K$ (`15.46s -> 27.78s -> 53.65s`), reaching **69% of total runtime** at $K=15$ (`53.65s / 77.78s`) because `eval_ovr_evidence` performs $K \times 19$ separate GRU backbone+head forward passes per round (fixable by caching `z` once per round).
