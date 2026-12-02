# Week 9 — Phase 6: Baseline & Hybrid FL Experiments

## 1. Matched Experimental Conditions
All models were evaluated on the identical causal `W=5` sender-disjoint `real_veremi_15k` temporal split (`8,744` train / `2,931` D_ref / `2,899` test windows; `log_clip=True`, `hidden_dim=128`) via [run_week9_suite.py](file:///E:/final/Week9/src/experiments/run_week9_suite.py).

## 2. Centralized W=5 Upper Bounds (15 Epochs, Seed 42)
Source: [week9_centralized_baselines.csv](file:///E:/final/Week9/outputs/metrics/week9_centralized_baselines.csv)

| Model | Arch | $\lambda_{\text{OvR}}$ | Class-Weighted | Acc | Macro-F1 | Weighted-F1 | Worst-Class Recall | Nonzero Attack Classes | Train Time (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `cent_mlp_sm_only` | `mlp` | 0.0 | False | 0.5419 | 0.4269 | 0.5562 | 0.1753 | 19/19 | 6.77 |
| `cent_mlp_hybrid` | `mlp` | 0.5 | False | 0.5523 | 0.4239 | 0.5625 | 0.1882 | 19/19 | 16.66 |
| `cent_mlp_hybrid_cw` | `mlp` | 0.5 | True | 0.5409 | 0.4122 | 0.5463 | 0.1735 | 19/19 | 17.38 |
| `cent_cnn_hybrid` | `cnn` | 0.5 | False | 0.5136 | 0.3440 | 0.5201 | 0.0860 | 19/19 | 26.87 |
| `cent_gru_hybrid` | `gru` | 0.5 | False | **0.6564** | **0.5203** | **0.6604** | **0.2473** | **19/19** | 30.82 |

## 3. Federated Baselines vs. Hybrid Variants (5-Seed Mean, 6 Rounds, `mlp`)
Source: [week9_fl_summary_5seed.csv](file:///E:/final/Week9/outputs/metrics/week9_fl_summary_5seed.csv) (`200` main 5-seed runs + `60` extra 10-seed runs).

| Scenario | Method | Acc (95% CI) | Macro-F1 | Worst Recall | Hon Acc | Mal Acc | Tgt Mal W (OvR / SM) | Cancel Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `NONE` | `fedavg_full` | 0.4722 (±0.0205) | 0.3418 | 0.0000 | 1.0000 | 0.0000 | 0.0000 / 0.0000 | 2.4514 |
| `NONE` | `fedavg_sm_only` | 0.4724 (±0.0278) | 0.3401 | 0.0060 | 1.0000 | 0.0000 | 0.0000 / 0.0000 | 2.4565 |
| `NONE` | `fltrust_temporal` | 0.4890 (±0.0418) | 0.3552 | 0.0044 | 0.9200 | 0.0000 | 0.0000 / 0.0000 | 1.7602 |
| `NONE` | `hybrid_ungated` | 0.4893 (±0.0197) | 0.3476 | 0.0020 | 1.0000 | 0.0000 | 0.0000 / 0.0000 | 2.0410 |
| `NONE` | `hybrid_hard_w7` | 0.4900 (±0.0235) | 0.3091 | 0.0000 | 0.0232 | 0.0000 | 0.0000 / 0.0000 | 1.9237 |
| `NONE` | `hybrid_soft_w8` | 0.4869 (±0.0144) | 0.3496 | 0.0067 | 0.0316 | 0.0000 | 0.0000 / 0.0000 | 2.0245 |
| `NONE` | `hybrid_tri_state` | 0.4698 (±0.0346) | 0.3052 | 0.0000 | 0.1011 | 0.0000 | 0.0000 / 0.0000 | 1.9603 |
| `NONE` | `hybrid_tri_fltrust` | 0.4588 (±0.0254) | 0.2895 | 0.0000 | 0.1179 | 0.0000 | 0.0000 / 0.0000 | 1.7954 |
| `S2_BLINDING` | `fedavg_full` | 0.4811 (±0.0229) | 0.3278 | 0.0000 | 1.0000 | 1.0000 | 0.4000 / 0.4000 | 2.0742 |
| `S2_BLINDING` | `fltrust_temporal` | 0.4902 (±0.0292) | 0.3536 | 0.0000 | 1.0000 | 1.0000 | 0.2750 / 0.2750 | 1.9453 |
| `S2_BLINDING` | `hybrid_ungated` | 0.4902 (±0.0166) | 0.3334 | 0.0000 | 1.0000 | 1.0000 | 0.4000 / 0.4000 | 1.7764 |
| `S2_BLINDING` | `hybrid_soft_w8` | 0.4828 (±0.0248) | 0.3467 | 0.0129 | 0.0211 | 0.0684 | 0.2000 / 0.2000 | 2.0296 |
| `S2_BLINDING` | `hybrid_tri_state` | 0.4739 (±0.0292) | 0.3034 | 0.0000 | 0.1088 | 0.1105 | **0.0000 / 0.0000** | 1.9552 |
| `S2_BLINDING` | `hybrid_tri_fltrust` | 0.4586 (±0.0269) | 0.2917 | 0.0000 | 0.0842 | 0.1211 | **0.0000 / 0.0000** | 1.7873 |
| `S7_POISONEDFL` | `fedavg_full` | 0.1176 (±0.0219) | 0.0352 | 0.0000 | 1.0000 | 1.0000 | 0.4000 / 0.4000 | 2.1114 |
| `S7_POISONEDFL` | `fltrust_temporal` | **0.4967** (±0.0644) | **0.3539** | **0.0108** | 1.0000 | 0.0000 | **0.0000 / 0.0000** | 3.5520 |
| `S7_POISONEDFL` | `hybrid_tri_fltrust` | 0.4604 (±0.0348) | 0.3080 | 0.0000 | 0.0807 | 0.0684 | **0.0000 / 0.0000** | 1.5722 |
| `S7_POISONEDFL` | `hybrid_tri_state` | 0.3174 (±0.0356) | 0.1815 | 0.0000 | 0.0456 | 0.0684 | **0.0000 / 0.0000** | 1.8060 |
| `S7_POISONEDFL` | `hybrid_ungated` | 0.4648 (±0.0369) | 0.2520 | 0.0000 | 1.0000 | 1.0000 | 0.4000 / 0.4000 | 1.7471 |

*(Full 40-row table across all 5 scenarios in [week9_fl_summary_5seed.csv](file:///E:/final/Week9/outputs/metrics/week9_fl_summary_5seed.csv).)*

