# Week 9 — Phase 8: Controlled Ablation Studies

All ablations were run for 3 matched seeds (`42, 43, 44`) under `S2_BLINDING` (`6` rounds, `hidden_dim=128`) relative to `B_W5_temporal_ref` (`hybrid_tri_state`, `mlp`, `W=5`, `lam_ovr=0.5`, `coord_median`).
Source: [week9_ablations.csv](file:///E:/final/Week9/outputs/metrics/week9_ablations.csv).

| Ablation | Overall Acc | Macro-F1 | Worst Recall | Honest Acc | Tgt Mal (OvR) | Tgt Mal (SM) |
|---|---:|---:|---:|---:|---:|---:|
| `A_W1_single_frame` (`W=1`) | 0.3693 | 0.1299 | 0.0000 | 0.0702 | 0.0000 | 0.0000 |
| `B_W5_temporal_ref` (`W=5`) | 0.4664 | 0.2937 | 0.0000 | 0.1111 | 0.0000 | 0.0000 |
| `D_no_softmax_ovr_only` | 0.2658 | 0.2692 | 0.0039 | 0.0292 | 0.0000 | 0.4000 |
| `F_no_neg_gate` (`neg_tol=1.0`) | 0.4382 | 0.3208 | 0.0000 | **0.6374** | 0.1333 | 0.1333 |
| `G_no_pos_gate` (`tau_conf=-1.0`) | 0.4753 | 0.3056 | 0.0000 | 0.0994 | 0.0000 | 0.0000 |
| `H_lam_0.1` | 0.4698 | 0.3002 | 0.0000 | 0.1053 | 0.0000 | 0.0000 |
| `H_lam_1.0` | 0.4606 | 0.3098 | 0.0000 | 0.1111 | 0.0000 | 0.0000 |
| `H_detached_ovr` | 0.4519 | 0.2869 | 0.0000 | 0.0994 | 0.0000 | 0.0000 |
| `I_arch_cnn` | 0.3938 | 0.1259 | 0.0000 | 0.0760 | 0.0000 | 0.0000 |
| `I_arch_gru` | 0.4253 | 0.2114 | 0.0000 | 0.1345 | 0.0000 | 0.0000 |
| `J_split_fedavg_bb` (`fedavg` bb) | 0.4453 | 0.2919 | 0.0000 | 0.0994 | 0.0000 | 0.0000 |
| `CW_class_weighted_ce` | 0.4213 | 0.3103 | 0.0000 | 0.0468 | 0.0000 | 0.0000 |

## Key Takeaways
1. **Temporal context (`A` vs `B`):** `W=5` lifts accuracy from `0.3693` to `0.4664` and more than doubles `Macro-F1` (`0.1299` $\to$ `0.2937`).
2. **Softmax head (`D`):** Removing the softmax head drops accuracy from `0.4664` to `0.2658` and leaves softmax-equivalent predictions uncalibrated.
3. **Negative-evidence gate (`F`):** Disabling the negative gate (`neg_tol=1.0`) jumps honest acceptance from `0.1111` to `0.6374` (`Macro-F1=0.3208`), at the cost of `0.1333` target-head malicious leakage.
4. **Backbone (`I`):** In 6-round FL, `mlp` (`0.4664 / 0.2937`) outperforms `gru` (`0.4253 / 0.2114`) and `cnn` (`0.3938 / 0.1259`), reversing the 15-epoch centralized ranking (`gru` `0.6564`) due to slower federated convergence of recurrent weights.

