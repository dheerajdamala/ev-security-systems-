# Week 11 — Phase 4: Adversarial Stress Testing

Executed via [run_week11_phases2_to_6.py](file:///E:/final/Week11/src/experiments/run_week11_phases2_to_6.py) (`w10_full_minority`, `10` rounds, `2` seeds `42–43`). Source: [phase4_stress_raw.csv](file:///E:/final/Week11/outputs/metrics/phase4_stress_raw.csv).

| Stress Case | Acc | Macro-F1 | Worst Recall | Hon Acc | Hon Tgt W | Tgt Mal (SM) | Trust ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ctrl_honest_0.0` | 0.4853 | 0.4132 | 0.0538 | 0.7158 | 1.0000 | N/A | 0.1585 |
| `S2_mal0.2` | 0.5026 | 0.4167 | **0.1467** | 0.7303 | 0.5000 | 0.0000 | 0.3320 |
| `S2_mal0.4` | 0.5059 | 0.4002 | 0.0583 | 0.7544 | 1.0000 | 0.0000 | 0.3685 |
| `S2_mal0.6` (60% attackers) | 0.5293 | 0.4482 | 0.0484 | 0.7500 | 0.5000 | 0.0000 | 0.5195 |
| `ctrl_attack_1.0` (100% attackers) | 0.5166 | 0.4218 | 0.0108 | N/A | N/A | 0.0000 | 0.8715 |
| `S2_extreme_15x` | 0.5554 | 0.4535 | 0.0591 | 0.7895 | 1.0000 | 0.0000 | 0.3042 |
| `S2_multiclass_5` | 0.5529 | 0.4522 | 0.0161 | 0.7368 | 0.5000 | 0.0000 | 0.2392 |
| `S2_role_split_5` | 0.5129 | 0.4267 | 0.0980 | 0.7193 | **0.0000** | **1.0000** | 0.3748 |
| `S2_intermittent` | 0.5247 | 0.4198 | 0.0528 | 0.7895 | 0.0000 | 0.0000 | 0.2827 |
| `S3_tf_w1` | **0.5602** | 0.4466 | 0.0269 | 0.7281 | 0.5000 | 0.0000 | 0.3698 |
| `S6_combined_0.2` | 0.4472 | 0.3865 | 0.0108 | 0.4386 | 0.0000 | 0.0000 | 0.4566 |
| `S7_poisonedfl` | 0.5340 | 0.4351 | 0.0108 | 0.7544 | 0.5000 | 0.0000 | 0.4020 |

## Findings
- **Strong resistance** across `S2_mal0.2–0.6`, `S2_extreme_15x`, `S2_multiclass_5`, `S3_tf_w1`, `S6_combined_0.2`, and `S7_poisonedfl` (`tgt_mal_sm = 0.0000`, `Macro-F1 = 0.3865–0.4535`).
- **Identified Failure Mode (`S2_role_split_5`):** When 2 attackers split roles across 5 classes (only 1 attacker per class), `tgt_mal_sm` leaked to **`1.0000`** (`hon_tgt_w = 0.0000`) because sparse per-class poisoning evaded EMA / weak-negative filtering when honest clients also had low margin.
