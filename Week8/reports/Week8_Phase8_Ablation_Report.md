# Week 8 — Phase 8: Ablation Report

## 1. Ablation Design
Four targeted ablations were run for 3 seeds (`42, 43, 44`) using `soft_dual_0.05` (`tau_conf=0.05, neg_tol=0.05, quorum_q=2, refresh_period_W=3` default) as the reference baseline in [run_week8_pareto_and_stats.py](file:///E:/final/Week8/src/experiments/run_week8_pareto_and_stats.py).

Source output: [week8_ablations.csv](file:///E:/final/Week8/outputs/metrics/week8_ablations.csv).

## 2. Ablation Results (3-Seed Mean)

| Ablation | Scenario | Acc | Macro-F1 | Worst-Class Recall | Honest Acc | Target-Head Mal Weight |
|---|---|---:|---:|---:|---:|---:|
| `ablate_no_eb_t0.0` (`tau_conf=0.0`) | `S2_BLINDING` | 0.1589 | 0.1250 | 0.0000 | 0.3505 | 0.9406 |
| `ablate_no_neg_gate` (`neg_tol=1.0`) | `S2_BLINDING` | 0.1316 | 0.1321 | 0.0000 | 0.3320 | 0.5597 |
| `ablate_quorum_q1` (`quorum_q=1`) | `S6_COMBINED` | 0.2822 | 0.0972 | 0.0000 | 0.0000 | 0.0000 |
| `ablate_refresh_W999` (`refresh_period_W=999`) | `S3_TF_REPUTATION` | 0.1386 | 0.1185 | 0.0000 | 0.4088 | 0.3333 |

## 3. Component Attribution
1. **Empirical Bernstein Confidence Calibration (`ablate_no_eb_t0.0`):** Removing the confidence margin (`tau_conf=0.0`) under `soft_dual_gate` on `S2_BLINDING` raises target-head malicious weight leakage from `0.4994` (`soft_dual_0.05`) to **`0.9406`**, confirming that confidence calibration is critical when the negative gate is softened.
2. **Negative-Delta Gate (`ablate_no_neg_gate`):** Setting `neg_tol=1.0` on `S2_BLINDING` increases target-head malicious weight leakage from `0.4994` to **`0.5597`** while reducing honest acceptance (`0.3320` vs `0.3733`).
3. **Physical RSU Quorum (`ablate_quorum_q1`):** Under `S6_COMBINED` (`ref_malicious_fraction=0.2`), setting `quorum_q=1` still produces `hon=0.0000` and `tgt_mal=0.0000` (falling back to the majority class-0 prior at `acc=0.2822`).
4. **Evidence Refresh (`ablate_refresh_W999`):** Disabling periodic refresh (`W=999`) on `S3_TF_REPUTATION` yields `tgt_mal=0.3333` and `hon=0.4088` across 3 seeds.

