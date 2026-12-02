# Week 8 — Phase 6: Security–Utility Pareto Analysis

## 1. Experimental Configuration
Executed via [run_week8_pareto_and_stats.py](file:///E:/final/Week8/src/experiments/run_week8_pareto_and_stats.py) on the frozen Week 7 15K real VeReMi-Extension split (`real_veremi_15k.csv.gz`) with Week 8 Phase 5 recovery settings (`log_clip_kinematics=True`, `hidden_dim=128`, `num_rounds=8`, `batch_size=256`, `lr=0.008`) across **5 seeds** (`42, 43, 44, 45, 46`), **5 scenarios** (`NONE`, `S2_BLINDING`, `S3_TF_REPUTATION`, `S6_COMBINED` with `ref_malicious_fraction=0.2`, `S7_POISONEDFL`), and **7 methods** (`175` total Pareto runs):

- `fedavg`: Standard FedAvg (softmax CE).
- `fltrust_corr`: Corrected FLTrust (softmax CE).
- `candidate_a_ovr`: Original class-conditioned OvR trust (`coord_median` backbone).
- `dual_w7_t0.1`: Week 7 hard dual gate (`confidence_calibrated`, `tau_conf=0.1`).
- `dual_t0.0`: Hard dual gate (`tau_conf=0.0`).
- `soft_dual_0.05`: Soft dual gate (`soft_dual_gate`, `tau_conf=0.05`, `neg_tol=0.05`).
- `soft_dual_0.10`: Soft dual gate (`soft_dual_gate`, `tau_conf=0.05`, `neg_tol=0.10`).

Raw outputs: [week8_pareto_raw.csv](file:///E:/final/Week8/outputs/metrics/week8_pareto_raw.csv)
Summary table: [week8_pareto_summary.csv](file:///E:/final/Week8/outputs/metrics/week8_pareto_summary.csv)
Pareto plot: [security_utility_pareto.png](file:///E:/final/Week8/outputs/plots/security_utility_pareto.png)

## 2. Results Summary (5-Seed Mean)

| Scenario | Method | Acc Mean | 95% CI | Macro-F1 | Worst-Class Recall | Honest Acc | Malicious Acc | Target-Head Mal Weight |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `NONE` | `fedavg` | 0.2747 | 0.0478 | 0.1276 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| `NONE` | `fltrust_corr` | 0.3267 | 0.0928 | 0.1157 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| `NONE` | `candidate_a_ovr` | 0.1218 | 0.0097 | 0.1250 | 0.0000 | 0.7579 | 0.0000 | 0.0000 |
| `NONE` | `dual_w7_t0.1` | 0.1128 | 0.0254 | 0.0979 | 0.0000 | 0.4316 | 0.0000 | 0.0000 |
| `NONE` | `dual_t0.0` | 0.1235 | 0.0357 | 0.0926 | 0.0000 | 0.2316 | 0.0000 | 0.0000 |
| `NONE` | `soft_dual_0.05` | 0.1239 | 0.0069 | 0.1128 | 0.0000 | 0.6000 | 0.0000 | 0.0000 |
| `NONE` | `soft_dual_0.10` | 0.1198 | 0.0142 | 0.1209 | 0.0000 | 0.5579 | 0.0000 | 0.0000 |
| `S2_BLINDING` | `fedavg` | 0.2713 | 0.0549 | 0.1260 | 0.0000 | 0.6000 | 0.4000 | 0.4000 |
| `S2_BLINDING` | `fltrust_corr` | 0.2984 | 0.0817 | 0.1072 | 0.0000 | 0.6000 | 0.4000 | 0.4000 |
| `S2_BLINDING` | `candidate_a_ovr` | 0.1322 | 0.0217 | 0.1337 | 0.0000 | 0.4436 | 0.3248 | 0.7747 |
| `S2_BLINDING` | `dual_w7_t0.1` | 0.1109 | 0.0196 | 0.0939 | 0.0000 | 0.2919 | 0.1291 | 0.4000 |
| `S2_BLINDING` | `dual_t0.0` | 0.1209 | 0.0200 | 0.0941 | 0.0000 | 0.1742 | 0.0468 | 0.0000 |
| `S2_BLINDING` | `soft_dual_0.05` | 0.1270 | 0.0090 | 0.1207 | 0.0000 | 0.3733 | 0.2372 | 0.4994 |
| `S2_BLINDING` | `soft_dual_0.10` | 0.1275 | 0.0219 | 0.1293 | 0.0000 | 0.3248 | 0.2541 | 0.8024 |
| `S3_TF_REPUTATION` | `fedavg` | 0.2615 | 0.0821 | 0.1232 | 0.0000 | 0.6000 | 0.2000 | 0.2000 |
| `S3_TF_REPUTATION` | `fltrust_corr` | 0.3008 | 0.0840 | 0.1093 | 0.0000 | 0.6000 | 0.2000 | 0.2000 |
| `S3_TF_REPUTATION` | `candidate_a_ovr` | 0.1217 | 0.0382 | 0.1077 | 0.0000 | 0.4504 | 0.2109 | 0.8000 |
| `S3_TF_REPUTATION` | `dual_w7_t0.1` | 0.1129 | 0.0246 | 0.0973 | 0.0000 | 0.2501 | 0.0448 | 0.0000 |
| `S3_TF_REPUTATION` | `dual_t0.0` | 0.1214 | 0.0393 | 0.0806 | 0.0000 | 0.1401 | 0.0495 | 0.2000 |
| `S3_TF_REPUTATION` | `soft_dual_0.05` | 0.1282 | 0.0132 | 0.1146 | 0.0000 | 0.3735 | 0.1105 | 0.5970 |
| `S3_TF_REPUTATION` | `soft_dual_0.10` | 0.1192 | 0.0367 | 0.1107 | 0.0000 | 0.3014 | 0.1422 | 0.6000 |
| `S6_COMBINED` | `fedavg` | 0.2615 | 0.0821 | 0.1232 | 0.0000 | 0.6000 | 0.2000 | 0.2000 |
| `S6_COMBINED` | `fltrust_corr` | 0.3008 | 0.0840 | 0.1093 | 0.0000 | 0.6000 | 0.2000 | 0.2000 |
| `S6_COMBINED` | All 5 OvR methods | 0.2469 | 0.0871 | 0.0923 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `S7_POISONEDFL` | `fedavg` | 0.3058 | 0.0419 | 0.1748 | 0.0000 | 0.6000 | 0.4000 | 0.4000 |
| `S7_POISONEDFL` | `fltrust_corr` | 0.2219 | 0.0815 | 0.0942 | 0.0000 | 0.6000 | 0.4000 | 0.4000 |
| `S7_POISONEDFL` | `candidate_a_ovr` | 0.1171 | 0.0563 | 0.1041 | 0.0000 | 0.7223 | 0.0145 | 0.2000 |
| `S7_POISONEDFL` | `dual_w7_t0.1` | 0.1303 | 0.0811 | 0.0715 | 0.0000 | 0.2526 | 0.0105 | 0.0000 |
| `S7_POISONEDFL` | `dual_t0.0` | 0.1364 | 0.0697 | 0.0809 | 0.0000 | 0.1579 | 0.0105 | 0.0000 |
| `S7_POISONEDFL` | `soft_dual_0.05` | 0.1397 | 0.0504 | 0.1091 | 0.0000 | 0.5081 | 0.0077 | 0.0000 |
| `S7_POISONEDFL` | `soft_dual_0.10` | 0.1241 | 0.0275 | 0.1026 | 0.0000 | 0.5579 | 0.0000 | 0.0000 |

## 3. Pareto Trade-off Interpretation
1. **Utility improved over Week 7, but OvR still lags Softmax FL:** With `log_clip_kinematics` and `hidden_dim=128`, OvR accuracy increased from Week 7's `0.0503–0.0526` to `0.1109–0.1397` (`0.2469` under `S6_COMBINED`), and Macro-F1 increased to `0.0715–0.1337`. However, `fedavg` (`0.2615–0.3058`) and `fltrust_corr` (`0.2219–0.3267`) remain roughly 2x higher in overall accuracy because 20 binary OvR heads with class-imbalance `pos_weight` over-predict rare attack classes on ambiguous single-frame BSM features.
2. **Hard vs. Soft Dual Gate Security–Utility Trade-off:**
   - `soft_dual_0.05` recovers honest acceptance substantially (`0.6000` on `NONE`, `0.3733` on `S2_BLINDING`, `0.3735` on `S3_TF_REPUTATION`, `0.5081` on `S7_POISONEDFL`) compared to `dual_t0.0` (`0.1401–0.2316`) and `dual_w7_t0.1` (`0.2501–0.4316`).
   - On `S7_POISONEDFL`, `soft_dual_0.05` achieves `tgt_mal_w = 0.0000` and the highest OvR accuracy (`0.1397`).
   - However, on `S2_BLINDING` and `S3_TF_REPUTATION`, relaxing the negative gate (`neg_tol=0.05`) re-admits target-head malicious weight (`0.4994` and `0.5970`), whereas `dual_t0.0` holds `S2_BLINDING` to `0.0000` and `dual_w7_t0.1` holds `S3_TF_REPUTATION` to `0.0000`.
3. **Worst-class recall remains `0.0000` in 8-round single-frame FL:** Unlike Phase 5 centralized `W=5` temporal models (`worst_class_recall = 0.0323`, `19/19` nonzero attack classes), single-frame 8-round FL cannot yet separate the hardest attack classes.

