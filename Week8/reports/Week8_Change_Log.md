# Week 8 — Change Log

All modifications were performed strictly inside `E:\final\Week8\`. Weeks 4–7 were never modified.

| # | File | Change Description | Purpose |
|---:|---|---|---|
| 1 | `E:\final\Week8\` | Initialized directory structure (`src/`, `configs/`, `tests/`, `data/`, `outputs/`, `reports/`, `requirements.txt`) copied from Week 7. | Isolated Week 8 workspace. |
| 2 | [veremi_pipeline.py](file:///E:/final/Week8/src/data/veremi_pipeline.py) | Added `log_clip_kinematics` option (`e_pv <= 500`, `e_va <= 200`, `dt <= 20`, `log1p` transform prior to z-score). | Eliminate Phase 2 extreme-outlier compression without changing Week 7 default (`False`). |
| 3 | [trust_framework.py](file:///E:/final/Week8/src/trust/trust_framework.py) | Added `soft_dual_gate` trust mode with configurable `neg_tol` alongside `confidence_calibrated` and `candidate_a_ovr`. | Evaluate continuous/softened negative-delta tolerance vs. hard Week 7 dual gate. |
| 4 | [run_fl.py](file:///E:/final/Week8/src/experiments/run_fl.py) | Exposed `hidden_dim` override in `experiment` config (`default=32`, tested `128`). | Support Phase 5–8 model capacity recovery experiments. |
| 5 | [phase1_and_phase2.py](file:///E:/final/Week8/src/experiments/phase1_and_phase2.py) | Created Phase 1 forensic verification and Phase 2 dataset/feature/PCA diagnostics script. | Reproduce Week 7 metrics and diagnose input distribution. |
| 6 | [phase3_and_phase4.py](file:///E:/final/Week8/src/experiments/phase3_and_phase4.py) | Created Phase 3 centralized upper-bound and Phase 4 FedAvg non-IID round-by-round diagnostic script. | Establish centralized ceiling and FedAvg gradient cancellation. |
| 7 | [phase5_model_recovery.py](file:///E:/final/Week8/src/experiments/phase5_model_recovery.py) | Created Phase 5 model recovery script (capacity, `log_clip_kinematics`, `pos_weight`, `W=5` temporal windows). | Identify minimum viable preprocessing/architecture for 20-class V2X recovery. |
| 8 | [run_week8_pareto_and_stats.py](file:///E:/final/Week8/src/experiments/run_week8_pareto_and_stats.py) | Created Phase 6–8 runner (`175` Pareto runs + `12` ablations + Wilcoxon/Holm stats + Pareto plot). | Quantify security–utility Pareto frontier and statistical significance. |

