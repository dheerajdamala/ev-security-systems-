# Week 10 — Change Log

All Week 10 files were created strictly inside `E:\final\Week10\`. Weeks 4–9 were not modified.

| # | File | Description |
|---:|---|---|
| 1 | [phase2_noniid_diagnostics.py](file:///E:/final/Week10/src/evaluation/phase2_noniid_diagnostics.py) | Per-layer non-IID cancellation (`gru_proj`, `gru_recurrent`, `softmax_head`, `ovr_heads`) and 10-round GRU trajectory diagnostics. |
| 2 | [noniid_opt.py](file:///E:/final/Week10/src/optimization/noniid_opt.py) | Exact `FedProx` proximal penalty and `ScaffoldState` client/server control variates. |
| 3 | [adaptive_trust.py](file:///E:/final/Week10/src/trust/adaptive_trust.py) | Pre-specified 5-regime / 3-outcome (`ACCEPT` / `DOWNWEIGHT` / `REJECT`) class-conditioned trust manager with EMA temporal consistency. |
| 4 | [minority_agg.py](file:///E:/final/Week10/src/aggregation/minority_agg.py) | Sender-capped effective support (`m_cap=10`), Cui et al. class-balanced CE weights, and trust-support combination. |
| 5 | [week10_fl.py](file:///E:/final/Week10/src/federated/week10_fl.py) | Integrated GRU `W=5` hybrid FL engine with `hon_tgt_w` denominator separation and `N/A` reporting for `NONE`. |
| 6 | [run_phase3_to_5_screening.py](file:///E:/final/Week10/src/experiments/run_phase3_to_5_screening.py) | 66-run Phase 3 & Phase 5 screening runner. |
| 7 | [run_week10_main_and_ablations.py](file:///E:/final/Week10/src/experiments/run_week10_main_and_ablations.py) | 173-run Phase 7–10 runner (3-seed 5-scenario, 10-seed confirmatory, 9 ablations, Wilcoxon/Holm stats, Pareto plot). |
| 8 | [test_week10.py](file:///E:/final/Week10/tests/test_week10.py) | 5 unit/integration tests covering FedProx, SCAFFOLD, sender support, adaptive trust, and deterministic replay. |
