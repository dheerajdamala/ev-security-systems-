# Week 9 — Change Log

All Week 9 work was isolated inside `E:\final\Week9\`. Weeks 4–8 were not modified.

| # | File | Description |
|---:|---|---|
| 1 | [temporal_pipeline.py](file:///E:/final/Week9/src/data/temporal_pipeline.py) | Causal sender-disjoint `W=5` window builder, train-only normalization, RSU assignment, SHA-1 cross-split duplicate check, and manifest generation. |
| 2 | [hybrid_temporal_model.py](file:///E:/final/Week9/src/models/hybrid_temporal_model.py) | `HybridTemporalV2XModel` (`mlp` / `cnn` / `gru` backbone + 20-class softmax head + 19 OvR trust heads) and `compute_hybrid_loss`. |
| 3 | [hybrid_trust.py](file:///E:/final/Week9/src/trust/hybrid_trust.py) | `HybridTrustGateManager` implementing `none`, `hard_dual_w7`, `soft_dual_w8`, and `hybrid_tri_state` (`POSITIVE` / `NEGATIVE` / `INSUFFICIENT` + competing-class negatives). |
| 4 | [hybrid_fl.py](file:///E:/final/Week9/src/federated/hybrid_fl.py) | Hybrid FL engine supporting `fedavg_full`, `fedavg_sm_only`, `fltrust_temporal`, and split trust-gated modes with backbone drift instrumentation & atomic checkpointing. |
| 5 | [run_week9_suite.py](file:///E:/final/Week9/src/experiments/run_week9_suite.py) | End-to-end Phase 6–9 runner (`301` total centralized + FL + ablation runs, Pareto plot, Wilcoxon/Holm stats). |
| 6 | [test_week9_hybrid.py](file:///E:/final/Week9/tests/test_week9_hybrid.py) | `7` new unit/integration tests for temporal causality, sender isolation, hybrid models, tri-state gating, and FL smoke execution. |

