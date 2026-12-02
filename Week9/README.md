# Week 9 — Hybrid Temporal Federated Learning with Class-Conditioned Trust Gating

Isolated Week 9 workspace under `E:\final\Week9\` (Weeks 4–8 preserved untouched).

## Structure
- `src/data/temporal_pipeline.py` — Causal sender-disjoint `W=5` temporal dataset builder.
- `src/models/hybrid_temporal_model.py` — `HybridTemporalV2XModel` (`mlp` | `cnn` | `gru` + 20-class softmax + 19 OvR trust heads).
- `src/trust/hybrid_trust.py` — Tri-state class-conditioned trust gating (`POSITIVE` / `NEGATIVE` / `INSUFFICIENT`).
- `src/federated/hybrid_fl.py` — Hybrid FL engine with backbone drift instrumentation and atomic checkpointing.
- `src/experiments/run_week9_suite.py` — Full centralized, 5-seed/10-seed Pareto, ablation, and statistical suite.
- `tests/` — `23/23` passing unit & integration tests (`test_week4.py` + `test_week9_hybrid.py`).
- `reports/` — Phase 1–11 reports and [Week9_Progress_Report.md](file:///E:/final/Week9/reports/Week9_Progress_Report.md).

