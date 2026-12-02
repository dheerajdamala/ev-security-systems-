# Week 10 — Adaptive Trust-Guided Federated Optimization for Temporal V2X Misbehavior Detection

Isolated Week 10 workspace under `E:\final\Week10\` (Weeks 4–9 preserved untouched).

## Structure
- `src/evaluation/phase2_noniid_diagnostics.py` — Per-layer cancellation & GRU round trajectory diagnostics.
- `src/optimization/noniid_opt.py` — `FedProx` & `SCAFFOLD` implementations.
- `src/trust/adaptive_trust.py` — 5-regime / 3-outcome (`ACCEPT` / `DOWNWEIGHT` / `REJECT`) class-conditioned trust.
- `src/aggregation/minority_agg.py` — Sender-capped effective support & class-balanced CE weights.
- `src/federated/week10_fl.py` — Integrated `GRU W=5` hybrid FL engine.
- `tests/test_week10.py` — `5/5` passing unit & integration tests.
- `reports/` — Phase 1–12 reports and [Week10_Progress_Report.md](file:///E:/final/Week10/reports/Week10_Progress_Report.md).
