# Week 10 — Phase 12: Reproducibility & Independent Audit

## 1. Preservation & Provenance
- `E:\final\Week4\` through `E:\final\Week9\` were **never modified**.
- All Week 10 artifacts reside in `E:\final\Week10\`, reading `real_veremi_15k.csv.gz` directly without duplicating raw data.

## 2. Automated Test Suite
Executed after all Week 10 code edits:
```powershell
$env:PYTHONPATH="E:\final\Week10\src"; pytest E:\final\Week10\tests -v
```
Result: **5 passed in 11.84s** (`test_fedprox_penalty_exact`, `test_scaffold_control_variates_update`, `test_sender_effective_support_caps_correlated_windows`, `test_adaptive_trust_insufficient_evidence_and_malicious_rejection`, `test_temporal_leakage_and_deterministic_replay`).

## 3. Execution Inventory
- Phase 2 Diagnostics: [phase2_noniid_diagnostics.py](file:///E:/final/Week10/src/evaluation/phase2_noniid_diagnostics.py) (`phase2_client_stats.csv`, `phase2_layer_cancellation.csv`, `phase2_round_diagnostics.csv`).
- Phase 3 & 5 Screening: [run_phase3_to_5_screening.py](file:///E:/final/Week10/src/experiments/run_phase3_to_5_screening.py) (`66` runs -> `phase3_noniid_summary.csv`, `phase5_minority_summary.csv`).
- Phase 7–10 Main, 10-Seed Confirmatory & Ablations: [run_week10_main_and_ablations.py](file:///E:/final/Week10/src/experiments/run_week10_main_and_ablations.py) (`173` runs -> `week10_main_raw.csv`, `week10_main_summary_3seed.csv`, `week10_confirmatory_10seed.csv`, `week10_stats.csv`, `week10_ablations.csv`, `week10_security_utility_pareto.png`).
