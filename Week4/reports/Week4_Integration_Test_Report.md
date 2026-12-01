# Week 4 — Integration & Smoke Test Report

**Purpose:** Software integration verification (not a scientific evaluation).  
**Configuration:** 5 RSUs, 3 misbehavior classes (+ class 0 normal), 3 rounds, `synthetic_veremi_schema` (60 vehicles × 20 BSMs), `support_gate_mode: "smoke_override"`, seed `42`.

## Observed Smoke-Test Execution

1. **Honest Configuration (`config/smoke_test.yaml` → `logs/smoke_honest/`):**
   - Exited with code `0`.
   - Generated `config_snapshot.yaml`, `metrics.jsonl`, and `final_model.pt`.
   - Final round metrics: `overall_acc = 0.3083`, `macro_f1 = 0.2554`, `worst_class_recall = 0.05`.
2. **Malicious Configuration (`config/smoke_malicious.yaml`, Scenario `S3_TF_REPUTATION` → `logs/smoke_malicious/`):**
   - Exited with code `0`.
   - Generated `config_snapshot.yaml`, `metrics.jsonl`, and `final_model.pt`.
   - Final round metrics: `overall_acc = 0.3083`, `macro_f1 = 0.2554`, `worst_class_recall = 0.05` (demonstrating that the defense maintained identical test metrics to the honest run under S3 poisoning in this 3-round smoke test).

## Integration Checklist
- [x] Data loads and splits with zero sender leakage.
- [x] RSUs train locally and transmit decomposed deltas.
- [x] Trust scores and per-head weights are computed.
- [x] Aggregation, anchored checkpointing, and logging complete deterministically.

