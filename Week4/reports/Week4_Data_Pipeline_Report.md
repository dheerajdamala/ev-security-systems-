# Week 4 — Data Pipeline Report

**Implementation:** `E:\final\Week4\data\veremi_pipeline.py`  
**Provenance Status:** Local VeReMi CSV files are not present on `E:\`; therefore, Week 4 validation uses `generate_synthetic_veremi_schema_df` (`provenance = SYNTHETIC_VEREMI_SCHEMA`), while `load_and_split_pipeline` supports `source: "veremi_csv"` (`provenance = REAL_VEREMI_OBS`) when raw files are mounted.

## Implemented Components
1. **Kinematic Feature Derivation (`derive_kinematic_features`):** Computes 2-BSM residuals $e_{\text{pv}}, e_{\text{va}}, \Delta t$, and `sudden_app` sorted by `["sender", "sendTime"]`.
2. **Simulated RSU Overlay (`simulate_rsu_observations`):** Places $K$ fixed RSUs, computes `sim_rsu_id`, `sim_rsu_in_range_count`, and noisy RF localization (`sim_phys_x`, `sim_phys_y`) with explicit `sim_*` prefixes.
3. **Sender-Disjoint Splitting (`load_and_split_pipeline`):** Splits unique `sender` IDs 60% Train / 20% $D_{\text{ref}}$ / 20% Test. Feature normalization (`feature_mean`, `feature_std`) uses **only** `train_df`.
4. **Automated Leakage Assertions (`assert_no_leakage`):** Verified via `test_evidence_refresh_and_leakage_prevention` (`PASSED`).

