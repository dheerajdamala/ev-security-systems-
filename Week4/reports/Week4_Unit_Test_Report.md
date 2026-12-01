# Week 4 — Unit Test Report

**Test Suite:** `E:\final\Week4\tests\test_week4.py`  
**Command:** `$env:PYTHONPATH="E:\final\Week4"; pytest E:\final\Week4\tests\test_week4.py -v`  
**Observed Result:** **11 passed in 8.38s** (after fixing `np.bool_` return casting in `check_kinematic_plausibility` caught during the initial run).

## Test Results Summary

| Test Function | Status | Scope Verified |
| :--- | :--- | :--- |
| `test_sample_complexity_factor32` | **PASSED** | Exact factor-32 formula & $\epsilon_c \ge \gamma_c/4 \implies \infty$ edge case. |
| `test_evidence_quality_monotonicity` | **PASSED** | Monotonicity of $n_{\min}$ as $\epsilon_c \to \gamma_c/4$. |
| `test_global_trust_ema_closed_form` | **PASSED** | EMA $R_t = 1 - \lambda^t$ closed-form verification. |
| `test_class_conditioned_trust_and_zero_denom_guard` | **PASSED** | Per-head normalization & `NaN`-free zero-denominator freeze. |
| `test_retention_mode_switch` | **PASSED** | Retention mode triggers at $\text{Recall}_c \ge 1 - \gamma_c$. |
| `test_physical_evidence_and_quorum` | **PASSED** | Plausibility, temporal consistency, and $q=2$ quorum filtering. |
| `test_norm_clipping` | **PASSED** | L2 norm clip $\le \tau$ and zero-vector edge case. |
| `test_anchored_rollback` | **PASSED** | Anchored $\theta^{\text{best}}$ rollback when $R_{\min}(\theta_{\text{cand}}) < R_{\min}(\theta^{\text{best}}) - \zeta$. |
| `test_evidence_refresh_and_leakage_prevention` | **PASSED** | Sliding-window refresh & disjoint `sender` IDs across Train/$D_{\text{ref}}$/Test. |
| `test_trust_farming_detection_and_coordination` | **PASSED** | S3 role rotation & oscillation telemetry event generation. |
| `test_attack_reproducibility` | **PASSED** | Identical malicious RSU selection under fixed `seed`. |

