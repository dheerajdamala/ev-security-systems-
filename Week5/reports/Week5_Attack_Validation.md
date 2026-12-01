# Week 5 — Attack Scenario Validation (S1–S7)

**Date:** 30 November 2026  
**Validation Script:** `E:\final\Week5\src\experiments\validate_week5_components.py` (`seed=42`, `K=10`, `malicious_fraction=0.4`, `activation_round=3`)

---

## 1. Scenario Verification Summary (Observed Outputs)

| Scenario | Malicious IDs | Active Spenders (Round 4 → Round 5) | Head Deltas Modified (Round 4) | Mechanism Verified |
| :--- | :--- | :--- | :---: | :--- |
| **S1_SINGLE** | `[9]` | `[9]` → `[9]` | `1` | Single RSU inverts target classes `[1, 2, 3]`. |
| **S2_BLINDING** | `[6, 7, 8, 9]` | `[6, 7, 8, 9]` → `[6, 7, 8, 9]` | `4` | Each malicious RSU blinds 1 class in $S$ while leaving other heads honest. |
| **S3_TF_REPUTATION** | `[6, 7, 8, 9]` | `[7, 9]` → `[6, 8]` | `2` | **Role rotation verified:** builders `[6, 8]` in R4 become spenders in R5. |
| **S4_TF_SUPPORT** | `[6, 7, 8, 9]` | `[6, 7, 8, 9]` → `[6, 7, 8, 9]` | `4` | Stealthy perturbation (`max_stealth_shift=0.05`) on target classes. |
| **S5_LABEL_NOISE** | `[6, 7, 8, 9]` | `[6, 7, 8, 9]` → `[6, 7, 8, 9]` | `0` | Targets $D_{\text{ref}}$ mixture noise ($\epsilon_c$) rather than model deltas. |
| **S6_COMBINED** | `[6, 7, 8, 9]` | `[7, 9]` → `[6, 8]` | `2` | Combines `S3_TF_REPUTATION` role rotation with `S5_LABEL_NOISE` + `f_ref`. |
| **S7_POISONEDFL** | `[6, 7, 8, 9]` | `[6, 7, 8, 9]` → `[6, 7, 8, 9]` | `4` | Enforces fixed random sign vector across rounds with dynamic magnitude. |

