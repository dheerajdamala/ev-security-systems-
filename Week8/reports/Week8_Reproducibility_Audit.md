# Week 8 — Reproducibility Audit

## 1. Preservation & Isolation Verification
- `E:\final\Week4\`, `E:\final\Week5\`, `E:\final\Week6\`, and `E:\final\Week7\` remain untouched.
- No duplicate copies of the 82,260,045-row dataset were created; Week 8 reads directly from `E:\final\Week7\outputs\metrics\real_veremi_15k.csv.gz` and `E:\final\Week7\outputs\metrics\real_veremi_working.csv.gz`.

## 2. Automated Test Suite Verification
Command executed after all Week 8 code edits:
```powershell
$env:PYTHONPATH="E:\final\Week8\src"; pytest E:\final\Week8\tests\test_week4.py -v
```
Result: **16 passed in 7.98s** (`0` failed, `0` skipped).

## 3. Experimental Artifact Inventory
| Script | Exit Code | Generated Outputs |
|---|---:|---|
| [phase1_and_phase2.py](file:///E:/final/Week8/src/experiments/phase1_and_phase2.py) | `0` | `phase2_class_distribution.csv`, `phase2_feature_stats.csv`, `class_distribution.png`, `feature_correlation.png`, `pca_2d.png` |
| [phase3_and_phase4.py](file:///E:/final/Week8/src/experiments/phase3_and_phase4.py) | `0` | `phase3_centralized_upper_bound.csv`, `phase4_fedavg_diagnostics.csv`, `fedavg_learning_curves.png` |
| [phase5_model_recovery.py](file:///E:/final/Week8/src/experiments/phase5_model_recovery.py) | `0` | `phase5_model_recovery.csv` |
| [run_week8_pareto_and_stats.py](file:///E:/final/Week8/src/experiments/run_week8_pareto_and_stats.py) | `0` | `week8_pareto_raw.csv` (`175` runs), `week8_pareto_summary.csv` (`35` rows), `week8_stats.csv` (`20` comparisons), `week8_ablations.csv` (`4` ablations / `12` runs), `security_utility_pareto.png` |

## 4. Synthetic vs. Real Data Boundary
- **Real observed BSM data:** VeReMi-Extension `.csv.gz` rows (`real_veremi_15k.csv.gz`, `real_veremi_working.csv.gz`), 20 classes (`0–19`), sender-disjoint splits.
- **Derived features:** Kinematic residuals (`dt`, `dp`, `dv`, `e_pv`, `e_va`, `spd_obs`, `acc_obs`, `hed_rate`) and `log1p+clip` transforms.
- **Simulated components:** Physical RSU evidence (`trust_framework.py`), D_ref label noise (`ref_malicious_fraction=0.2` in `S6_COMBINED`), and adversarial client updates (`S2_BLINDING`, `S3_TF_REPUTATION`, `S6_COMBINED`, `S7_POISONEDFL`).

