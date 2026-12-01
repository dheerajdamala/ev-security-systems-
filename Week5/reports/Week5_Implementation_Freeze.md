# Week 5 — Implementation Freeze & Environment Snapshot

**Date:** 30 November 2026  
**Frozen Week 4 Source:** `E:\final\Week4\` (untouched)  
**Week 5 Working Environment:** `E:\final\Week5\`

---

## 1. Preserved Artifacts in `E:\final\Week4\`
- **Source Code Snapshot:** `E:\final\Week4\src\` (`attacks/`, `baselines/`, `data/`, `experiments/`, `federated/`, `models/`, `physical_evidence/`, `trust/`, `utils/`)
- **Configuration Snapshot:** `E:\final\Week4\configs\` (`smoke_test.yaml`, `smoke_malicious.yaml`)
- **Original & Reproduced Logs:** `E:\final\Week4\outputs\logs\{original_smoke_honest, original_smoke_malicious, repro_smoke_honest, repro_smoke_malicious}`
- **Checkpoints:** `E:\final\Week4\outputs\checkpoints\{smoke_test_final.pt, smoke_malicious_s3_final.pt}`
- **Dependency Versions (`requirements.txt` + verified runtime):** Python `3.12.1`, `torch 2.7.1+cpu`, `numpy 1.26.4`, `pandas 2.3.2`, `scikit-learn 1.7.2`, `PyYAML 6.0.2`, `pytest 9.0.2`, `matplotlib 3.10.3`, `seaborn 0.13.2`.

---

## 2. Week 5 Changes & Additions (Isolated to `E:\final\Week5\`)
1. Added `FLShield` (Kabir et al., IEEE S&P 2024), `BaFFLe` (Andreina et al., ICDCS 2021), and `LFighter` (Ma et al., Sci. Rep. 2025) to `src/baselines/`.
2. Wired `check_kinematic_plausibility` and `check_temporal_consistency` into `RSUPhysicalEvidenceManager` with explicit `p_phys` FPR/FNR logging.
3. Extended `src/experiments/run_fl.py` into a unified staged experiment runner supporting all 7 baselines, all S1–S7 scenarios, and full Classification, Security, System, and Evidence-Quality metrics.

