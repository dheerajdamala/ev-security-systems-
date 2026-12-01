# Week 4 — Progress Report & Execution Instructions

**Date:** 30 November 2026  
**Status:** **Week 4 Exit Criteria Met.** Core prototype implemented, unit-tested (11/11 `pytest` passing), and integration smoke-tested (honest & S3 malicious runs exiting 0).

---

## 1. Execution & Reproducibility Instructions

```powershell
# 1. Install dependencies (if needed)
pip install -r E:\final\Week4\requirements.txt

# 2. Run unit & mathematical property tests
$env:PYTHONPATH="E:\final\Week4"
pytest E:\final\Week4\tests\test_week4.py -v

# 3. Run honest & malicious smoke tests
python E:\final\Week4\experiments\run_fl.py --config E:\final\Week4\config\smoke_test.yaml --log-dir E:\final\Week4\logs\smoke_honest
python E:\final\Week4\experiments\run_fl.py --config E:\final\Week4\config\smoke_malicious.yaml --log-dir E:\final\Week4\logs\smoke_malicious
```

---

## 2. Unresolved Implementation & Research Items for Week 5

1. **Real VeReMi-Extension Dataset Ingestion:** Raw VeReMi-Extension CSV files are not yet on `E:\`; Week 5 should mount the real dataset (`data.source: "veremi_csv"`) and verify feature distributions and class-imbalance behavior.
2. **Remaining Baselines:** `FLTrust`, `FLShield`, `BaFFLe`, and `LFighter` implementations (`baselines/`) are specified in Week 3 and should be added to `baselines/` in Week 5 alongside `GlobalRep` and `FedAvg` before full 5-seed experiments.
3. **UD-2 Empirical Calibration:** Evaluate `strict_hoeffding` vs. `empirical_bernstein` on real VeReMi-Extension rare-class support counts in Week 5.

