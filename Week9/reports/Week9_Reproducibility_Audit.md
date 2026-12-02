# Week 9 — Phase 11: Reproducibility & Independent Audit

## 1. Isolation & Data Provenance
- `E:\final\Week4\` through `E:\final\Week8\` were **never modified**.
- All Week 9 artifacts live in `E:\final\Week9\`.
- Frozen datasets (`real_veremi_15k.csv.gz` and `real_veremi_working.csv.gz`) were read-only inputs; temporal manifests are stored in [data/manifests/](file:///E:/final/Week9/data/manifests/real_veremi_15k_w5_manifest.json).

## 2. Verification & Test Suite
Executed after all Week 9 code edits:
```powershell
$env:PYTHONPATH="E:\final\Week9\src"; pytest E:\final\Week9\tests -v
```
Result: **23 passed in 10.45s** (`16` Week 4–8 tests in [test_week4.py](file:///E:/final/Week9/tests/test_week4.py) + `7` new Week 9 temporal leakage, hybrid model, tri-state gate, and FL smoke tests in [test_week9_hybrid.py](file:///E:/final/Week9/tests/test_week9_hybrid.py)).

## 3. Run Inventory
- `5` centralized `W=5` runs ([week9_centralized_baselines.csv](file:///E:/final/Week9/outputs/metrics/week9_centralized_baselines.csv))
- `200` 5-seed main FL runs + `60` extra 10-seed confirmatory FL runs ([week9_fl_raw.csv](file:///E:/final/Week9/outputs/metrics/week9_fl_raw.csv), [week9_fl_summary_5seed.csv](file:///E:/final/Week9/outputs/metrics/week9_fl_summary_5seed.csv))
- `36` Phase 8 ablation runs (`12` configs x `3` seeds) ([week9_ablations.csv](file:///E:/final/Week9/outputs/metrics/week9_ablations.csv))
- `28` paired Wilcoxon + Holm-Bonferroni tests ([week9_stats.csv](file:///E:/final/Week9/outputs/metrics/week9_stats.csv))
- Atomic checkpoints saved in `E:\final\Week9\outputs\checkpoints\` and per-round JSONL logs in `E:\final\Week9\outputs\logs\`.

