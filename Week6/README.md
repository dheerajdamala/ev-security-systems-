# Week 6 — Trust Calibration & Honest-Update Recovery

## Directory Structure
- `src/` — Week 6 source code (includes `candidate_a_ovr`, `candidate_b`, `candidate_c`, and corrected `FLTrust`)
- `configs/` — YAML experiment configurations
- `tests/` — Automated `pytest` suite
- `outputs/logs/`, `outputs/checkpoints/`, `outputs/metrics/` — Pilot & 5-seed confirmatory logs, checkpoints, and CSVs
- `reports/` — All 9 Week 6 analytical and statistical reports

## Execution
```powershell
$env:PYTHONPATH = "E:\final\Week6\src"
pytest E:\final\Week6\tests\test_week4.py -v
python E:\final\Week6\src\experiments\run_week6_confirmatory.py
```

