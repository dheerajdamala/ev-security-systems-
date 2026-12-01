# Week 4 — Class-Conditioned RSU Trust Aggregation (Research Prototype)

## Directory Structure
- `src/` — Implementation modules (`attacks/`, `baselines/`, `data/`, `experiments/`, `federated/`, `models/`, `physical_evidence/`, `trust/`, `utils/`)
- `configs/` — YAML experiment configurations (`smoke_test.yaml`, `smoke_malicious.yaml`)
- `tests/` — Automated `pytest` suite (`test_week4.py`)
- `data/` — Dataset references and preprocessing metadata
- `outputs/logs/` — Preserved original logs and reproduced execution logs
- `outputs/checkpoints/` — Saved PyTorch model checkpoints
- `reports/` — Week 4 module reports and Independent Forensic Audit deliverables

## Installation & Execution
```powershell
pip install -r E:\final\Week4\requirements.txt
$env:PYTHONPATH = "E:\final\Week4\src"

# Run unit & property tests (15 tests)
pytest E:\final\Week4\tests\test_week4.py -v -s

# Run honest and S3_TF_REPUTATION smoke tests
python E:\final\Week4\src\experiments\run_fl.py --config E:\final\Week4\configs\smoke_test.yaml --log-dir E:\final\Week4\outputs\logs\repro_smoke_honest
python E:\final\Week4\src\experiments\run_fl.py --config E:\final\Week4\configs\smoke_malicious.yaml --log-dir E:\final\Week4\outputs\logs\repro_smoke_malicious
```

