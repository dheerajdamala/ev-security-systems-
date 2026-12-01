# Week 7 — Phase 9: Reproducibility & Final Audit

- **38/38 Real VeReMi-Extension `.csv.gz` Files:** Verified on disk (`82,260,045` rows, `0` NaNs, exact SHA-256 hashes in `local_veremi_file_audit.csv`). `MixAll_0024.zip` remains excluded/unprocessed.
- **Sender-Disjoint Splits:** Verified zero sender overlap across `real_veremi_working.csv.gz` (`142/49/53` senders) and `real_veremi_15k.csv.gz` (`65/18/26` senders); test set never used for calibration or normalization.
- **Experiment Traceability:** All `218` confirmatory runs (`outputs/logs/real_confirmatory/`) and `21` ablation runs (`outputs/logs/real_ablation/`) map 1:1 to `config_snapshot.yaml`, `metrics.jsonl`, `.pt` checkpoints, `real_veremi_10seed_raw.csv`, `real_veremi_10seed_stats.csv`, and `real_veremi_ablation.csv`.
- **Unit Tests:** `16/16` `pytest` tests in `E:\final\Week7\tests\test_week4.py` passing.
