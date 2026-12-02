# Week 9 — Phase 2: Causal Sender-Disjoint Temporal Dataset Construction

## 1. Pipeline & Leakage Controls
Implemented in [temporal_pipeline.py](file:///E:/final/Week9/src/data/temporal_pipeline.py).
- **Source datasets (read-only):**
  - Primary: `E:\final\Week7\outputs\metrics\real_veremi_15k.csv.gz` (`15,000` raw BSM rows).
  - Secondary: `E:\final\Week7\outputs\metrics\real_veremi_working.csv.gz` (`57,998` raw BSM rows).
- **Causal window definition (`W=5`):** Observations are sorted by `["sender", "sendTime"]`. Each window $X_i \in \mathbb{R}^{5 \times 12}$ contains 5 consecutive valid observations $[t-4, \dots, t]$ from the **same sender** with non-decreasing timestamps ($\Delta t \ge 0$). The prediction target is `attackType` of the final BSM at time $t$ (no future observations).
- **Kinematic preprocessing:** `log1p(clip(x, 0, cap))` applied to `e_pv` (`500.0`), `e_va` (`200.0`), `dt` (`20.0`), followed by z-score normalization fitted **exclusively** on `train_df`.
- **Leakage assertions:**
  1. `assert_sender_disjoint()` verifies zero sender overlap across `train`, `d_ref`, and `test`.
  2. `_window_hashes()` verifies zero SHA-1 duplicate windows across splits.
  3. RSU spatial quantiles are computed strictly from `train_df`.
  4. No `attackType` or scenario-ID features are included in `FEATURE_COLS`.

## 2. Dataset Validation Summary

| Metric | Primary (`real_veremi_15k`) | Secondary (`real_veremi_working`) |
|---|---:|---:|
| Raw BSM rows | 15,000 | 57,998 |
| Missing raw features | 0 | 0 |
| Generated windows (Train / D_ref / Test) | 8,744 / 2,931 / 2,899 | 34,234 / 11,407 / 11,390 |
| Total valid `W=5` windows | 14,574 | 57,031 |
| Senders (Train / D_ref / Test) | 62 / 17 / 25 | 138 / 45 / 52 |
| Dropped incomplete prefix windows | 256 / 69 / 101 | 565 / 193 / 209 |
| Invalid temporal sequences | 0 / 0 / 0 | 0 / 0 / 0 |
| Cross-split duplicate windows | 0 | 0 |
| Classes covered (Train / D_ref / Test) | 20 / 20 / 20 | 20 / 20 / 20 |
| Train Class 0 vs. Attack classes (1–19) | 3,260 vs. 256–300 each | — |
| D_ref Class 0 vs. Attack classes (1–19) | 1,084 vs. 93–100 each | — |
| Test Class 0 vs. Attack classes (1–19) | 1,084 vs. 85–100 each | — |

Manifests saved to:
- [real_veremi_15k_w5_manifest.json](file:///E:/final/Week9/data/manifests/real_veremi_15k_w5_manifest.json)
- [real_veremi_working_w5_manifest.json](file:///E:/final/Week9/data/manifests/real_veremi_working_w5_manifest.json)

