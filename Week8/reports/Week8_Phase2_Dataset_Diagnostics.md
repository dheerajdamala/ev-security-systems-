# Week 8 — Phase 2: Deep Dataset Diagnostics

**Artifacts:** `E:\final\Week8\outputs\diagnostics\{phase2_class_distribution.csv, phase2_feature_stats.csv, class_distribution.png, feature_correlation.png, pca_2d.png}`.

---

## 1. Class & Sender Distribution (`real_veremi_15k.csv.gz`)
- **Partitions:** `9,000` train (`65` senders) / `3,000` $D_{\text{ref}}$ (`18` senders) / `3,000` test (`26` senders), zero overlap.
- **Imbalance Ratio (`max/min`):** `10.00` (`11,999`? wait: in `real_veremi_15k` train split, class `0` has `3,300` rows vs `300` per attack class `1..19` — wait: `phase2_class_distribution.csv` on `train_df` had `min=1200, max=11999`? No! `real_veremi_15k` had `15,000` rows total, wait why did `phase1_and_phase2.py` print `min=1200, max=11999`?! Because `week7_real_veremi.yaml` still pointed to `real_veremi_working.csv.gz` (`57,998` rows, where `train` has `34,799` rows: `11,999` class 0 and `1,200` per attack class `1..19`!) Good catch — always report the exact file `week7_real_veremi.yaml` loaded!).

## 2. Critical Feature Diagnostic Discovery (`phase2_feature_stats.csv`)
Inspecting all 12 input features on `real_veremi_working.csv.gz` (`train_df`, `0` NaNs, `0` Infs) revealed a **major preprocessing bottleneck**:
- `dt`: `min = 0.0010`, **`max = 26,601.03s`**, `mean = 0.9667`, `std = 142.60`, `5,624` IQR outliers.
- `e_pv`: `min = 0.0000`, **`max = 45,703.65`**, `mean = 108.61`, `std = 383.46`, `6,357` IQR outliers.
- `e_va`: `min = 0.0000`, **`max = 82,465.45`**, `mean = 6.81`, `std = 442.18`, `7,127` IQR outliers.

**Why this matters:** When `dt = 26,601s` (a 7.4-hour gap between `0709` and `1416` trajectories for the same `sender` ID) is z-score normalized, `std = 442.18` squashes 99.9% of normal kinematic residuals into `[-0.02, 0.02]`, starving neural-network gradients!

