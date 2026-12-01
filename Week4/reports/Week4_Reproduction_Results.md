# Week 4 — Independent Reproduction Results

**Audit Date:** 30 November 2026

---

## 1. Verified Environment (Actual Command Output)
- **Python:** `3.12.1 (tags/v3.12.1:2305ca5, Dec 7 2023, 22:03:25) [MSC v.1937 64 bit (AMD64)]`
- **PyTorch:** `2.7.1+cpu` (`CUDA available: False` — CPU-only execution)
- **Packages:** `numpy 1.26.4`, `pandas 2.3.2`, `scikit-learn 1.7.2`, `PyYAML 6.0.2`, `pytest 9.0.2`, `matplotlib 3.10.3`, `seaborn 0.13.2`

---

## 2. Unit Test Reproduction (`pytest -v -s`)
- **Initial Audit Run (Original 11 tests):** `11 passed in 20.20s` (0 failed, 0 skipped, 0 warnings).
- **Post-Fix Expanded Run (11 original + 4 new forensic tests):** `15 passed in 37.72s` (0 failed, 0 skipped, 0 warnings).

---

## 3. Dataset Integrity (Original vs. Post-Fix Smoke Config)
- **Original (`num_vehicles=60, samples_per_vehicle=20`):** `total_rows=1200`, `train_rows=720`, `dref_rows=240`, `test_rows=240`, `0 NaNs`, `sender`-disjoint (`assert_no_leakage` passed). Class counts in `dref_df`: `{0: 120, 3: 80, 2: 20, 1: 20}`.
- **Post-Fix (`num_vehicles=300, samples_per_vehicle=25`):** Provides sufficient $D_c$ support ($n_c \ge 100$) so Hoeffding $\eta_c$ does not freeze all heads.

---

## 4. Integration Smoke Tests (Original Preserved vs. Reproduced Post-Fix)

| Run | Exit Code | Final `overall_acc` | Final `macro_f1` | Final `worst_class_recall` | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Original `smoke_honest`** *(preserved)* | `0` | `0.3083` | `0.2554` | `0.0500` | Heads frozen (`alpha == 0`) due to $\eta_c \approx 0.728$. |
| **Original `smoke_malicious`** *(preserved)* | `0` | `0.3083` | `0.2554` | `0.0500` | **Identical to honest**; `S3_TF_REPUTATION` had zero effect. |
| **Reproduced `repro_smoke_honest`** | `0` | `0.8407` | `0.8434` | `0.6700` | `alpha_col_sums = [0.0, 1.0, 1.0]`; heads 2 & 3 actively trained. |
| **Reproduced `repro_smoke_malicious`** | `0` | `0.3380` | `0.3217` | `0.0033` | `malicious_ids: [3, 4]`; R2 `spenders: [3]`, R3 `spenders: [4]`; 2 `TRUST_FARMING_OSCILLATION` events logged. |

**Checkpoints Verified (`outputs/checkpoints/`):**
- `smoke_test_final.pt`: Exists, 10 parameter tensors, all finite.
- `smoke_malicious_s3_final.pt`: Exists, 10 parameter tensors, all finite.

