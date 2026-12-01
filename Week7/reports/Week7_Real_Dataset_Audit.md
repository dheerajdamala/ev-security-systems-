# Week 7 — Phase 2: Real VeReMi-Extension Dataset Audit (Verified)

**Audit Date:** 1 December 2026  
**Source:** Zenodo DOI `10.5281/zenodo.20090854` (`38/38` attack-specific `.csv.gz` files in `E:\final\Week7\kaggle\kaggle_run_2\veremi_ext\processed_csv\`; `MixAll_0024.zip` remains unprocessed).

---

## 1. Local File Integrity (`local_veremi_file_audit.csv`)
- **Files Verified:** `38 / 38` (`all_exist = true`, `all_row_match = true` against `conversion_manifest.csv`, `all_cols_ok = true`).
- **Total Rows Before Dedup:** `82,260,045` (`0` NaNs).
- **SHA-256 Hashes:** Computed locally for all 38 `.csv.gz` files (`local_veremi_file_audit.csv`).

## 2. Duplicate Analysis & Deduplication (`local_veremi_integrity.json`)
- **Key Finding (`(sender, sendTime)` vs. Full BSM Tuple):**
  - `dup_sender_sendTime_only = 45,773,981` (repeats of the same LuST vehicle timestamps across the 38 scenario simulations + legitimate DoS/Sybil multi-broadcasts).
  - `dup_full_bsm_tuple = 2,480` on `(sender, sendTime, pos_x, pos_y, spd_x, spd_y, attackType)` (`2,211` in class `0`, `10–25` per attack class `1–19`), leaving **`82,257,565` unique BSMs** (`58,000,055` class `0` + `941,646` to `1,984,456` per attack class `1–19`).
  - Why? Each of the 38 archives simulates independent GPS sensor noise on shared background vehicles (`attackType == 0`). Therefore, merging normal class-0 traffic from reference scenarios (`ConstPos_0709`, `ConstPos_1416`) plus attack rows (`attackType > 0`) from all 38 archives avoids 19x normal-class repetition without dropping legitimate DoS/Sybil messages.

## 3. Sender-Disjoint Working Split (`real_veremi_working.csv.gz` & `real_veremi_15k.csv.gz`)
- **Full Working Split:** `57,998` deduplicated real rows (`34,799` train / `11,600` $D_{\text{ref}}$ / `11,599` test; `142` / `49` / `53` disjoint senders; all 20 classes `0..19`).
- **10-Seed Experimental Split (`real_veremi_15k.csv.gz`):** `15,000` rows (`9,000` train / `3,000` $D_{\text{ref}}$ / `3,000` test; zero sender overlap; all 20 classes `0..19`).
- **Scope Caveat:** `MixAll_0024.zip` (00:00–24:00) remains unprocessed, so full-benchmark completion is not claimed.
