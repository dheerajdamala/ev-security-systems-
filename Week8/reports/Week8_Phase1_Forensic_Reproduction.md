# Week 8 — Phase 1: Week 7 Forensic Reproduction

**Audit Date:** 1 December 2026  
**Source Verified:** `E:\final\Week7\outputs\metrics\real_veremi_10seed_raw.csv` (`218` rows / `218` log dirs), `real_veremi_ablation.csv` (`7` rows / `21` log dirs), `local_veremi_integrity.json`.

---

## 1. Verification Summary
- **Hardware:** `16` logical CPU cores, `11.86 GB` free on `E:\`.
- **Dataset Counts Confirmed:** `82,260,045` raw rows (`38/38` `.csv.gz` archives; `MixAll_0024.zip` excluded), `2,480` exact full-BSM duplicates (`82,257,565` unique BSMs), `45,773,981` `(sender, sendTime)` repeats. Working split (`57,998` rows, `142/49/53` senders) and 15K split (`15,000` rows, `65/18/26` senders) have zero sender overlap.
- **Target-Head vs. Mean-Head Malicious Weight Confirmed:**
  - `candidate_a_ovr`: `mal_acc_mean_heads = 0.2989` (`S2`), `0.1952` (`S3`), whereas **`tgt_head_mal_w = 0.8853` (`S2`) and `0.8875` (`S3`)** — confirming Week 7's critical distinction.
  - `confidence_calibrated`: **`tgt_head_mal_w = 0.0000` (`S2`), `0.1000` (`S3`), `0.0000` (`S6`)**, with `hon_acc = 0.2263` (`NONE`) and `acc = 0.0503–0.0526` (`worst_rec = 0.0000`).
  - `fedavg`: `acc = 0.3624` (`NONE`), `0.3396` (`S2`), `worst_rec = 0.0000`.
- **Discrepancies:** None found; all Week 7 numbers match `phase1_week7_recalc.csv` identically.

