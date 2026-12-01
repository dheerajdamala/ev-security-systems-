# Week 6 — FLTrust Root-Data Correction

**Root Cause in Week 5:** `RSUPhysicalEvidenceManager.d_ref` stored only misbehavior classes `1..C` (omitting class `0` normal samples). Because `aggregate_fltrust` built `x_root, y_root` from `d_ref`, the server model $g_0$ received zero class-`0` supervision, causing `FLTrust` to predict all samples as attacks (`worst_class_recall = 0.000`, `overall_acc = 0.462`).

## Corrected Procedure (`src/baselines/global_trust.py`)
1. Construct `d_root` from the **same sender-disjoint `dref_df` pool** (no test-set leakage, no privileged information).
2. Include **balanced class-`0` normal samples** alongside classes `1..C` (capped at the same total sample budget as `d_ref`, e.g., $n_0 \approx \text{mean}(n_c)$ per class).
3. Normalize features using `train_df`'s `feature_mean` and `feature_std` (identical to all other baselines).
4. Re-run `FLTrust` across all scenarios and 5 seeds under identical splits.

