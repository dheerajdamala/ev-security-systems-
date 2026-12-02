# Week 10 — Phase 1: Independent Audit of Week 9

## 1. Verified Week 9 Artifacts
Independently audited `E:\final\Week9\` (`README.md`, `Week9_Progress_Report.md`, `Week9_Phase2`–`Phase9`, `Week9_Theoretical_Reassessment.md`, `Week9_Reproducibility_Audit.md`, `temporal_pipeline.py`, `hybrid_temporal_model.py`, `hybrid_trust.py`, `hybrid_fl.py`, and `week9_fl_summary_5seed.csv` / `week9_centralized_baselines.csv` / `week9_stats.csv`).

## 2. Independent Verification of Key Metrics
1. **Temporal Dataset (`W=5`):** `8,744` train / `2,931` D_ref / `2,899` test windows (`62 / 17 / 25` disjoint senders, `20/20/20` classes, `0` cross-split duplicates, `0` invalid temporal sequences).
2. **Centralized GRU vs. MLP (`W=5`):** `cent_gru_hybrid` achieved `acc=0.6564`, `macro_f1=0.5203`, `worst_class_recall=0.2473` (`19/19` attack classes); `cent_mlp_hybrid` achieved `0.5523 / 0.4239 / 0.1882`.
3. **Hybrid FL (`week9_fl_summary_5seed.csv`):** Accuracy `0.4586–0.4922` (`Macro-F1=0.2895–0.3552`) on `NONE`/`S2`/`S3`/`S6`; on `S7_POISONEDFL`, `fedavg_full` collapsed (`0.1176`) while `fltrust_temporal` reached `0.4967` and `hybrid_tri_fltrust` reached `0.4604` (`tgt_mal_sm=0.0000`).

## 3. Audit Findings: Metric Denominators & Root Causes of Week 9 Limitations
1. **Why `hon_acc` was `0.0947–0.1088` under `hybrid_tri_state`:**
   - In `hybrid_trust.py`, whenever *any* single client achieved `bal > tau_conf * rp` (`pos_u.sum() > 0`), `alpha[:, c-1] = pos_u / pos_u.sum()` zeroed out all other honest clients that had `bal <= tau_conf * rp` (even if non-negative).
   - Furthermore, under non-IID client splits, honest clients frequently experienced `zn < -0.05` on competing classes, triggering `NEGATIVE_EVIDENCE` rejection.
2. **Target-head zero-weight ambiguity:** `tgt_mal_w_ovr = 0.0` in `hybrid_fl.py` did not separately report `hon_tgt_w` (honest weight on the target head). When all clients are rejected on head `c_tgt`, `tgt_mal_w = 0.0` coincides with a frozen head (`hon_tgt_w = 0.0`) rather than selective filtering (`hon_tgt_w = 1.0`). Week 10 explicitly separates `hon_tgt_w` and reports `N/A` for malicious metrics under `NONE`.
3. **Cancellation ratio (`1.57–3.55`):** Computed across all backbone layers globally without per-layer decomposition (`GRU` vs `proj` vs `softmax` vs `ovr`).
