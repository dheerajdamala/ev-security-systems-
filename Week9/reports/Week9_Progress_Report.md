# Week 9 — Progress Report & Final Research Decision

## 1. Research Acceptance Criteria Evaluation

| Criterion | Status | Observed Evidence |
|---|---|---|
| 1. Sender-disjoint & temporally valid evaluation | **PASS** | `8,744 / 2,931 / 2,899` `W=5` windows (`62 / 17 / 25` disjoint senders, `0` cross-split duplicates, `0` invalid temporal sequences). |
| 2. Meaningful classification performance | **PASS** | Hybrid FL accuracy jumped from Week 8's `0.11–0.14` to `0.4586–0.4922` (`Macro-F1 = 0.2895–0.3552`); centralized `cent_gru_hybrid` reached `0.6564` (`Macro-F1 = 0.5203`). |
| 3. Nonzero worst-class recall | **FAIL (in 6-round FL) / PASS (centrally)** | Centralized `cent_gru_hybrid` (`0.2473`) and `cent_mlp_hybrid` (`0.1882`) cover all `19/19` attack classes, but 6-round FL `hybrid_tri_state` stays at `0.0000`. |
| 4. Measurable honest client participation | **PARTIAL / WEAK** | `hybrid_tri_state` improves `hon_acc` over `hybrid_hard_w7` (`0.1011–0.1088` vs `0.0232–0.0316`), but still lags `hybrid_ungated` (`1.0000`) due to non-IID negative-gate rejections. |
| 5. Lower target-head malicious weight than ungated | **PASS** | `hybrid_tri_state` & `hybrid_tri_fltrust` achieve `0.0000` across all 4 attacks vs `0.4000` (`fedavg_full`, `hybrid_ungated`) and `0.2750–0.4036` (`fltrust_temporal` on `S2`/`S3`/`S6`). |
| 6. Resistance to coordinated attack scenarios | **PARTIAL** | `hybrid_tri_fltrust` resists all 4 attacks (`acc=0.4436–0.4604, tgt_mal=0.0000`), whereas `coord_median`-only `hybrid_tri_state` degrades on `S7_POISONEDFL` (`0.3174` vs `0.4967` for `fltrust_temporal`). |
| 7. Reproducibility across random seeds | **PASS** | Matched 5-seed & 10-seed runs with atomic checkpoints, JSONL logs, and `23/23` passing unit tests. |
| 8. Class-conditioned gating contributes independently | **PASS** | Removing negative gating (`F_no_neg_gate`) increases `tgt_mal` from `0.0000` to `0.1333`; removing gating (`hybrid_ungated`) increases `tgt_mal` to `0.4000`. |

## 2. Final Research Decision (Section 17)

**Selected Decision: Option C — Class-conditioned gating helps security, but the backbone or federated optimization remains the bottleneck.**

- **Evidence:**
  1. `W=5` Hybrid Temporal + Softmax solves Week 7/8's representation collapse (`0.05–0.14` $\to$ `0.46–0.50` FL accuracy), and `hybrid_tri_state` / `hybrid_tri_fltrust` eliminate target-head malicious weight (`0.0000`) across all 4 attack scenarios where `FedAvg` (`0.4000`) and `FLTrust` (`0.2750–0.4036` on `S2`/`S3`/`S6`) leak.
  2. However, federated optimization over 6 rounds still suffers non-IID update cancellation (`cancellation_ratio = 1.57–3.55`), keeping FL `worst_class_recall` at `0.0000` (vs `0.1882–0.2473` centrally) and causing strict negative-evidence gating to reject ~89% of honest non-IID updates (`hon_acc ~ 0.10` vs `0.6374` when `neg_tol=1.0`).
- **Week 10 Recommendation:** Pair `hybrid_tri_fltrust` (`fltrust` root-guided backbone + class-conditioned head gating) with **scaffolded/FedProx non-IID drift correction**, **longer FL horizons (15–25 rounds) with `GRU`**, and **client-prior-aware negative-evidence thresholds** so honest non-IID updates are preserved and `worst_class_recall > 0` is achieved in FL.

## 3. Report Index
- [Week9_Phase1_Week8_Audit.md](file:///E:/final/Week9/reports/Week9_Phase1_Week8_Audit.md)
- [Week9_Phase2_Temporal_Dataset.md](file:///E:/final/Week9/reports/Week9_Phase2_Temporal_Dataset.md)
- [Week9_Phase4_Hybrid_FL_Implementation.md](file:///E:/final/Week9/reports/Week9_Phase4_Hybrid_FL_Implementation.md)
- [Week9_Phase5_Class_Conditioned_Gating.md](file:///E:/final/Week9/reports/Week9_Phase5_Class_Conditioned_Gating.md)
- [Week9_Phase6_Baseline_Experiments.md](file:///E:/final/Week9/reports/Week9_Phase6_Baseline_Experiments.md)
- [Week9_Phase7_Security_Utility_Evaluation.md](file:///E:/final/Week9/reports/Week9_Phase7_Security_Utility_Evaluation.md)
- [Week9_Phase8_Ablations.md](file:///E:/final/Week9/reports/Week9_Phase8_Ablations.md)
- [Week9_Phase9_Statistical_Validation.md](file:///E:/final/Week9/reports/Week9_Phase9_Statistical_Validation.md)
- [Week9_Theoretical_Reassessment.md](file:///E:/final/Week9/reports/Week9_Theoretical_Reassessment.md)
- [Week9_Reproducibility_Audit.md](file:///E:/final/Week9/reports/Week9_Reproducibility_Audit.md)
- [Week9_Change_Log.md](file:///E:/final/Week9/reports/Week9_Change_Log.md)

