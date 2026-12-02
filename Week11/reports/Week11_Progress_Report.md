# Week 11 — Progress Report & Final Decision

## 1. Key Findings Summary
- **Longer Convergence (Phase 2):** `w10_full_minority` keeps `tgt_mal_sm = 0.0000` and `hon_tgt_w = 1.0000` across `6–20` rounds (`hon_acc` up to `0.8070`, `NONE` `worst_recall` up to `0.1022`), but `Macro-F1` plateaus at `~0.41` vs `FedAvg`'s `0.46–0.48`.
- **Non-IID Generalization (Phase 3):** Holds at `K=5` (`dirichlet=0.2/0.5`: `tgt_mal=0.0000`), but degrades at `K=8, dir=0.5` (`acc=0.18–0.36, wr=0.0000`, `0.3625` leakage at `part=1.0`).
- **Adversarial Stress (Phase 4):** Resists `0.2–0.6` malicious fraction, `15x` blinding, `5`-class simultaneous blinding, `S3`, `S6`, `S7` (`tgt_mal=0.0000`), **but fails under `S2_role_split_5` (`tgt_mal_sm = 1.0000`)**.
- **Scalability (Phase 5):** Model `304 KB`, RAM `< 3 MB`, but server trust time reaches `53.65s` (`69%` of total runtime) at $K=15$.
- **Confirmatory 10-Seed (Phase 7):** `w10_full_minority` / `w11_valsel_best` significantly beats `fedavg_gru` on `S7_POISONEDFL` (`+0.3688, p_holm=0.0078`) with higher `worst_recall` (`0.0554–0.0597` on `S2`, `0.0245–0.0295` on `S7`) and `hon_acc = 0.67–0.72`.

## 2. Final Decision (Section 15)
**Selected Decision: Option B — Works only under limited non-IID and attack conditions** (with Option C/D caveats: needs role-split-resilient per-class gating and cached-backbone trust evaluation).

**Week 12 Recommendation:** (1) Cache backbone embeddings $z$ on `D_ref` to cut server trust overhead by >10x for $K \ge 15$, (2) harden `adaptive_3state` against sparse role-splitting (`S2_role_split_5`) by removing `w_weak_neg` tolerance when `zn < -neg_soft` on single-attacker classes, and (3) validate on `real_veremi_working.csv.gz` (`57k` windows) so `K=8–15` clients have sufficient sender density.

## 3. Report Index
- [Week11_Phase1_Audit.md](file:///E:/final/Week11/reports/Week11_Phase1_Audit.md)
- [Week11_Phase2_Convergence.md](file:///E:/final/Week11/reports/Week11_Phase2_Convergence.md)
- [Week11_Phase3_NonIID_Generalization.md](file:///E:/final/Week11/reports/Week11_Phase3_NonIID_Generalization.md)
- [Week11_Phase4_Adversarial_Stress.md](file:///E:/final/Week11/reports/Week11_Phase4_Adversarial_Stress.md)
- [Week11_Phase5_Scalability.md](file:///E:/final/Week11/reports/Week11_Phase5_Scalability.md)
- [Week11_Phase6_Trust_Calibration.md](file:///E:/final/Week11/reports/Week11_Phase6_Trust_Calibration.md)
- [Week11_Phase7_Confirmatory_Results.md](file:///E:/final/Week11/reports/Week11_Phase7_Confirmatory_Results.md)
- [Week11_Phase8_Ablations.md](file:///E:/final/Week11/reports/Week11_Phase8_Ablations.md)
- [Week11_Phase9_Research_Reassessment.md](file:///E:/final/Week11/reports/Week11_Phase9_Research_Reassessment.md)
- [Week11_Reproducibility_Audit.md](file:///E:/final/Week11/reports/Week11_Reproducibility_Audit.md)
- [Week11_Change_Log.md](file:///E:/final/Week11/reports/Week11_Change_Log.md)
