# Week 9 — Phase 7: Security & Utility Evaluation

## 1. Classification Utility
1. **Temporal Hybrid FL vs. Week 8 Single-Frame OvR:** Across `NONE`, `S2_BLINDING`, `S3_TF_REPUTATION`, and `S6_COMBINED`, all `W=5` Hybrid Temporal FL methods reach **`0.4436–0.4922` accuracy** and **`0.2724–0.3552` Macro-F1** (up from `0.11–0.14` accuracy in Week 8).
2. **Centralized vs. FL Gap:** Centrally, `cent_mlp_hybrid` reaches `0.5523` (`Macro-F1=0.4239, worst_recall=0.1882`) and `cent_gru_hybrid` reaches `0.6564` (`Macro-F1=0.5203, worst_recall=0.2473`). In 6-round FL, non-IID update cancellation (`cancellation_ratio = 1.39–3.55`) keeps `worst_class_recall` at `0.0000` for `hybrid_tri_state` (`0.0108` for `fltrust_temporal` on `S7`, `0.0129` for `hybrid_soft_w8` on `S2`/`S3`).

## 2. Security Evaluation Across Scenarios
- **Target-Head Malicious Weight (`tgt_mal_ovr` / `tgt_mal_sm`):**
  - `hybrid_tri_state`, `hybrid_tri_fltrust`, and `hybrid_hard_w7` achieve **`0.0000` target-head malicious weight** across **all 4 attack scenarios** (`S2_BLINDING`, `S3_TF_REPUTATION`, `S6_COMBINED`, `S7_POISONEDFL`).
  - By contrast, `fedavg_full` and `hybrid_ungated` leak `0.4000` in every attack scenario; `fltrust_temporal` leaks `0.2750` (`S2`), `0.2924` (`S3`), `0.4036` (`S6`, where `D_ref` has 20% label noise) and `0.0000` (`S7`); `hybrid_soft_w8` leaks `0.2000` on `S2` and `S3`.
- **Honest Acceptance & FAR/FRR Trade-off (Negative Finding):**
  - While `hybrid_tri_state` improves honest acceptance over `hybrid_hard_w7` (`0.1011–0.1088` vs `0.0232–0.0316` on `NONE`/`S2`/`S3`), it still rejects ~89–90% of honest client-head updates (`FRR ~ 0.89–0.90`, `0.996` under `S6_COMBINED`), whereas `hybrid_ungated` has `hon_acc = 1.0000` (`FRR = 0.0`).
  - **Root cause:** Under non-IID clients, honest updates on some heads cause `zn < -neg_tol` on competing classes, triggering the negative gate.

## 3. Security–Utility Pareto Frontier
Plotted in [week9_security_utility_pareto.png](file:///E:/final/Week9/outputs/plots/week9_security_utility_pareto.png).
- **`hybrid_tri_fltrust`** occupies the strongest balanced point against **both** targeted blinding and `S7_POISONEDFL` backbone scaling: `acc = 0.4586–0.4604`, `Macro-F1 = 0.2917–0.3080`, `tgt_mal = 0.0000` across all 4 attack scenarios.
- **`fltrust_temporal`** achieves higher utility (`0.4902–0.4967`) and `0.0000` leakage on `S7_POISONEDFL`, but leaks `0.2750–0.4036` on `S2`/`S3`/`S6`.
- No FL configuration yet satisfies **both** `tgt_mal = 0.0000` and `worst_class_recall > 0` simultaneously.

