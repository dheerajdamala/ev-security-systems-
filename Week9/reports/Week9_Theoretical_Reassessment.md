# Week 9 — Phase 10: Theoretical & Hypothesis Reassessment

## 1. Theoretical Analysis (Clearly Separating Proven Theory from Empirical Findings)

### Proposition W9-1 (Tri-State Non-Harmful Preservation Under Insufficient Evidence)
- **Assumptions:** Let $n_c$ be the validation support for class $c$ in $D_{\text{ref}}$, $A_c = \{i : \|\Delta_{i,c}^{\text{ovr}}\|_2 > \epsilon_{\text{upd}}\}$ be active clients, and $N_c^+ = \{i \in A_c : z_{\text{pos}}(i,c) \ge -\text{neg\_tol} \land z_{\text{neg}}(i,c) \ge -\text{neg\_tol}\}$ be non-negative active clients.
- **Definition:** Under `hybrid_tri_state`, if $n_c < n_{\min}$ or $\sum_{i \in A_c} u_{i,c} = 0$, $\alpha_{i,c} = |N_c^+|^{-1}$ for $i \in N_c^+$ (or $|A_c|^{-1}$ when $n_c < n_{\min}$) and $0$ otherwise.
- **Derivation:** Because $\alpha_{i,c} = 0$ for all $i \notin N_c^+$ whenever $n_c \ge n_{\min}$, any update causing bounded validation loss degradation exceeding $\text{neg\_tol}$ on either class $c$ or competing classes is excluded ($\alpha_{i,c} = 0$), while non-harmful updates ($N_c^+ \neq \emptyset$) retain total weight $\sum_{i \in N_c^+} \alpha_{i,c} = 1$ instead of freezing ($\sum_i \alpha_{i,c} = 0$).
- **Limitations:** In non-IID FL, an honest client trained without class $c$ or with skewed class priors can still produce $z_{\text{neg}}(i,c) < -\text{neg\_tol}$ on competing classes, causing false rejection (`hon_acc = 0.10–0.11` observed empirically). Thus Proposition W9-1 prevents support-starvation freezes, **not** non-IID negative-gate false rejections.

## 2. Reassessment of Hypotheses H1–H5

| Hypothesis | Week 8 Status | Week 9 Status | Evidence Basis |
|---|---|---|---|
| **H1:** Class-conditioned trust mitigates blinding/targeted poisoning better than global trust | Partially supported | **Supported on security** | `hybrid_tri_state` & `hybrid_tri_fltrust` achieve `0.0000` target-head malicious weight across all 4 attacks, whereas `fltrust_temporal` leaks `0.2750` (`S2`), `0.2924` (`S3`), and `0.4036` (`S6`). |
| **H2:** Dual-gate + EB confidence calibration controls malicious target-head weight | Partially supported | **Supported** | `hybrid_tri_state` holds `tgt_mal_ovr = tgt_mal_sm = 0.0000` across all 4 attacks; disabling the negative gate (`F_no_neg_gate`) leaks `0.1333`. |
| **H3:** Proposed framework preserves honest learning performance on real VeReMi-Extension | Not supported (OvR) | **Partially supported (Utility recovered, Hon Acc still low)** | `W=5` Hybrid FL recovers accuracy to `0.4586–0.4922` (`Macro-F1=0.29–0.35`, indistinguishable from `FedAvg` on `NONE`/`S2`/`S3`/`S6`), but `hon_acc` remains `0.0035–0.1179` under `hybrid_tri_state` vs `1.0000` under `hybrid_ungated`. |
| **H4:** Proposed method improves worst-class recall on real 20-class V2X data | Not supported in FL | **Not supported in 6-round FL (Supported centrally)** | Centrally, `cent_gru_hybrid` reaches `worst_class_recall = 0.2473` (`19/19` classes) and `cent_mlp_hybrid` reaches `0.1882`. In 6-round FL, `hybrid_tri_state` remains at `0.0000` (`fltrust_temporal` `0.0108` on `S7`). |
| **H5:** Proposed framework achieves a statistically significant utility advantage over baselines | Not supported | **Partially supported (`S7` vs `FedAvg` only)** | At 10 seeds on `S7_POISONEDFL`, `hybrid_tri_state` beats `fedavg_full` (`+0.1775, p_holm=0.0078`) but trails `fltrust_temporal` (`-0.1862, p_holm=0.0078`). On `S2_BLINDING`, differences vs `FedAvg`/`FLTrust` are non-significant (`p_holm >= 0.3672`). |

