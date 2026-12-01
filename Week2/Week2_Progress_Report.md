# Week 2 — Progress Report & Week 3 Recommendations

**Date:** 30 November 2026  
**Deliverables Completed:** All 7 Week 2 documents in `E:\final\Week2\`:
1. `Week2_Mathematical_Audit.md`
2. `Week2_Adversarial_Model.md`
3. `Week2_RSU_Evidence_Model.md`
4. `Week2_Theoretical_Contributions.md`
5. `Week2_Experimental_Hypotheses.md`
6. `Week2_Experimental_Architecture.md`
7. `Week2_Progress_Report.md`

*(Note: Copies of Week 1 deliverables `Week1_Novelty_Verification_Memo.md` and `Formal_Setup_and_Proofs.md` are currently at `E:\`; keep `E:\Formal_Setup_and_Proofs.md` unchanged as the Week 1 baseline and treat `Week2_Mathematical_Audit.md` + `Week2_Theoretical_Contributions.md` as the authoritative corrected theory.)*

---

## 1. Completed Tasks Summary

- **Phase 1 (Mathematical Audit):** Audited all 4 Week 1 results. Identified and corrected: (a) a **factor-of-4 algebraic error** in Proposition 2's $n_{\min}$ ($8 \to 32$ in numerator), (b) a **cancellation flaw** in Proposition 1's 2-class constructive lemma (repaired for $C \ge 3$ threshold/ReLU-cosine rules), (c) **convergence collapse** ($\gamma_c \to 0$) in Proposition 2 (fixed via retention-mode switching), (d) **undefined backbone weights $w_i^\phi$** and **$-T\zeta$ cumulative drift** in Proposition 3 (fixed via anchored rollback), and (e) missing **no-veto hypothesis** in the Negative Result.
- **Phase 2 (Adversarial Model):** Formalized L1/L2/L3/L3-Leak adversaries, multi-class blinding, `TF-reputation`, `TF-support`, label-noise injection, and evidence-reuse attacks with explicit success/failure conditions.
- **Phase 3 (RSU Physical Evidence):** Modeled CaTch-inspired kinematic/temporal checks (`paper 10.pdf`), cross-RSU quorum $q \ge 2$, $\text{FPR}_{\text{phys}}/\text{FNR}_{\text{phys}}$, colluding RSU bounds ($\epsilon_c \le p_{\text{phys},c} + f_{\text{ref},c}$), support-aware gating, and sliding-window $D_{\text{ref}}$ refresh.
- **Phase 4–6 (Consolidation, Hypotheses, Architecture):** Consolidated N2–N5, formulated falsifiable hypotheses H1–H5, and designed the VeReMi-extension experimental architecture with 7 baselines, 7 attack scenarios, and Wilcoxon/Holm-Bonferroni statistical testing.

---

## 2. Unresolved Mathematical Issues & Open Questions

1. **Non-Orthogonal / Coupled Heads in Deep Networks:** Proposition 1-Revised assumes orthogonal one-vs-rest heads $\{h_c\}$. In deep neural networks with shared representations $\phi$, feature-space interference could leak head-$c$ poisoning into $c' \neq c$ beyond the Lipschitz backbone bound.
2. **Tightness of $n_{\min}(\epsilon_c, \delta)$:** With constant $32$ in the numerator, if $\gamma_c = 0.2$ and $\epsilon_c = 0.02$, $n_{\min} \approx \frac{32 \ln(800)}{(0.12)^2} \approx 14{,}855$ samples per class—**far too large** for rare V2X attack classes!
   - *Action needed:* Replace worst-case Hoeffding on recall difference with **empirical Bernstein / variance-aware bounds** or **cross-entropy loss / margin** (which has lower variance when $\text{Recall}_c$ changes smoothly), or calibrate $\hat{s}(i,c)$ empirically in Week 3.
3. **Heterogeneous Non-IID Honest Baseline ($\gamma_c$):** Under extreme non-IID RSU splits, an honest RSU that lacks class-$c$ data locally may have $s^*(j,c) \approx 0$ on head $c$ even when benign! The current proof assumes *all* honest RSUs achieve $s^*(j,c) \ge \gamma_c > 0$.

---

## 3. Key Research Risks

| Risk | Severity | Mitigation |
| :--- | :--- | :--- |
| **Sample complexity $n_{\min}$ too loose for rare VeReMi classes** | **High** | Derive Bernstein/empirical-variance bound or test soft-margin/loss-based $\hat{s}(i,c)$ in Week 3 prototype. |
| **Non-IID honest RSUs rejected on classes they don't observe locally** | **High** | Only score client $i$ on head $c$ if client $i$ participated in updating head $c$ (or use a retention/no-harm check $s^*(j,c) \ge -\tau_{\text{nonIID}}$ rather than strict gain $\gamma_c > 0$). |
| **Backbone poisoning bypasses head-level trust** | **Medium** | Evaluate coordinate-wise median / norm-clipped `FLTrust` on $\phi$ combined with per-head $\alpha(i,c)$ on $\{h_c\}$. |

---

## 4. Week 3 Recommendations (Before Full-Scale Implementation)

1. **Pilot Numerical Calibration (Small-Scale):** Run a lightweight synthetic + VeReMi-extension subset check ($K=10$, 3–5 classes) to measure actual honest $s^*(j,c)$ variance, $\gamma_c$, and physical $\epsilon_c$ from CaTch rules (`paper 10.pdf`) before locking in $\hat{s}(i,c)$ thresholds.
2. **Resolve Non-IID Honest Participation:** Formalize the **no-harm** condition ($s^*(j,c) \ge 0$ for honest RSUs that don't hold class $c$) so non-IID honest RSUs are not falsely penalized.
3. **Implement Modular Simulator:** Build the FL simulator with pluggable aggregators (`FedAvg`, `FLTrust`, `FLShield`, `BaFFLe`, `LFighter`, `Ours`), attack modules (`TF-reputation`, `TF-support`, `PoisonedFL`), and automated Wilcoxon statistical reporting.

