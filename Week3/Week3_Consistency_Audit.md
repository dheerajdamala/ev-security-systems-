# Week 3 — Mathematical-to-Algorithm Consistency Audit

**Date:** 30 November 2026  
**Audited Sources:** `Week2_Mathematical_Audit.md`, `Week2_Adversarial_Model.md`, `Week2_RSU_Evidence_Model.md`, `Week2_Theoretical_Contributions.md` (and Week 1 baselines).

---

## 1. Seven-Point Consistency Verification

| # | Audit Check | Verdict | Verification & Algorithmic Alignment |
| :--- | :--- | :--- | :--- |
| 1 | **Proposition 1-Revised** ($C \ge 3$ global-vs-class separation) | **Consistent** | Model architecture $\theta = (\phi, \{h_c\}_{c=1}^C)$ implements decoupled one-vs-rest heads $h_c$. Global baselines (`FLTrust`, `GlobalRep`) compute a single scalar weight $w_i$, whereas our aggregator computes per-head $\alpha(i,c)$. |
| 2 | **Proposition 2-Revised** (Factor-32 $n_{\min}(\epsilon_c, \delta)$) | **Consistent** | Module B & C strictly use $n_{\min}(\epsilon_c, \delta) = \left\lceil \frac{32 \ln(2K/\delta)}{(\gamma_c - 4\epsilon_c)^2} \right\rceil$ and $\eta_c = \sqrt{\frac{2\ln(2K/\delta)}{n_c}}$ (never the erroneous Week 1 factor-8 formula). |
| 3 | **i.i.d. Mixture-Noise Assumption** ($(1-\epsilon_c)\mathcal{P}_c + \epsilon_c \mathcal{Q}_c$) | **Consistent** | Module A samples $D_c^t$ via stratified/random reservoir sampling over quorum-verified RSU windows (avoiding bursty temporal correlation from a single vehicle) and enforces $\epsilon_c \le p_{\text{phys},c} + f_{\text{ref},c} < \gamma_c / 4$. |
| 4 | **Retention-Mode Switch** ($\gamma_c \to 0$ near convergence) | **Consistent** | Module B checks $\text{Recall}_c(\theta^t; D_c^t) \ge 1 - \gamma_c$. When true, it switches from active-gain scoring $s(i,c) - \eta_c$ to retention scoring $\text{Recall}_c(\theta^t + \Delta_i; D_c^t) - (\text{Recall}_c(\theta^t; D_c^t) - \tau_{\text{ret}})$ to prevent 100% honest false rejection. |
| 5 | **Proposition 3-Revised** (Anchored best-so-far checkpoint) | **Consistent** | Module E tracks $\theta^{\text{best}}$ and rejects $\phi^{t+1}$ if $\min_c \text{Recall}_c(\theta^{t+1}; D_{\text{ref}}^t) < \min_c \text{Recall}_c(\theta^{\text{best}}; D_{\text{ref}}^t) - \zeta$, preventing $-T\zeta$ cumulative drift. |
| 6 | **Negative Result** (No-instantaneous-veto hypothesis) | **Consistent** | Global Reputation FL baseline uses $w_i^t = g(R_i^t)$ without a hard per-round veto; our proposed defense uses zero-memory per-round gating $\max(0, \hat{s}^t(i,c))$ (equivalent to instantaneous veto when $\hat{s}^t(i,c) \le 0$). |
| 7 | **RSU Evidence vs. Trust-Farming Model** | **Consistent** | Both models share the same adversary budget ($f < 1/2$ FL clients, $f_{\text{ref}} < 1/2$ RSU evidence contributors). Sliding-window refresh ($W_{\text{ref}}, \rho_{\text{ref}}$) in Module A directly counters L3-Leak evidence-reuse in `Week2_Adversarial_Model.md`, and support gating ($n_c \ge n_{\min}$) in Module C directly counters `TF-support`. |

---

## 2. Mathematical-to-Algorithm Traceability Matrix

| Theoretical Component | Governing Equation / Condition | Implementing Module & Function | Unit Test Reference |
| :--- | :--- | :--- | :--- |
| **Prop. 1-Revised** (Separation) | $\alpha(i,c)$ per head $h_c$ vs. scalar $w_i$ | Module B (`compute_head_scores`), Module D (`aggregate_class_conditioned`) | `test_separation_multiclass_blinding` |
| **Prop. 2-Revised** (Sample Complexity) | $n_{\min}(\epsilon_c, \delta) = \left\lceil \frac{32\ln(2K/\delta)}{(\gamma_c - 4\epsilon_c)^2} \right\rceil$ | Module B (`compute_n_min`), Module C (`support_aware_gate`) | `test_sample_complexity_factor32` |
| **Prop. 2-Revised** (Confidence Bound) | $\hat{s}(i,c) = s(i,c) - \sqrt{\frac{2\ln(2K/\delta)}{n_c}}$ | Module B (`compute_confidence_lower_bound`) | `test_confidence_lower_bound` |
| **Prop. 2-Revised** (Retention Switch) | $\text{Recall}_c(\theta^t; D_c^t) \ge 1 - \gamma_c$ | Module B (`evaluate_retention_mode`) | `test_retention_mode_switch` |
| **Prop. 3-Revised** (Norm Clipping) | $\|\Delta_i^\phi\|_2 \le \tau$ | Module E (`clip_backbone_update`) | `test_norm_clipping` |
| **Prop. 3-Revised** (Anchored Rollback) | $\min_c R_c(\theta^{t+1}) < \min_c R_c(\theta^{\text{best}}) - \zeta$ | Module E (`anchored_checkpoint_rollback`) | `test_anchored_rollback` |
| **Negative Result** (Zero-Memory Gating) | $\alpha(i,c) \propto \max(0, \hat{s}^t(i,c))$ (no EMA carry-over) | Module C (`compute_class_trust_weights`) | `test_tf_reputation_defeated` |
| **RSU Evidence Model** (Noise Bound) | $\epsilon_c \le p_{\text{phys},c} + f_{\text{ref},c} < \gamma_c / 4$ | Module A (`estimate_evidence_noise`, `cross_rsu_quorum`) | `test_quorum_and_noise_bound` |
| **RSU Evidence Refresh** (Anti-Leak) | Refresh $\rho_{\text{ref}}$ fraction of $D_c^t$ every $W_{\text{ref}}$ rounds | Module A (`refresh_reference_evidence`) | `test_evidence_refresh_recovery` |

