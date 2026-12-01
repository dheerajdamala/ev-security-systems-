# Week 4 — Trust Framework Report (Modules A–E)

**Implementations:** `E:\final\Week4\physical_evidence\rsu_evidence.py`, `E:\final\Week4\trust\trust_framework.py`

## Mathematical-to-Code Mapping
- **Module A (`RSUPhysicalEvidenceManager`):** Implements single-BSM plausibility (`check_kinematic_plausibility`), 2-BSM temporal consistency (`check_temporal_consistency`), cross-RSU quorum (`check_cross_rsu_quorum`), noise bound $\hat{\epsilon}_c = p_{\text{phys},c} + f_{\text{ref},c}$ (`estimate_evidence_noise`), and sliding-window refresh (`refresh_evidence`).
- **Module B (`compute_n_min`, `compute_per_class_recall`, `evaluate_and_estimate_trust`):** Implements exact **factor-32** $n_{\min}(\epsilon_c, \delta) = \left\lceil \frac{32\ln(2K/\delta)}{(\gamma_c - 4\epsilon_c)^2} \right\rceil$, $\eta_c = \sqrt{\frac{2\ln(2K/\delta)}{n_c}}$, and retention-mode switching at $\text{Recall}_c(\theta^t; D_c^t) \ge 1 - \gamma_c$.
- **Module C (`ClassConditionedTrustManager`):** Implements UD-1 participation-aware filtering ($\|\Delta_{i,c}^t\|_2 > \epsilon_{\text{upd}}$), zero-memory per-round gating $\alpha(i,c) \propto \max(0, \hat{s}(i,c))$, and head freezing when `INSUFFICIENT_EVIDENCE` or zero denominator.
- **Module D (`aggregate_class_conditioned`):** Per-head $\alpha(i,c)$ aggregation + `uniform_clipped` / `coord_median` backbone aggregation (UD-3).
- **Module E (`clip_backbone_update`, `anchored_checkpoint_rollback`, `detect_trust_farming`):** Enforces $\|\Delta_i^\phi\|_2 \le \tau$, anchored $\theta^{\text{best}}$ rollback, and oscillation telemetry.

