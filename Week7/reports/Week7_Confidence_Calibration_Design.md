# Week 7 — Phase 3: Confidence-Calibrated Trust Design

## 1. Theoretical Diagnosis of Week 6
Subtracting worst-case Hoeffding $\eta_c$ from discrete single-round recall gain caused honest starvation, while removing $-\eta_c$ in `candidate_a_ovr` allowed target-head leakage (`0.6097` on `S2`).

## 2. Confidence-Calibrated Dual-Gate OvR Design (`confidence_calibrated`)
1. **Decoupled Head Evaluation:** Evaluate `(phi^t, h_c^t + Delta_{i,c})` to eliminate non-IID local backbone drift $\Delta_i^\phi$.
2. **Empirical Bernstein Radius (Maurer & Pontil, 2009):** For bounded per-sample OvR BCE loss gains $z_{i,m} \in [-1, 1]$ on $D_c$ and $D_0$:
   $$\eta_{\text{emp}}(z) = \sqrt{\frac{2\hat{\sigma}^2(z)\ln(4K/\delta)}{n}} + \frac{7\ln(4K/\delta)}{3(n-1)}.$$
3. **Dual-Gate Acceptance Condition:** Client $i$ receives non-zero head-$c$ weight iff **both**:
   - Positive-class improvement: $\bar{z}_{\text{pos}}(i,c) > \tau_{\text{conf}} \, \eta_{\text{emp},c}$
   - Negative-class no-harm: $\bar{z}_{\text{neg}}(i,c) \ge -\tau_{\text{conf}} \, \eta_{\text{emp},0}$
4. **Zero-Memory Weighting:** $\alpha(i,c) \propto \max(0, \min(\bar{z}_{\text{pos}}, \frac{\bar{z}_{\text{pos}}+\bar{z}_{\text{neg}}}{2}) - \tau_{\text{conf}}\eta_{\text{emp},c})$, preserving the Negative Result against `TF-reputation`.

