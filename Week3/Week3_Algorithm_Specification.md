# Week 3 — Modular Algorithm Specification

**Scope:** Precise specification of Modules A–E with inputs, outputs, parameters, equations, and explicitly marked unresolved design decisions.

---

## Module A: RSU Evidence Collection (`physical_evidence/`)

- **Inputs:** Raw BSM streams $\{m_v(t)\}$ observed by RSUs $r \in \{1 \dots K\}$, RSU positions $\{\mathbf{p}_r\}$, communication radius $R_{\text{comm}}$, road geometry $\mathcal{R}_{\text{road}}$, previous $D_{\text{ref}}^{t-1}$.
- **Parameters:** $v_{\max}, a_{\max}, \Delta t_{\min}, \tau_{\text{pv}}, \tau_{\text{va}}, \tau_{\text{cross}}, \sigma_{\text{GPS}}$, quorum $q \in \{1, 2\}$, refresh period $W_{\text{ref}}$, refresh fraction $\rho_{\text{ref}} \in (0, 1]$, physical error prior $p_{\text{phys},c}$, colluding RSU bound $f_{\text{ref},c}$.
- **Operations:**
  1. `check_kinematic_plausibility(m_v)`: Checks $\|\mathbf{p}_v - \mathbf{p}_r\|_2 \le R_{\text{comm}}$, $\mathbf{p}_v \in \mathcal{R}_{\text{road}}$, $\|\mathbf{v}_v\|_2 \le v_{\max}$, $\|\mathbf{a}_v\|_2 \le a_{\max}$.
  2. `check_temporal_consistency(m_v(t1), m_v(t2))`: For $\Delta t \le 3\Delta t_{\text{beacon}}$, computes $e_{\text{pv}}$ and $e_{\text{va}}$ against $\tau_{\text{pv}}(\Delta t) + \sigma_{\text{GPS}}$ and $\tau_{\text{va}}(\Delta t)$.
  3. `cross_rsu_quorum(obs_list, q)`: Admits candidate $(x, \tilde{y}_c)$ to $D_c$ iff $\ge q$ independent RSUs agree within $\tau_{\text{cross}}$ and share the same kinematic rule signature (or is logged by an anchor RSU).
  4. `estimate_evidence_noise(c)`: Sets $\hat{\epsilon}_c = p_{\text{phys},c} + f_{\text{ref},c}$.
  5. `refresh_reference_evidence(D_ref, new_obs, t, W_ref, rho_ref)`: Every $W_{\text{ref}}$ rounds, replaces $\lfloor \rho_{\text{ref}} n_c \rfloor$ oldest entries in $D_c$ via stratified sampling over newly corroborated observations (preserving approximate i.i.d. diversity).
- **Outputs:** Refreshed $D_{\text{ref}}^t = \{D_c^t\}_{c=1}^C$, per-class support $\{n_c^t\}$, noise estimates $\{\hat{\epsilon}_c\}$.

---

## Module B: Class-Conditioned Validation (`trust/validation.py`)

- **Inputs:** Global model $\theta^t = (\phi^t, \{h_c^t\}_{c=1}^C)$, client updates $\{\Delta_i^t = (\Delta_i^{\phi,t}, \{\Delta_{i,c}^t\})\}_{i=1}^K$, $D_{\text{ref}}^t$, $\{\hat{\epsilon}_c\}$.
- **Parameters:** Target margin $\gamma_c > 0$, confidence $\delta \in (0, 1)$, retention tolerance $\tau_{\text{ret}} > 0$.
- **Operations:**
  1. `compute_n_min(eps_c, gamma_c, K, delta)`:
     If $\hat{\epsilon}_c \ge \gamma_c / 4$, return $+\infty$ (unusable evidence); else return $\left\lceil \frac{32 \ln(2K/\delta)}{(\gamma_c - 4\hat{\epsilon}_c)^2} \right\rceil$.
  2. `compute_per_class_recall(theta, D_c)`: Evaluates one-vs-rest head $h_c$ over $D_c$ to return $\text{Recall}_c(\theta; D_c) \in [0, 1]$.
  3. `compute_confidence_lower_bound(i, c)`:
     - *Active Mode* ($\text{Recall}_c(\theta^t; D_c^t) < 1 - \gamma_c$): $s(i,c) = \text{Recall}_c(\theta^t + \Delta_i^t; D_c^t) - \text{Recall}_c(\theta^t; D_c^t)$.
     - *Retention Mode* ($\text{Recall}_c(\theta^t; D_c^t) \ge 1 - \gamma_c$): $s(i,c) = \text{Recall}_c(\theta^t + \Delta_i^t; D_c^t) - (\text{Recall}_c(\theta^t; D_c^t) - \tau_{\text{ret}})$.
     - Lower bound: $\eta_c = \sqrt{\frac{2\ln(2K/\delta)}{n_c^t}}$, $\hat{s}^t(i,c) = s(i,c) - \eta_c$.
- **Outputs:** $\{\hat{s}^t(i,c)\}$, $\{n_{\min, c}\}$, mode flags $\{\text{is\_retention}_c\}$.

---

## Module C: Trust Estimation (`trust/estimation.py`)

- **Inputs:** $\{\hat{s}^t(i,c)\}$, $\{n_c^t\}$, $\{n_{\min, c}\}$, $\{\hat{\epsilon}_c\}$.
- **Parameters:** Minimum active clients $K_{\min} \ge 1$, conservative fallback mode (`freeze` vs. `median`).
- **Operations:**
  1. `support_aware_gate(c, n_c, n_min, eps_c)`: Returns `VALID` if $n_c^t \ge n_{\min,c}$ and $\hat{\epsilon}_c < \gamma_c / 4$; otherwise returns `INSUFFICIENT_EVIDENCE`.
  2. `compute_class_trust_weights(c)`:
     - Zero-memory per-round gating (no historical EMA carry-over): raw weight $u(i,c) = \max(0, \hat{s}^t(i,c))$.
     - If `VALID` and $\sum_i u(i,c) > 0$: $\alpha(i,c) = \frac{u(i,c)}{\sum_{j=1}^K u(j,c)}$.
     - If `INSUFFICIENT_EVIDENCE` or $\sum_i u(i,c) = 0$: apply fallback (`freeze` head $h_c$ with $\Delta_{\text{agg},c}^t = 0$, or coordinate-wise median across RSUs).
- **Outputs:** Per-head trust matrix $A^t = [\alpha(i,c)]_{K \times C}$, head status flags.

---

## Module D: Trust Aggregation (`federated/aggregation.py`)

- **Inputs:** Client updates $\{\Delta_i^t\}_{i=1}^K$, trust matrix $A^t$, backbone weights $\{w_i^\phi\}$.
- **Operations:**
  1. **Proposed Class-Conditioned Aggregation:**
     - Heads: $\Delta_{\text{agg}, c}^t = \sum_{i=1}^K \alpha(i,c) \Delta_{i,c}^t$ for each $c \in \{1 \dots C\}$.
     - Backbone: $\Delta_{\text{agg}}^{\phi, t} = \sum_{i=1}^K w_i^\phi \Delta_i^{\phi, t}$ where $w_i^\phi = \frac{1}{K}$ (uniform clipped) or $w_i^\phi = \frac{\min_c \alpha(i,c)}{\sum_j \min_c \alpha(j,c)}$ (with fallback $1/K$ if denominator is $0$).
  2. **Global Scalar Baselines:** Implemented in `baselines/` (`FedAvg`, `FLTrust`, `GlobalRep` with EMA $R_i^t = \lambda R_i^{t-1} + (1-\lambda)u_i^t$).
- **Outputs:** Aggregated update $\Delta_{\text{agg}}^t = (\Delta_{\text{agg}}^{\phi,t}, \{\Delta_{\text{agg},c}^t\})$.

---

## Module E: Security and Rollback (`trust/security.py`)

- **Inputs:** Clipped updates, candidate model $\theta_{\text{cand}}^{t+1} = \theta^t + \Delta_{\text{agg}}^t$, anchored best model $\theta^{\text{best}}$, $D_{\text{ref}}^t$, trust matrix $A^t$.
- **Parameters:** Backbone norm clip $\tau$, rollback tolerance $\zeta$, farming alert window $W_{\text{farm}}$.
- **Operations:**
  1. `clip_backbone_update(Delta_i_phi, tau)`: $\Delta_i^\phi \leftarrow \Delta_i^\phi \cdot \min\left(1, \frac{\tau}{\|\Delta_i^\phi\|_2}\right)$.
  2. `anchored_checkpoint_rollback(theta_cand, theta_best, D_ref, zeta)`:
     Compute $R_{\min}(\theta_{\text{cand}}) = \min_{c : \text{VALID}} \text{Recall}_c(\theta_{\text{cand}}; D_c^t)$.
     If $R_{\min}(\theta_{\text{cand}}) < R_{\min}(\theta^{\text{best}}) - \zeta$: **reject** $\phi_{\text{cand}}^{t+1}$ (revert $\theta^{t+1} \leftarrow \theta^{\text{best}}$) and trigger immediate $D_{\text{ref}}$ refresh; else update $\theta^{t+1} \leftarrow \theta_{\text{cand}}^{t+1}$ and if $R_{\min}(\theta^{t+1}) > R_{\min}(\theta^{\text{best}})$, set $\theta^{\text{best}} \leftarrow \theta^{t+1}$.
  3. `detect_trust_farming_events(A_history, t)`: Logs oscillation events where a client switches from $\alpha(i,c) > 0$ to $\hat{s}(i,c) < -\eta_c$ on $c \in S$ across rounds (for telemetry/audit, without re-introducing EMA memory into $\alpha$).
- **Outputs:** Final $\theta^{t+1}$, updated $\theta^{\text{best}}$, security event log (rollbacks, farming detections, recovery rounds).

---

## Explicitly Marked Unresolved Design Decisions (To Resolve in Week 3–4 Pilot)

1. **UD-1 (Non-IID Honest Calibration):** Under extreme Dirichlet non-IID splits, an honest RSU lacking class-$c$ samples may have $s^*(j,c) \approx 0 < \gamma_c$. *Decision needed:* Use **no-harm** gating ($s(i,c) \ge -\tau_{\text{nonIID}}$) or only score RSU $i$ on head $c$ if RSU $i$ had local class-$c$ support.
2. **UD-2 (Tightness of $n_{\min}$):** Hoeffding's factor $32$ can require $>10{,}000$ samples for small $\gamma_c$. *Decision needed:* Evaluate whether **empirical Bernstein** or **soft-margin/loss** bounds can replace recall-indicator Hoeffding while preserving Proposition 2's guarantee.
3. **UD-3 (Backbone Weighting $w_i^\phi$):** Choose between uniform clipped FedAvg ($1/K$) vs. coordinate-wise median vs. $\min_c \alpha(i,c)$ on $\phi$ via pilot ablation.

