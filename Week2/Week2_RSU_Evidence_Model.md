# Week 2 — RSU Physical Evidence Model

**Context:** Constructing, validating, and refreshing the reference evidence set $D_{\text{ref}} = \{D_c\}_{c=1}^C$ from RSU physical/kinematic observations without assuming RSUs are unconditionally trustworthy.  
**Foundational References:** Park et al. (IEEE OJITS 2024, `paper 10.pdf` — CaTch kinematic plausibility/consistency at RSUs); Yakan et al. (`paper3.pdf` — VeReMi-extension 19-class BSM attacks).

---

## 1. Kinematic & Physical Consistency Checks at RSUs

Each Basic Safety Message (BSM) broadcast by vehicle $v$ at time $t$ contains $m_v(t) = (\mathbf{p}_v(t), \mathbf{v}_v(t), \mathbf{a}_v(t), \psi_v(t))$, representing 2D position, velocity, acceleration, and heading. Following the CaTch / RSU rule-based checks in Park et al. (`paper 10.pdf`), an observing RSU $r$ evaluates:

1. **Single-BSM Plausibility Checks ($\Phi_{\text{plaus}}(m_v(t))$):**
   - *Range & Map Plausibility:* $\|\mathbf{p}_v(t) - \mathbf{p}_r\|_2 \le R_{\text{comm}}$ (communication range) and $\mathbf{p}_v(t) \in \mathcal{R}_{\text{road}}$ (on-road geometry).
   - *Physical Bounds:* $\|\mathbf{v}_v(t)\|_2 \le v_{\max}$ and $\|\mathbf{a}_v(t)\|_2 \le a_{\max}$.
2. **Two-BSM Temporal & Kinematic Consistency ($\Phi_{\text{kin}}(m_v(t_1), m_v(t_2))$):**
   Over $\Delta t = t_2 - t_1 \le 3 \Delta t_{\text{beacon}}$ (accommodating packet drops as in `paper 10.pdf`):
   - *Position–Velocity Consistency:*
     $$e_{\text{pv}}(v; t_1, t_2) = \left\| \mathbf{p}_v(t_2) - \mathbf{p}_v(t_1) - \frac{\mathbf{v}_v(t_1) + \mathbf{v}_v(t_2)}{2} \Delta t \right\|_2 \le \tau_{\text{pv}}(\Delta t) + \sigma_{\text{GPS}}.$$
   - *Velocity–Acceleration Consistency:*
     $$e_{\text{va}}(v; t_1, t_2) = \left\| \mathbf{v}_v(t_2) - \mathbf{v}_v(t_1) - \frac{\mathbf{a}_v(t_1) + \mathbf{a}_v(t_2)}{2} \Delta t \right\|_2 \le \tau_{\text{va}}(\Delta t).$$
   - *Beacon Frequency & Sudden Appearance:* $\Delta t \ge \Delta t_{\min}$ and absence of physically impossible jumps.
3. **Cross-RSU Observation Agreement:**
   When a vehicle $v$ traverses overlapping RSU coverage zones $\mathcal{R}(v, t) \subseteq \{1 \dots K\}$, independent RSUs $r_1, r_2 \in \mathcal{R}(v,t)$ log physical-layer metadata (Received Signal Strength / Time-of-Arrival bounding $\hat{\mathbf{p}}_v^{(r)}(t)$). Cross-RSU agreement requires:
   $$\|\hat{\mathbf{p}}_v^{(r_1)}(t) - \hat{\mathbf{p}}_v^{(r_2)}(t)\|_2 \le \tau_{\text{cross}}, \qquad \text{sign}(\text{rule\_flag}_{r_1}) = \text{sign}(\text{rule\_flag}_{r_2}).$$

---

## 2. Physical Verification Errors & Colluding RSU Limitations

**RSU observations are NOT assumed error-free.** Two error sources govern the effective reference noise $\epsilon_c$:

1. **Natural Physical Verification Errors ($\text{FPR}_{\text{phys}}, \text{FNR}_{\text{phys}}$):**
   - *False Positives ($\text{FPR}_{\text{phys}}$):* GPS multipath, urban canyon NLOS, or bursty packet loss ($\Delta t > 3\Delta t_{\text{beacon}}$) can cause benign vehicles to fail $e_{\text{pv}}$ or $e_{\text{va}}$, mislabeling normal traffic as misbehavior class $c$.
   - *False Negatives ($\text{FNR}_{\text{phys}}$):* Stealthy attacks (e.g., *Constant Offset* or *Slow Random Offset* within $\sigma_{\text{GPS}}$) pass kinematic thresholds and are mislabeled as normal ($0$) or confused between similar misbehavior classes $c \leftrightarrow c'$.
2. **Adversarial / Colluding RSU Limitations:**
   - Suppose a fraction $f_{\text{ref}} < 1/2$ of RSUs contributing candidate evidence to $D_{\text{ref}}$ are malicious or colluding.
   - A colluding RSU subset can fabricate BSM logs or flip labels on reported events.
   - **Mitigation via Cross-RSU Quorum & Trimming:** An observation $(x, \tilde{y}_c)$ is admitted to $D_c$ only if either (a) it is corroborated by $\ge q$ independent RSUs ($q \ge 2$ in overlapping zones) or by a server-trusted anchor RSU subset $R_{\text{anchor}}$, **or** (b) its kinematic residual vector falls outside adversarial tampering bounds under cross-RSU consistency.
   - Under independent physical error rate $p_{\text{phys}, c} = \max(\text{FPR}_{\text{phys},c}, \text{FNR}_{\text{phys},c})$ and bounded uncorroborated malicious RSU injection rate $f_{\text{ref}, c}$, the resulting effective label-corruption rate in $D_c$ is bounded by:
     $$\epsilon_c \le p_{\text{phys}, c} + f_{\text{ref}, c} - p_{\text{phys}, c} f_{\text{ref}, c} \le p_{\text{phys}, c} + f_{\text{ref}, c}.$$
   - **Failure Condition:** If $p_{\text{phys}, c} + f_{\text{ref}, c} \ge \gamma_c / 4$, Proposition 2-Revised's condition $\epsilon_c < \gamma_c / 4$ is violated and $D_c$ cannot reliably separate honest from malicious updates.

---

## 3. Construction, Refresh & Integration of $D_{\text{ref}}$

1. **Construction ($D_{\text{ref}}^t = \{D_c^t\}_{c=1}^C$):**
   Each round (or epoch of $E_{\text{ref}}$ rounds), non-colluding/quorum-verified RSUs extract BSM feature windows $x$ and assign pseudo-labels $\tilde{y} \in \{0, 1 \dots C\}$ using deterministic kinematic/plausibility signatures (e.g., $\tilde{y} = c_{\text{const\_pos}}$ if $\Phi_{\text{plaus}}$ passes but $e_{\text{pv}} > \tau_{\text{pv}}$ with zero velocity change; $\tilde{y} = c_{\text{freq}}$ if $\Delta t < \Delta t_{\min}$).
2. **Support-Aware Quality Gate:**
   Before using $D_c^t$ for head-$c$ trust scoring, the server checks $n_c^t = |D_c^t|$ against $n_{\min}(\epsilon_c, \delta)$ (Proposition 2-Revised):
   - If $n_c^t \ge n_{\min}(\epsilon_c, \delta)$: compute $\hat{s}^t(i,c) = s^t(i,c) - \sqrt{\frac{2\ln(2K/\delta)}{n_c^t}}$ and aggregate head $h_c$ with $\alpha(i,c) \propto \max(0, \hat{s}^t(i,c))$.
   - If $n_c^t < n_{\min}(\epsilon_c, \delta)$ (low-support / `TF-support` risk): **freeze or conservative-clip** head $h_c$ (e.g., fall back to anchored rollback check / coordinate-wise median across RSUs) until $D_c$ is replenished.
3. **Sliding-Window Evidence Refresh:**
   To defeat **Evidence-Reuse / L3-Leak** attacks, $D_{\text{ref}}^t$ is refreshed every $W_{\text{ref}}$ rounds by replacing a fraction $\rho_{\text{ref}} \in (0, 1]$ of $D_c^t$ with newly observed, quorum-verified RSU physical evidence, while keeping $D_{\text{ref}}^t$ hidden from clients.

