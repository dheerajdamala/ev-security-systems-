# Week 4 — Pre-Implementation Decisions (Resolving UD-1, UD-2, UD-3)

**Date:** 30 November 2026  
**Consistent With:** `Week2_Mathematical_Audit.md`, `Week3_Consistency_Audit.md`, `Week3_Algorithm_Specification.md`.

---

## 1. Resolution of Unresolved Decisions

### UD-1: Non-IID Honest Calibration (`trust/validation.py`, `trust/estimation.py`)
- **Issue:** Under non-IID RSU splits, an honest RSU $j$ with zero local samples of class $c$ produces $\Delta_{j,c}^t \approx 0$, yielding $s^*(j,c) \approx 0 < \gamma_c$ and triggering false rejection.
- **Decision:** **Participation-Aware / No-Harm Filtering.** An RSU $i$ is scored on head $h_c$ only if $\|\Delta_{i,c}^t\|_2 > \epsilon_{\text{upd}}$ (`1e-6`). Inactive honest RSUs receive $\alpha(i,c) = 0$ without being counted as rejected/malicious. Active RSUs are scored using Proposition 2-Revised ($\hat{s}(i,c) = s(i,c) - \eta_c$) with retention-mode switching when $\text{Recall}_c(\theta^t; D_c^t) \ge 1 - \gamma_c$.
- **Assumption Requiring Further Verification:** Assumes honest RSUs that *do* hold class-$c$ samples achieve $s^*(j,c) \ge \gamma_c > 0$ during active learning.

### UD-2: Tightness of $n_{\min}(\epsilon_c, \delta)$ (`trust/validation.py`, `trust/estimation.py`)
- **Issue:** Factor-32 Hoeffding $n_{\min}(\epsilon_c, \delta) = \left\lceil \frac{32\ln(2K/\delta)}{(\gamma_c - 4\epsilon_c)^2} \right\rceil$ can exceed rare-class sample counts in small subsets or smoke tests.
- **Decision:** Preserve the **exact factor-32 formula** as the default `support_gate_mode: "strict_hoeffding"`. For small-scale integration/smoke tests only, provide an explicit `support_gate_mode: "smoke_override"` with `min_support_floor` (never used for theoretical validation claims) and log `strict_n_min_satisfied` in every round.

### UD-3: Shared Backbone Weighting $w_i^\phi$ (`federated/aggregation.py`, `trust/security.py`)
- **Issue:** Choice of backbone aggregation rule among uniform clipped ($1/K$), coordinate-wise median, or $\min_c \alpha(i,c)$.
- **Decision:** Default to **`uniform_clipped`** ($w_i^\phi = 1/K$ after L2 clipping $\|\Delta_i^\phi\|_2 \le \tau$), with **`coord_median`** and **`min_alpha`** supported as configurable options. `uniform_clipped` directly satisfies Proposition 3-Revised ($\sum_{i \in B} w_i^\phi \le f$) without zeroing out non-IID honest RSUs that lack some classes, while anchored $\theta^{\text{best}}$ rollback guards against cumulative drift.

---

## 2. Selected Default Parameters

| Parameter | Symbol | Default Value | Module |
| :--- | :--- | :--- | :--- |
| Confidence level | $\delta$ | `0.05` | Module B/C |
| Active recall margin | $\gamma_c$ | `0.15` | Module B |
| Retention tolerance | $\tau_{\text{ret}}$ | `0.02` | Module B |
| Backbone L2 clip | $\tau$ | `1.0` | Module E |
| Anchored rollback tolerance | $\zeta$ | `0.02` | Module E |
| Cross-RSU quorum | $q$ | `2` | Module A |
| Evidence refresh period / fraction | $W_{\text{ref}}, \rho_{\text{ref}}$ | `5`, `0.25` | Module A |
| Physical error / RSU collusion prior | $p_{\text{phys},c}, f_{\text{ref},c}$ | `0.01`, `0.01` | Module A |

