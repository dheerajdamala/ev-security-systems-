# Week 6 — Mathematical Revalidation of Proposition 2

**Original Statement (Proposition 2-Revised):**  
With $n_c \ge n_{\min}(\epsilon_c, \delta) = \left\lceil \frac{32\ln(2K/\delta)}{(\gamma_c - 4\epsilon_c)^2} \right\rceil$, $\eta_c = \sqrt{\frac{2\ln(2K/\delta)}{n_c}}$, and $\hat{s}(i,c) = s(i,c) - \eta_c$, honest clients with $s^*(j,c) \ge \gamma_c$ satisfy $\hat{s}(j,c) \ge \gamma_c/2 > 0$.

---

## 1. Why the Original Translation Failed in Practice
Proposition 2-Revised is **mathematically valid** under its assumption $s^*(j,c) \ge \gamma_c$, **but**:
1. **Per-round discrete recall step $s^*(j,c)$ is much smaller than $\gamma_c = 0.15$** in multi-epoch FL with small learning rates and non-IID splits (often $s^*(j,c) \in [0.02, 0.10]$), and **not** uniform across all honest RSUs.
2. **Coupled backbone drift $\Delta_i^\phi$** violates $s^*(j,c) \ge \gamma_c$ when $\Delta_i^\phi$ is evaluated jointly with $\Delta_{i,c}$ on $D_c$.

## 2. Revalidated Formulation: Decoupled Head Evaluation + Bounded Soft-Loss Scoring
- **Decoupled Head Evaluation:** Evaluate head-$c$ trust using `cand_i = (phi^t + Delta_agg^phi, h_c^t + Delta_{i,c})` (or `(phi^t, h_c^t + Delta_{i,c})`) so non-IID local backbone variance does not corrupt head-$c$ scoring.
- **Bounded Per-Sample Loss Reduction:** Define per-sample bounded score $z_{i,m} = \text{clip}\!\left(\frac{\ell_c(\theta^t; x_m) - \ell_c(\theta^t + \Delta_i; x_m)}{L_{\max}}, -1, 1\right) \in [-1, 1]$.
  - Because $z_{i,m} \in [-1, 1]$ (range $2$), **Hoeffding's inequality and the exact factor-32 $n_{\min}(\epsilon_c, \delta)$ proof of Proposition 2-Revised hold verbatim** for $s_{\text{loss}}(i,c) = \frac{1}{n_c}\sum_m z_{i,m}$, while providing smooth, non-zero per-round gradient signal even when binary recall is stationary!
- **What Remains Valid vs. Changed:** The finite-sample concentration bound $\eta_c$, factor-32 $n_{\min}$, and $O\!\left(\frac{f}{1-f}\left(\epsilon_c + \sqrt{\frac{\log(K/\delta)}{n_c}}\right)\right)$ malicious weight bound remain **100% valid** in terms of normalized bounded loss gain $s_{\text{loss}}^*(i,c)$ (replacing discrete recall gain $s^*(i,c)$).

