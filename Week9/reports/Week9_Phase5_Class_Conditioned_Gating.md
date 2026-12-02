# Week 9 — Phase 5: Class-Conditioned Tri-State Trust Gating

## 1. Motivation & Mathematical Critique of Week 7/8 Gating
In Week 8 (`trust_framework.py`), whenever a class $c$ had insufficient validation support (`n_c < n_min`) or zero positive-margin clients (`raw_u.sum() == 0`), the server set $\alpha_{i,c} = 0$ for all clients, freezing head $c$ and conflating **insufficient evidence** with **negative evidence**. Furthermore, `x_neg` only sampled Normal (`class 0`) examples, ignoring competing attack classes $1\dots 19 \setminus \{c\}$.

## 2. Tri-State Evidence Classification ([hybrid_trust.py](file:///E:/final/Week9/src/trust/hybrid_trust.py))
For each attack class $c \in \{1,\dots,19\}$ and active client $i$ ($\|\Delta_{i,c}^{\text{ovr}}\|_2 > \epsilon_{\text{upd}}$):
1. **Competing-class negative sampling:** `x_neg` samples 50% Normal (`class 0`) and 50% competing attack classes ($\{1,\dots,19\} \setminus \{c\}$) from `D_ref`.
2. **Empirical Bernstein bounds:** Computes bounded loss gains $z_{\text{pos}}, z_{\text{neg}} \in [-1, 1]$ and Empirical Bernstein radii $r_p, r_n$ (`delta=0.05`). Let $\bar{b}_{i,c} = \frac{1}{2}(z_{\text{pos}} + z_{\text{neg}})$.
3. **Explicit Tri-State Decision (`hybrid_tri_state`):**
   - `INSUFFICIENT_EVIDENCE` (support-level): If $n_c < n_{\min}$, assign uniform weight over active clients rather than freezing.
   - `NEGATIVE_EVIDENCE`: If $z_{\text{neg}} < -\text{neg\_tol}$ or $z_{\text{pos}} < -\text{neg\_tol}$, reject client $i$ ($\alpha_{i,c} = 0$).
   - `POSITIVE_EVIDENCE`: If $\bar{b}_{i,c} > \tau_{\text{conf}} r_p$ and $z_{\text{neg}} \ge -\text{neg\_tol}$, assign score $u_{i,c} = \bar{b}_{i,c} - \tau_{\text{conf}} r_p$.
   - `INSUFFICIENT_EVIDENCE` (margin-level fallback): If no client achieves positive EB margin ($\sum_i u_{i,c} = 0$) yet non-negative active clients exist, assign uniform weight across **non-negative** active clients (`non_neg`) while still excluding `NEGATIVE_EVIDENCE` clients.

## 3. Compared Gating Variants
- `hybrid_ungated` (`none`): Uniform over active clients.
- `hybrid_hard_w7` (`hard_dual_w7`): Week 7 strict dual gate ($z_p > \tau r_p \land z_n \ge -\tau r_n$), freezes on zero/insufficient.
- `hybrid_soft_w8` (`soft_dual_w8`): Week 8 soft dual gate ($\bar{b} > \tau r_p \land z_n \ge -\text{neg\_tol}$), freezes on zero/insufficient.
- `hybrid_tri_state`: Week 9 tri-state gate with competing-class negatives and non-harmful insufficient-evidence preservation.

