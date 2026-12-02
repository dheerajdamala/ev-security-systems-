# Week 10 — Phase 4: Adaptive Three-State Class-Conditioned Trust

## 1. Pre-Specified Mathematical Formulation ([adaptive_trust.py](file:///E:/final/Week10/src/trust/adaptive_trust.py))

To resolve Week 9's honest-client over-rejection (`hon_acc = 0.09–0.11`) without reopening the `S2_BLINDING` / `S3_TF_REPUTATION` leakage (`0.1333–0.2000`) observed when removing negative gating, we specify a **5-regime / 3-outcome** (`ACCEPT` / `DOWNWEIGHT` / `REJECT`) trust rule prior to Phase 7–9 evaluation.

### 1.1 Evidence Signals
For active client $i$ ($\|\Delta_{i,c}^{\text{ovr}}\|_2 > \epsilon_{\text{upd}}$) and attack class $c \in \{1,\dots,19\}$:
- Sample competing negatives $X_{\text{neg}}$ (50% Normal class `0`, 50% competing attack classes $\{1,\dots,19\} \setminus \{c\}$) from `D_ref`.
- Compute bounded OvR BCE loss gains $z_{\text{pos}}, z_{\text{neg}} \in [-1, 1]$ and Empirical Bernstein radius $r_p$ ($\delta=0.05$).
- Compute balanced score $\bar{b}_{i,c}^{(t)} = \frac{1}{2}(z_{\text{pos}} + z_{\text{neg}})$ and temporal EMA consistency score:
  $$s_{i,c}^{(t)} = \beta s_{i,c}^{(t-1)} + (1-\beta)\bar{b}_{i,c}^{(t)}, \quad \beta = 0.3$$

### 1.2 Five-Regime / Three-Outcome Gate
1. **Low Class Support (`INSUFFICIENT`):** If $n_c < n_{\min} = 8$, assign uniform bounded weight across active clients ($\text{DOWNWEIGHT}$ rather than freezing head $c$).
2. **Strong Negative (`REJECT`):** If $z_{\text{neg}} < -\text{neg\_hard}$ or $z_{\text{pos}} < -\text{neg\_hard}$ ($\text{neg\_hard} = 0.15$), set $w_{i,c} = 0$.
3. **Weak Negative (`DOWNWEIGHT`):** Else if $z_{\text{neg}} < -\text{neg\_soft}$ or $z_{\text{pos}} < -\text{neg\_soft}$ ($\text{neg\_soft} = 0.05$), set $w_{i,c} = w_{\text{weak\_neg}} = 0.02$ (accommodates non-IID boundary shifts when no strong poisoning occurs).
4. **Strong Positive (`ACCEPT`):** Else if $s_{i,c}^{(t)} > \tau_{\text{conf}} r_p$ ($\tau_{\text{conf}} = 0.05$), set $w_{i,c} = (s_{i,c}^{(t)} - \tau_{\text{conf}} r_p) + w_{\text{weak\_pos}}$ ($w_{\text{weak\_pos}} = 0.15$).
5. **Weak Positive / Margin-Insufficient (`ACCEPT` / `DOWNWEIGHT`):** If $s_{i,c}^{(t)} > 0$, set $w_{i,c} = w_{\text{weak\_pos}} = 0.15$; otherwise $w_{i,c} = w_{\text{insuff}} = 0.10$.

Normalize $\alpha_{i,c} = w_{i,c} / \sum_j w_{j,c}$ whenever $\sum_j w_{j,c} > 0$.

## 2. Complexity & Security Limitations
- **Complexity:** $O(K \cdot C_{\text{att}} \cdot |D_{\text{ref},c}|)$ forward passes per round (decoupled head-only evaluation reuses $z_i$ or lightweight head forward).
- **Limitation:** Under `S6_COMBINED`, 20% label noise in `D_ref` increases variance `var_hat`, inflating $r_p$ and shifting borderline clients from Strong Positive to Weak Positive / Insufficient. Furthermore, if a stealthy attacker stays within $[-\text{neg\_hard}, -\text{neg\_soft}]$, it receives $w_{\text{weak\_neg}} = 0.02$ rather than exact zero.
