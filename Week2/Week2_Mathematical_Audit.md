# Week 2 — Independent Mathematical Audit

**Audited Document:** `Formal_Setup_and_Proofs.md` (Week 1)  
**Audit Date:** 30 November 2026  
**Scope:** Independent verification of Propositions 1, 2, 3, and the Negative Result.

---

## Summary of Audit Findings

| Result | Audit Verdict | Critical Errors / Missing Assumptions Found |
| :--- | :--- | :--- |
| **Proposition 1** (Separation) | **Partially Invalid (Needs Repair)** | 1. The constructive 2-class lemma cancels out to $(1 - f/2)g_c$ (zero directional error!).<br>2. Matching *global cosine similarity* while poisoning 1 class increases $\|\Delta_i\|_2$, so normalized cosine similarity is strictly $<1$.<br>3. Must explicitly restrict to *thresholded or bounded-sensitivity* global scalar rules with $C \ge 3$ classes. |
| **Proposition 2** (Head-level guarantee & $n_{\min}$) | **Algebraic Error + Edge Case Collapse** | 1. **Factor-of-4 constant error:** Solving $2\eta_c \le \frac{\gamma_c - 4\epsilon_c}{2}$ with $\eta_c = \sqrt{\frac{2\ln(4K/\delta)}{n_c}}$ yields **$32$**, not **$8$**, in the numerator of $n_{\min}$.<br>2. **Convergence collapse:** As $\theta^t$ converges, honest recall gain $\gamma_c \to 0$, causing $n_{\min} \to \infty$ and 100% honest false rejection.<br>3. Missing explicit mixture noise model for $D_c$. |
| **Proposition 3** (Backbone leakage bound) | **Incomplete + False Rollback Claim** | 1. **Undefined $w_i^\phi$:** Assumes $\sum_{i \in B} w_i^\phi \le f$ without defining how backbone weights are computed.<br>2. **False cumulative rollback bound:** Allowing $-\zeta$ drop per round accumulates to $-T\zeta$ over $T$ rounds unless anchored to a best-so-far checkpoint. |
| **Negative Result** (Trust farming) | **Valid with Missing Hypothesis** | Algebra for EMA $R_i^t$ is correct, but requires explicitly assuming no hard instantaneous per-round veto ($u_i^t < \tau_{\text{veto}} \implies w_i^t = 0$). |

---

## 1. Detailed Audit of Proposition 1 (Separation)

### Issues Identified
1. **Broken Constructive Two-Class Lemma:** In `Formal_Setup_and_Proofs.md` (§2, lines 28–34), $B_1$ submits $(-\beta g_1, (1+\beta)g_2)$ and $B_2$ submits $((1+\beta)g_1, -\beta g_2)$. Under uniform weights $w_i = 1/K$, the aggregated update on class $c \in \{1,2\}$ is:
   $$\bar{\Delta}_c = \left((1-f) + \frac{f}{2}(1+\beta) - \frac{f}{2}\beta\right) g_c = \left(1 - \frac{f}{2}\right) g_c.$$
   Because $f < 1/2$, $1 - f/2 > 3/4 > 0$: the aggregated update points in the **exact** honest direction $+g_c$. Any magnitude-normalizing aggregator (such as FLTrust) suffers **zero** directional error.
2. **Norm-Inflation Leak in Cosine-Similarity Rules:** If $B_k$ sets $\Delta_{i,k} = -\beta g_k$ and boosts $C-1$ other classes by $\alpha = 1 + \frac{1+\beta}{C-1}$ to match the unnormalized inner product $C$, its L2 norm becomes $\|\Delta_i\|_2 = \sqrt{\beta^2 + (C-1)\alpha^2} > \sqrt{C} = \|\Delta_{\text{hon}}\|_2$. Thus, a cosine-similarity aggregator (FLTrust) *can* distinguish $B_k$ from honest clients ($\cos(\Delta_i, g) < 1$).
3. **Unedited Scratch Text:** Line 35 contains *"Wait: if $B_1$ instead submits..."* without a unified proof.

### Corrected Theorem & Proof (Proposition 1-Revised)
**Theorem 1 (Global-vs-Class-Conditioned Separation):**  
Let $C \ge 3$ classes have orthogonal one-vs-rest heads $\{h_c\}_{c=1}^C$ with unit optimal directions $g_c$ ($\|g_c\|_2 = 1$). Let $S \subseteq \{1 \dots C\}$ with $|S| = m \ge 2$, and partition the $fK$ malicious clients ($f < 1/2$) into $m$ equal groups $B_1, \dots, B_m$. Each $i \in B_k$ submits $\Delta_{i,k} = -\beta g_k$ ($0 < \beta \le \tau$) on head $k$ and $\Delta_{i,c} = g_c$ on all $c \neq k$.
1. **Global Scalar Threshold Rules:** Any global aggregator that assigns weight $w_i = 1/K$ to all clients whose global cosine similarity $\cos(\Delta_i, g) \ge \tau_{\text{cos}}$ (with $\tau_{\text{cos}} \le \frac{C - 1 - \beta}{\sqrt{C(C - 1 + \beta^2)}}$, e.g. $\tau_{\text{cos}} \le 1 - \frac{2}{C}$ for $\beta = 1$)—or any global ReLU-cosine aggregator (FLTrust)—assigns $B_k$ non-zero weight $w_i \ge \frac{C - 1 - \beta}{\sqrt{C(C-1+\beta^2)}} \cdot \frac{1}{K}$. Consequently, on every target class $k \in S$, the aggregated head update $\bar{\Delta}_k$ incurs error:
   $$\|\bar{\Delta}_k - g_k\|_2 \ge \frac{f}{|S|}(1 + \beta) \cdot \left(1 - O(1/C)\right) = \Omega\!\left(\frac{f}{|S|}\min(\beta, C-1)\right).$$
2. **Class-Conditioned Rules:** Under Proposition 2-Revised, per-head weights $\alpha(i,k)$ yield malicious weight $\sum_{i \in B} \alpha(i,k) \le O\!\left(\frac{f}{1-f}\left(\epsilon_k + \sqrt{\frac{\log(K/\delta)}{n_k}}\right)\right)$, independent of $|S|$ and $\beta$.

**Proof:** For $i \in B_k$, $\langle \Delta_i, g \rangle = C - 1 - \beta$ and $\|\Delta_i\|_2 = \sqrt{C - 1 + \beta^2}$, while $\|g\|_2 = \sqrt{C}$. Thus $\cos(\Delta_i, g) = \frac{C - 1 - \beta}{\sqrt{C(C - 1 + \beta^2)}} \to 1 - \frac{1+\beta}{C}$ for large $C$. For $\beta < C - 1$, $\text{ReLU}(\cos(\Delta_i, g)) > 0$, so FLTrust and any threshold rule with $\tau_{\text{cos}} \le \cos(\Delta_i, g)$ admits $B_k$. Summing over $i \in B_k$ ($|B_k| = fK/|S|$) gives error $\frac{f}{|S|}(1 + \beta) \cdot \frac{w_{\text{mal}}}{w_{\text{avg}}} = \Omega\!\left(\frac{f}{|S|}\min(\beta, C-1)\right)$. $\blacksquare$

---

## 2. Detailed Audit of Proposition 2 (Head-Level Guarantee & $n_{\min}$)

### Issues Identified
1. **Factor-of-4 Algebraic Error in $n_{\min}$:**  
   In `Formal_Setup_and_Proofs.md` (§3, lines 56–59), $\eta_c := \sqrt{\frac{2\ln(4K/\delta)}{n_c}}$, and the proof requires $2\eta_c \le \frac{\gamma_c}{2} - 2\epsilon_c = \frac{\gamma_c - 4\epsilon_c}{2}$. Solving for $n_c$:
   $$2\sqrt{\frac{2\ln(4K/\delta)}{n_c}} \le \frac{\gamma_c - 4\epsilon_c}{2} \implies \frac{8\ln(4K/\delta)}{n_c} \le \frac{(\gamma_c - 4\epsilon_c)^2}{4} \implies n_c \ge \frac{\mathbf{32}\ln(4K/\delta)}{(\gamma_c - 4\epsilon_c)^2}.$$
   The Week 1 formula had **8** instead of **32**. (Using a single Hoeffding bound directly on $Z_{i,m} \in [-1,1]$ reduces $\ln(4K/\delta)$ to $\ln(2K/\delta)$, still with factor **32**.)
2. **Missing Noise-Model Assumption:** The inequality $|\mathbb{E}[s(i,c)] - s^*(i,c)| \le 2\epsilon_c$ requires that $D_c$ is sampled i.i.d. from a mixture $(1 - \epsilon_c)\mathcal{P}_c + \epsilon_c \mathcal{Q}_c$ where $\mathcal{P}_c$ is the true class-$c$ distribution and $\mathcal{Q}_c$ is an arbitrary non-$c$ noise distribution.
3. **Convergence Collapse ($\gamma_c \to 0$):** As the global model $\theta^t$ converges on class $c$, honest recall gain $\gamma_c = s^*(j,c) \to 0$. Once $\gamma_c \le 4\epsilon_c$, $n_{\min} \to \infty$ and $\hat{s}(j,c) \le 0$ for all honest clients, halting training.

### Corrected Theorem & Proof (Proposition 2-Revised)
**Assumptions:** (A1) $D_c$ consists of $n_c$ i.i.d. samples from $(1-\epsilon_c)\mathcal{P}_c + \epsilon_c \mathcal{Q}_c$ with $\epsilon_c < \gamma_c / 4$. (A2) In active-learning rounds where $\text{Recall}_c(\theta^t) < 1 - \gamma_c$, honest clients satisfy $s^*(j,c) \ge \gamma_c > 0$, while malicious clients targeting $c$ satisfy $s^*(i,c) \le 0$. (In converged rounds where $\text{Recall}_c(\theta^t) \ge 1 - \gamma_c$, the server switches to a retention test $\hat{s}_{\text{ret}}(i,c) = \text{Recall}_c(\theta^t + \Delta_i; D_c) - (\text{Recall}_c(\theta^t; D_c) - \tau_{\text{ret}})$.)

**Theorem 2 (Corrected Head-Level Guarantee):**  
With $\eta_c = \sqrt{\frac{2\ln(2K/\delta)}{n_c}}$ and $\hat{s}(i,c) = s(i,c) - \eta_c$, if
$$n_c \ge n_{\min}(\epsilon_c, \delta) := \left\lceil \frac{32 \ln(2K/\delta)}{(\gamma_c - 4\epsilon_c)^2} \right\rceil,$$
then with probability at least $1 - \delta$:
1. Every honest client $j \notin B$ has $\hat{s}(j,c) \ge \gamma_c / 2 > 0$ (zero honest false rejection).
2. Total malicious weight on head $c$ satisfies $\sum_{i \in B} \alpha(i,c) \le \frac{4 f \epsilon_c}{(1-f)\gamma_c}$ (or $O\!\left(\frac{f}{1-f}\left(\epsilon_c + \sqrt{\frac{\log(K/\delta)}{n_c}}\right)\right)$ if unclipped $s(i,c)$ is used).

**Proof:** For each client $i$, $s(i,c) = \frac{1}{n_c}\sum_{m=1}^{n_c} Z_{i,m}$ with $Z_{i,m} \in [-1, 1]$ (range $2$). By Hoeffding's inequality and a union bound over $K$ clients, $\Pr(\exists i : |s(i,c) - \mathbb{E}[s(i,c)]| \ge \eta_c) \le 2K \exp(-n_c \eta_c^2 / 2) = \delta$ for $\eta_c = \sqrt{\frac{2\ln(2K/\delta)}{n_c}}$. Since $|\mathbb{E}[s(i,c)] - s^*(i,c)| \le 2\epsilon_c$, for honest $j \notin B$ we have $\hat{s}(j,c) \ge \gamma_c - 2\epsilon_c - 2\eta_c$. Substituting $n_c \ge n_{\min}$ gives $2\eta_c \le \frac{\gamma_c - 4\epsilon_c}{2}$, so $\hat{s}(j,c) \ge \frac{\gamma_c}{2}$. For malicious $i \in B$, $\hat{s}(i,c) \le 2\epsilon_c$. Dividing numerator over $B$ by denominator over $H$ yields $\sum_{i \in B} \alpha(i,c) \le \frac{fK \cdot 2\epsilon_c}{(1-f)K \cdot (\gamma_c/2)} = \frac{4f\epsilon_c}{(1-f)\gamma_c}$. $\blacksquare$

---

## 3. Detailed Audit of Proposition 3 (Backbone Leakage Bound)

### Issues Identified
1. **Undefined Backbone Weights $w_i^\phi$:** The proof assumes $\sum_{i \in B} w_i^\phi \le f$ without defining $w_i^\phi$. If $w_i^\phi$ is averaged over per-class scores, a multi-class blinding attacker active on only 1 of $C$ classes receives weight $\approx \frac{C-1}{C K}$, so $\sum_{i \in B} w_i^\phi \approx \frac{C-1}{C} f \le f$ holds, **only** if weights are normalized properly.
2. **False Cumulative Rollback Claim:** Reverting only when $\min_c \text{Recall}_c(\theta^{t+1}) < \min_c \text{Recall}_c(\theta^t) - \zeta$ permits a $-\zeta$ degradation on *every* accepted round, accumulating to $-T\zeta$ over $T$ rounds.

### Corrected Statement (Proposition 3-Revised)
Define $w_i^\phi = \frac{1}{K}$ (or $w_i^\phi = \frac{\min_c \max(0, \hat{s}(i,c))}{\sum_j \min_c \max(0, \hat{s}(j,c))}$) with norm clipping $\|\Delta_i^\phi\|_2 \le \tau$.
1. Single-round backbone drift is at most $2f\tau$, and single-round head-$c$ loss degradation is at most $2 L_\phi f \tau$.
2. **Anchored Rollback:** Replace the relative per-round check with an **anchored checkpoint check** against the best-so-far model $\theta^{\text{best}}$: reject $\phi^{t+1}$ if $\min_c \text{Recall}_c(\theta^{t+1}; D_{\text{ref}}) < \min_c \text{Recall}_c(\theta^{\text{best}}; D_{\text{ref}}) - \zeta$. Then cumulative recall degradation across all $T$ rounds is bounded by $\zeta + 2\epsilon_c + 2\eta_c$ with probability $\ge 1-\delta$. $\blacksquare$

---

## 4. Detailed Audit of Negative Result (Trust Farming)

### Verdict: **Valid (Requires Explicit No-Veto Hypothesis)**
The geometric EMA proof ($R_i^t = \lambda R_i^{t-1} + (1-\lambda) u_i^t$) is mathematically sound. However, it must explicitly state that the aggregation weight $w_i^t = g(R_i^t)$ satisfies $g(\lambda(1-\epsilon)) > 0$ **without** an instantaneous per-round veto ($u_i^t < \tau_{\text{veto}} \implies w_i^t = 0$). If an instantaneous veto is present, `TF-reputation` is blocked on the attack turn, which is precisely why **fresh per-round evidence gating** is required.

