# Week 2 — Consolidated Theoretical Contributions (N2–N5)

**Scope:** Consolidated, audit-verified formulations of surviving claims N2, N3, N4, and N5 (incorporating all corrections from `Week2_Mathematical_Audit.md`).

---

## Contribution 1 (N3): Separation Between Global Scalar Trust and Class-Conditioned Trust

1. **Formal Problem Statement:** Under coordinated multi-class blinding ($|S| = m \ge 2$, each $i \in B_k$ harms only head $k \in S$ while mimicking honest updates on all $c \neq k$), can any global scalar client weight $w_i$ (independent of $c$) match the worst-class robustness of class-conditioned head weights $w_{i,c}$?
2. **Required Assumptions:** Orthogonal one-vs-rest heads $\{h_c\}_{c=1}^C$ ($C \ge 3$), optimal unit head directions $g_c$, norm clipping $\tau$, and global scalar trust rules based on cosine similarity $\cos(\Delta_i, g) \ge \tau_{\text{cos}}$ (with $\tau_{\text{cos}} \le 1 - \frac{2}{C}$) or ReLU-cosine (FLTrust).
3. **Main Theorem (Theorem 1 / Proposition 1-Revised):** Any such global scalar rule assigns non-zero weight to $B_k$, incurring worst-class error $\Omega\!\left(\frac{f}{|S|}\min(\beta, C-1)\right)$, whereas class-conditioned $\alpha(i,c)$ bounds malicious weight by $O\!\left(\frac{f}{1-f}\left(\epsilon_c + \sqrt{\frac{\log(K/\delta)}{n_c}}\right)\right)$.
4. **Proof:** See `Week2_Mathematical_Audit.md`, §1.
5. **Failure Conditions:** Fails if $C = 2$ and malicious clients boost the non-target class symmetrically (errors cancel in expectation), or if a global rule uses a strict threshold $\tau_{\text{cos}} > \frac{C-1-\beta}{\sqrt{C(C-1+\beta^2)}}$ (which, however, risks rejecting benign non-IID clients in V2X).
6. **Literature Relationship:** Directly extends **FLTrust** (`paper 2.pdf`) and **SecAggAV** (`paper 7.pdf`), which use single scalar client weights, and **FLShield** (IEEE S&P 2024) / **Ma et al.** (`paper1.pdf`), which filter clients globally rather than weighting per head.
7. **Practical V2X Implication:** Prevents adversaries from hiding a lethal blind spot on a rare V2X attack (e.g., *Sudden Appearance* or *Position Falsification*) behind high accuracy on frequent normal/other traffic.

---

## Contribution 2 (N4): Evidence-Quality Sample Complexity Under Class-Specific Label Noise

1. **Formal Problem Statement:** How many noisy reference samples $n_c = |D_c|$ are required per class $c$ so that confidence-weighted recall scoring $\hat{s}(i,c)$ separates honest updates from class-$c$ blinding updates with probability $\ge 1 - \delta$?
2. **Required Assumptions:** $D_c$ drawn i.i.d. from $(1-\epsilon_c)\mathcal{P}_c + \epsilon_c \mathcal{Q}_c$ with $\epsilon_c < \gamma_c / 4$; honest recall gain $s^*(j,c) \ge \gamma_c > 0$ (active phase) or retention mode (converged phase); malicious $s^*(i,c) \le 0$.
3. **Main Theorem (Theorem 2 / Proposition 2-Revised):** For
   $$n_c \ge n_{\min}(\epsilon_c, \delta) = \left\lceil \frac{32 \ln(2K/\delta)}{(\gamma_c - 4\epsilon_c)^2} \right\rceil,$$
   with probability $\ge 1-\delta$, honest false rejection on class $c$ is $0$ and total malicious weight satisfies $\sum_{i \in B} \alpha(i,c) \le \frac{4f\epsilon_c}{(1-f)\gamma_c}$ (or $O\!\left(\frac{f}{1-f}(\epsilon_c + \sqrt{\log(K/\delta)/n_c})\right)$ without lower-bound subtraction).
4. **Proof:** See `Week2_Mathematical_Audit.md`, §2.
5. **Failure Conditions:** Breaks if $\epsilon_c \ge \gamma_c / 4$, if $D_c$ is non-i.i.d./adversarially biased beyond $\epsilon_c$, or if $\gamma_c \to 0$ without switching to retention-mode scoring.
6. **Literature Relationship:** **FLTrust** (`paper 2.pdf`) assumes a clean i.i.d. root dataset $D_0$ and gives only empirical sensitivity ($<100$ samples); **Saminathan et al.** (`paper 5.pdf`) uses a fixed 2,000-sample validation set. Neither derives per-class sample complexity under $\epsilon_c$.
7. **Practical V2X Implication:** Gives an explicit operational rule for when an RSU has enough physical evidence on rare V2X attack classes before trusting per-head updates.

---

## Contribution 3 (N2): Trust-Farming Vulnerability & Necessity of Fresh Per-Round Evidence

1. **Formal Problem Statement:** Can coordinated role-splitting adversaries (`TF-reputation`) and low-support adversaries (`TF-support`) defeat reputation-based and per-class FL defenses?
2. **Required Assumptions:** EMA/historical reputation $R_i^t = \lambda R_i^{t-1} + (1-\lambda)u_i^t$ with $w_i^t = g(R_i^t)$ and no hard instantaneous per-round veto ($u_i^t < \tau_{\text{veto}} \implies w_i^t = 0$).
3. **Main Result (Negative Result + `TF-support` Condition):** Under `TF-reputation`, $M$-group role rotation sustains $R_i^t \ge \lambda(1-\epsilon)$ on attack turns indefinitely, injecting $\Omega(\frac{f}{M}\tau)$ bias. Under `TF-support`, targeting classes with $n_c < n_{\min}(\epsilon_c, \delta)$ allows poisoned updates to pass lower-bound filters.
4. **Proof:** See `Formal_Setup_and_Proofs.md` §5 and `Week2_Mathematical_Audit.md` §4.
5. **Failure Conditions:** Defeated by zero-memory per-round evidence gating ($\alpha(i,c) \propto \max(0, \hat{s}^t(i,c))$) combined with $n_c \ge n_{\min}$ support gating and periodic $D_{\text{ref}}$ refresh.
6. **Literature Relationship:** Extends VANET on-off attacks (`paper 4.pdf`) and contrasts with **PoisonedFL** (`paper 9.pdf`, CVPR 2025), which uses fixed multi-round directional consistency rather than role-splitting.
7. **Practical V2X Implication:** Demonstrates that reputation smoothing across rounds (e.g., Bayesian/EMA reputation in `paper 5.pdf`) is a liability against coordinated RSUs unless gated by fresh per-round evidence.

---

## Contribution 4 (N5 + Anchored Backbone Protection): RSU-Grounded Physical Evidence Trust Root

1. **Consolidation Note:** N5 (RSU physical evidence) and Proposition 3-Revised (norm-clipped backbone + anchored rollback) are consolidated into the **System Architecture** contribution: RSU kinematic/cross-RSU checks (`Week2_RSU_Evidence_Model.md`) supply $D_{\text{ref}}^t$ with bounded noise $\epsilon_c \le p_{\text{phys},c} + f_{\text{ref},c}$, while norm clipping $\tau$ and anchored rollback bound shared-backbone leakage to $2 L_\phi f \tau$ per round and $\zeta + 2\epsilon_c + 2\eta_c$ cumulatively.
2. **Literature Relationship:** Bridges local RSU rule+DL detection (**Park et al.**, `paper 10.pdf`) with V2X FL (**Yakan et al.**, `paper3.pdf`; **Saminathan et al.**, `paper 5.pdf`; **Demir et al.**).

