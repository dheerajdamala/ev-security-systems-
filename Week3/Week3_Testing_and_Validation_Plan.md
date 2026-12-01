# Week 3 — Testing and Validation Plan

**Framework:** `pytest` (CPU/GPU-agnostic deterministic unit & property tests with fixed seeds).

---

## 1. Unit & Mathematical Property Tests (All 12 Required Components)

| # | Component Under Test | Test Cases & Mathematical Properties Verified |
| :--- | :--- | :--- |
| 1 | **Class-conditioned trust** | Verify $\alpha(i,c) \in [0,1]$, $\sum_i \alpha(i,c) = 1$ (when `VALID`), and that poisoning head $k$ sets $\alpha(i,k) = 0$ without zeroing $\alpha(i, c' \neq k)$. |
| 2 | **Global trust calculations** | Verify `FLTrust` ReLU-cosine & magnitude normalization; verify `GlobalRep` EMA $R_i^t = \lambda R_i^{t-1} + (1-\lambda)u_i^t$ matches closed-form $1 - \lambda^t$ for $u_i^t = 1$. |
| 3 | **Evidence-quality estimation** | Verify $\hat{\epsilon}_c = p_{\text{phys},c} + f_{\text{ref},c}$ and monotonic increase of $n_{\min}$ as $\hat{\epsilon}_c \to \gamma_c / 4$. |
| 4 | **Sample-complexity conditions** | Assert exact **factor-32** formula $\left\lceil \frac{32\ln(2K/\delta)}{(\gamma_c - 4\epsilon_c)^2} \right\rceil$; edge case $\epsilon_c \ge \gamma_c / 4 \implies n_{\min} = +\infty$ and `INSUFFICIENT_EVIDENCE`. |
| 5 | **Retention-mode switching** | When $\text{Recall}_c(\theta^t; D_c^t) \ge 1 - \gamma_c$, verify switch to retention scoring prevents 100% honest false rejection when true gain is $0$. |
| 6 | **Physical evidence aggregation** | Verify CaTch checks ($e_{\text{pv}}, e_{\text{va}}$, $R_{\text{comm}}$, $v_{\max}$) flag synthetic constant-position and sudden-appearance BSMs while passing noisy normal BSMs within $\sigma_{\text{GPS}}$. |
| 7 | **Cross-RSU quorum** | Verify $q=2$ rejects single-RSU fabricated observations ($f_{\text{ref}} < 1/2$) and admits observations corroborated by $\ge 2$ RSUs within $\tau_{\text{cross}}$. |
| 8 | **Trust-farming detection** | Verify telemetry logs oscillation when client $i$ transitions from $\alpha(i,c) > 0$ to $\hat{s}(i,c) < -\eta_c$, and verify zero-memory $\alpha(i,c)$ immediately drops to $0$ on the attack turn. |
| 9 | **Norm clipping** | Verify $\|\text{ClipL2}(\Delta_i^\phi, \tau)\|_2 \le \tau + 10^{-7}$ for $\tau \in \{0.1, 1.0, 5.0\}$ and zero-vector edge case ($\|\Delta_i^\phi\|_2 = 0$). |
| 10 | **Anchored checkpoint rollback** | Verify $\theta_{\text{cand}}$ is rejected and $\theta^{t+1} \leftarrow \theta^{\text{best}}$ when $R_{\min}(\theta_{\text{cand}}) < R_{\min}(\theta^{\text{best}}) - \zeta$, and verify $\theta^{\text{best}}$ never degrades across $T$ rounds. |
| 11 | **Evidence refresh** | Verify `refresh_reference_evidence` replaces $\lfloor \rho_{\text{ref}} n_c \rfloor$ entries every $W_{\text{ref}}$ rounds (and on rollback), maintaining $|D_c^t| = n_c$ and disjointness from test IDs. |
| 12 | **Malicious RSU coordination** | Verify S2 partitions $B$ evenly across $S$, S3 rotates $M$ groups every $m$ rounds, and S1–S7 produce deterministic outputs under fixed `seed`. |

---

## 2. Adversarial Edge Cases
- **Zero-denominator guard:** All clients have $\hat{s}(i,c) \le 0 \implies$ head $h_c$ freezes ($\Delta_{\text{agg},c}^t = 0$) without `NaN`/`ZeroDivisionError`.
- **Train/Test/D_ref Leakage Assertion:** Automated test asserting `set(train_vehicle_ids).isdisjoint(test_vehicle_ids)` and `set(d_ref_vehicle_ids).isdisjoint(test_vehicle_ids)`.

