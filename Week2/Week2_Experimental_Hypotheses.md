# Week 2 — Falsifiable Experimental Hypotheses

**Context:** Translating consolidated theoretical contributions (N2–N5) into falsifiable, quantitatively testable experimental hypotheses.

---

## Hypothesis H1 (Global vs. Class-Conditioned Separation — N3)
- **Statement:** Under coordinated multi-class blinding ($|S| \ge 2$, $f \in [0.2, 0.4]$, each $i \in B_k$ harming only class $k \in S$), global scalar trust aggregators (`FLTrust`, global reputation-based FL) suffer a statistically significant drop in worst-class recall ($\min_{c \in S} \text{Recall}_c$) compared to class-conditioned per-head trust aggregation ($\alpha(i,c)$), while maintaining similar overall accuracy ($|\text{Acc} - \text{Acc}_{\text{clean}}| \le \delta_{\text{stealth}}$).
- **Independent Variables (IV):** Aggregation rule (`FLTrust`, `FedAvg`, Global Reputation, Class-Conditioned Trust); target set size $|S| \in \{2, 4, 6\}$; malicious fraction $f \in \{0.1, 0.2, 0.3, 0.4\}$.
- **Dependent Variables (DV):** Worst-class recall ($\min_{c \in \{1..C\}} \text{Recall}_c(\theta^T)$), Attack Success Rate ($\text{ASR} = 1 - \min_{c \in S}\text{Recall}_c$), overall accuracy.
- **Controlled Variables (CV):** Model architecture $(\phi, \{h_c\})$, $K$ clients, $T$ rounds, non-IID Dirichlet $\alpha_{\text{Dir}}$, clipping norm $\tau$, clean $D_{\text{ref}}$ with $n_c \ge n_{\min}$.
- **Falsification Criterion:** H1 is **falsified** if `FLTrust` or Global Reputation achieves worst-class recall within $\le 2\%$ of Class-Conditioned Trust across $|S| \ge 4, f \ge 0.3$ (at $p < 0.05$).

---

## Hypothesis H2 (Trust Farming vs. Reputation Without Evidence Refresh — N2)
- **Statement:** Against defenses that accumulate historical reputation without instantaneous per-round evidence gating (EMA reputation, `BaFFLe`-style round-history, `Saminathan et al.`-style Bayesian reputation), coordinated role-splitting trust farming (`TF-reputation`, $M \in \{2, 4\}$ groups) reduces worst-class recall significantly more than static-role poisoning at the same $f$, whereas zero-memory per-round evidence gating with $D_{\text{ref}}$ refresh blocks `TF-reputation`.
- **IV:** Reputation memory $\lambda \in \{0.0, 0.5, 0.8, 0.9\}$; attack strategy (Static vs. `TF-reputation` with rotation period $m \in \{1, 3, 5\}$); evidence refresh interval $W_{\text{ref}}$.
- **DV:** Worst-class recall, Trust Estimation Error ($\|\hat{\alpha}_c - \alpha_c^*\|_1$), Recovery rounds after evidence refresh.
- **CV:** $f = 0.3$, $|S| = 4$, $n_c \ge n_{\min}$, L3 white-box adversary.
- **Falsification Criterion:** H2 is **falsified** if `TF-reputation` ($\lambda \ge 0.8$) produces no statistically significant worst-class recall degradation over static-role poisoning, or if zero-memory per-round gating fails to recover within $W_{\text{ref}}$ rounds.

---

## Hypothesis H3 (RSU-Grounded Physical Evidence Resistance — N5)
- **Statement:** Using RSU kinematic/cross-RSU corroborated physical evidence ($D_{\text{ref}}^{\text{phys}}$ with quorum $q \ge 2$) as the FL trust root yields higher worst-class recall and lower trust estimation error under coordinated malicious participation ($f \le 0.4$, $f_{\text{ref}} \le 0.2$) than ungrounded/self-reported validation (`FLShield` client-side LIPC, `BaFFLe` client feedback) and uncorroborated single-RSU evidence ($q = 1$).
- **IV:** Trust root source (None/`FedAvg`, Client-side validation `FLShield`/`BaFFLe`, Single-RSU $q=1$, Quorum-RSU $q=2$, Oracle clean $D_{\text{ref}}$); $f_{\text{ref}} \in \{0.0, 0.1, 0.2, 0.3\}$.
- **DV:** Worst-class recall, Macro-F1, Honest False Rejection Rate (FPR of trust filter), Trust Estimation Error.
- **CV:** VeReMi-extension 19-class dataset, $f = 0.3$, combined physical-evidence manipulation + multi-class blinding.
- **Falsification Criterion:** H3 is **falsified** if Quorum-RSU $D_{\text{ref}}^{\text{phys}}$ fails to outperform client-side validation (`FLShield`/`BaFFLe`) under $f_{\text{ref}} = 0.2$ or collapses before the theoretical threshold $p_{\text{phys},c} + f_{\text{ref},c} \ge \gamma_c / 4$.

---

## Hypothesis H4 (Evidence-Quality-Aware Validation Under Label Noise — N4)
- **Statement:** Enforcing the sample-complexity and noise-aware lower bound $\hat{s}(i,c) = s(i,c) - \sqrt{\frac{2\ln(2K/\delta)}{n_c}}$ with support gating ($n_c \ge n_{\min}(\epsilon_c, \delta)$) achieves higher worst-class recall and lower honest false rejection than uncalibrated per-class validation (`FLShield`, raw $s(i,c)$) under class-specific label noise $\epsilon_c \in [0.05, 0.20]$ and `TF-support` attacks.
- **IV:** Per-class support $n_c \in \{10, 25, 50, 100, 250\}$; class-specific noise $\epsilon_c \in \{0.0, 0.05, 0.10, 0.15, 0.25\}$; confidence-bound gating (On vs. Off).
- **DV:** Worst-class recall, Honest False Rejection Rate ($\rho_{\text{FPR}}$), Malicious Weight Leakage ($\sum_{i \in B} \alpha(i,c)$).
- **CV:** $K = 20$ RSUs, $f = 0.3$, `TF-support` attack targeting low-$n_c$ classes.
- **Falsification Criterion:** H4 is **falsified** if support-gated $\hat{s}(i,c)$ does not reduce malicious weight leakage when $n_c < n_{\min}$ or causes honest false rejection $> \rho_{\text{FPR}}$ when $n_c \ge n_{\min}, \epsilon_c < \gamma_c/4$.

---

## Hypothesis H5 (Imbalanced V2X Attack Distributions — N1/N6)
- **Statement:** Under realistic imbalanced V2X attack distributions (e.g., VeReMi-extension where rare attacks constitute $<2\%$ of BSMs), class-conditioned one-vs-rest aggregation achieves higher Macro-F1 and worst-class recall than global trust aggregation (`FLTrust`, Global Reputation) without sacrificing normal-class precision.
- **IV:** Class imbalance ratio (Uniform vs. Natural VeReMi-extension long-tail); Aggregation method.
- **DV:** Macro-F1, Per-class Precision & Recall, Worst-class Recall, Normal-class FPR.
- **CV:** Clean + $f = 0.25$ multi-class blinding, non-IID RSU partitioning ($\alpha_{\text{Dir}} = 0.5$).
- **Falsification Criterion:** H5 is **falsified** if Macro-F1 and worst-class recall of class-conditioned aggregation are statistically indistinguishable ($p \ge 0.05$) from `FLTrust` on natural VeReMi-extension.

