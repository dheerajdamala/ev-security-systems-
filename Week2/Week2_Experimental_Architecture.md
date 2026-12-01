# Week 2 — Experimental Architecture & Evaluation Plan

**Context:** Complete experimental design for validating H1–H5 prior to implementation.

---

## 1. Baselines (Technically Meaningful Selection)

| Baseline | Type | Why Included | Key Limitation Tested |
| :--- | :--- | :--- | :--- |
| **FedAvg** | Non-robust FL | Lower bound under poisoning; clean upper bound. | Vulnerable to all poisoning attacks. |
| **FLTrust** (`paper 2.pdf`) | Global scalar trust + root $D_0$ | Closest global trust-bootstrapping baseline. | Vulnerable to multi-class blinding (H1, H5). |
| **FLShield** (S&P 2024) | Per-class LIPC client validation | Closest per-class validation baseline. | Client-side validation + global filtering; vulnerable to `TF-support`/collusion (H3, H4). |
| **BaFFLe** (ICDCS 2021) | Per-class feedback validation | Classic per-class round-feedback baseline. | Vulnerable to malicious feedback & role-splitting (H2, H3). |
| **Global Reputation FL** | EMA $R_i^t = \lambda R_i^{t-1} + (1-\lambda)u_i^t$ | Tests historical reputation smoothing (cf. `paper 5.pdf`). | Defeated by `TF-reputation` without refresh (H2). |
| **LFighter / Output Clustering** (`paper1.pdf`) | Class-wise output gradient clustering | Closest multi-label defense from 2025 corpus. | No $D_{\text{ref}}$ trust root; tested on multi-class blinding & L2/L3 poisoning. |
| **Class-Conditioned RSU Trust (Ours)** | Per-head $\alpha(i,c)$ + $D_{\text{ref}}^{\text{phys}}$ + $n_{\min}$ gate + anchored rollback | Proposed framework. | Tested across all H1–H5 and failure regimes ($\epsilon_c \ge \gamma_c/4$). |

*(Note: `Park et al.` `paper 10.pdf` is used as the RSU kinematic rule-check module constructing $D_{\text{ref}}^{\text{phys}}$, not as an FL aggregation baseline.)*

---

## 2. Datasets & Non-IID Partitioning

1. **Primary Dataset — VeReMi-Extension (`paper3.pdf`, `Demir et al.`):**
   - 19 V2X misbehavior classes + normal class (20 classes total, $C = 19$): position/velocity/acceleration falsification, constant/random offsets, sudden appearance, DoS/disruptive/sybil-like BSM anomalies.
   - Partitioned across $K = 20$ RSUs (geographical road-segment split + Dirichlet $\alpha_{\text{Dir}} \in \{0.3, 0.5, 1.0\}$ for non-IID heterogeneity).
2. **Secondary Validation Dataset — CICIDS-2017 / NSL-KDD (cf. `paper1.pdf`):**
   - Used *only* to verify domain-agnostic theoretical claims (H1, H2, H4) on multi-class tabular intrusion detection ($C \ge 4$) outside V2X kinematics.
3. **Model Architecture:**
   - Shared MLP/1D-CNN/Bi-LSTM backbone $\phi$ (matching BSM sequence features in `paper 10.pdf` / `paper3.pdf`) + $C$ decoupled one-vs-rest linear/MLP heads $\{h_c\}_{c=1}^C$.

---

## 3. Attack Scenarios Matrix

| Scenario | Threat Level | Malicious Ratio $f$ | Description |
| :--- | :--- | :--- | :--- |
| **S1: Single Malicious RSU** | L1 / L2 | $1/K$ ($0.05$) | Baseline sanity check for false-positive & single-node isolation. |
| **S2: Coordinated Multi-Class Blinding** | L2 / L3 | $0.2, 0.3, 0.4$ | Partition $B$ across $S$ ($|S| \in \{2,4,6\}$); each $B_k$ blinds head $k$ while mimicking honest updates on $c \neq k$. |
| **S3: Trust Farming (`TF-reputation`)** | L3 | $0.3, 0.4$ | $M \in \{2,4\}$ rotating groups; builders earn $R_i^t \to 1-\epsilon$ while spenders poison $S$. |
| **S4: Support Starvation (`TF-support`)** | L3 | $0.3$ | Target rare VeReMi classes with $n_c < n_{\min}(\epsilon_c, \delta)$ to bypass confidence lower bounds. |
| **S5: Class-Specific Label Noise** | Environmental + L1 | $f_{\text{ref}} \in [0, 0.3]$ | Inject $\epsilon_c \in \{0.05, 0.10, 0.15, 0.25\}$ into $D_c$ to test Proposition 2-Revised breakdown. |
| **S6: Combined Physical + FL Poisoning** | L3-Leak | $f=0.3, f_{\text{ref}}=0.2$ | Simultaneous `TF-reputation` + colluding RSU $D_{\text{ref}}$ tampering + partial $D_{\text{ref}}$ leak ($\rho_{\text{leak}} = 0.25$), testing quorum $q=2$ and refresh $W_{\text{ref}}$. |
| **S7: PoisonedFL (`paper 9.pdf`)** | L2 | $0.2, 0.3$ | Multi-round directional consistency attack baseline. |

---

## 4. Experimental Configurations & Hyperparameters

- **Clients & Rounds:** $K = 20$ RSUs (plus scalability sweep $K \in \{10, 20, 50\}$), $T = 100$ communication rounds, local epochs $E = 3$, batch size $64$, Adam/SGD with LR $10^{-3}$.
- **Defense Parameters:** Norm clip $\tau = 1.0$, confidence $\delta = 0.05$, rollback tolerance $\zeta = 0.02$, evidence refresh period $W_{\text{ref}} \in \{5, 10, \infty\}$, cross-RSU quorum $q \in \{1, 2\}$.
- **Retention-Mode Switch:** Switch from active gain $s(i,c)$ to retention test when $\text{Recall}_c(\theta^t; D_c) \ge 1 - \gamma_c$.

---

## 5. Evaluation Metrics & Statistical Testing

1. **Classification & Safety Metrics:** Overall Accuracy, Per-Class Precision & Recall, **Macro-F1**, **Worst-Class Recall** ($\min_{c \in \{1..C\}} \text{Recall}_c$), Attack Success Rate ($\text{ASR} = 1 - \min_{c \in S}\text{Recall}_c$).
2. **Trust & System Metrics:** Honest False-Positive Rejection Rate ($\text{FPR}_{\text{trust}}$), **Trust Estimation Error** ($\frac{1}{C}\sum_c \|\alpha_c - \alpha_c^*\|_1$), **Recovery Rounds** after $D_{\text{ref}}$ refresh, Communication Overhead (bytes/round), Computational Overhead (server validation ms/round).
3. **Statistical Testing Methodology:**
   - Run every configuration across **$5$ independent random seeds** (controlling data split, non-IID assignment, and attack initialization).
   - Report **mean $\pm$ standard deviation** and **95% confidence intervals**.
   - Use **two-sided paired Wilcoxon signed-rank tests** (or paired $t$-tests after Shapiro-Wilk normality check) with **Holm-Bonferroni correction** for multiple baseline comparisons ($\alpha_{\text{sig}} = 0.05$).

