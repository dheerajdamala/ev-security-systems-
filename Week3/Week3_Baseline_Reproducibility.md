# Week 3 — Baseline Reproducibility Specification

**Rule:** Maintain identical model architectures $(\phi, \{h_c\})$, client splits, communication rounds $T$, and clipping $\tau$ across all comparable baselines. Explicitly document any deviations from original papers.

---

## 1. FedAvg
- **Original Paper:** McMahan et al. (AISTATS 2017).
- **Algorithm:** $\Delta_{\text{agg}}^t = \sum_{i=1}^K \frac{|\mathcal{D}_i|}{\sum_j |\mathcal{D}_j|} \Delta_i^t$ (or uniform $1/K$ under equal-weight FL).
- **Required Data & Hyperparameters:** Local RSU datasets $\{\mathcal{D}_i\}$, $E=3$, batch size $64$, LR $10^{-3}$.
- **Assumptions & Known Deviations:** Assumes all clients are honest. None.

## 2. FLTrust
- **Original Paper:** Cao et al. (NDSS 2021, `paper 2.pdf`).
- **Algorithm:** Server maintains root dataset $D_0$ ($|D_0| \approx 100$–$500$), computes server update $g_0^t$, scores each client via $TS_i = \text{ReLU}(\cos(\Delta_i^t, g_0^t))$, normalizes magnitudes $\bar{\Delta}_i^t = \frac{\|g_0^t\|}{\|\Delta_i^t\|}\Delta_i^t$, and aggregates $\sum_i \frac{TS_i}{\sum_j TS_j} \bar{\Delta}_i^t$.
- **Required Data & Hyperparameters:** Clean/noisy server root set $D_0$ drawn from the $D_{\text{ref}}$ pool (same total budget as our $D_{\text{ref}}$ for fair comparison).
- **Assumptions & Known Deviations:** Original paper assumes $D_0$ is clean; we test both clean $D_0$ and RSU-noisy $D_0$ ($\epsilon_c > 0$). Uses full-model concatenation $(\phi, \{h_c\})$ for cosine similarity.

## 3. FLShield
- **Original Paper:** Kabir et al. (IEEE S&P 2024).
- **Algorithm:** Computes **Loss Impact Per Class (LIPC)** by evaluating candidate representative models on validation data across classes, taking minimum/trimmed LIPC scores to filter poisoned updates globally.
- **Required Data & Hyperparameters:** Per-class validation samples; clustering/filtering threshold per original paper.
- **Assumptions & Known Deviations:** Original FLShield uses *client-side* validators and representative-model clustering for FedAvg/Krum. In our RSU setting, we implement both (a) **client-RSU validators** (vulnerable to colluding RSUs) and (b) **server-side LIPC on $D_{\text{ref}}$** to isolate the effect of global client filtering vs. our per-head $\alpha(i,c)$. **Cannot claim exact 1:1 reproduction** of FLShield's non-RSU cross-device sampling; deviation is explicitly documented.

## 4. BaFFLe
- **Original Paper:** Andreina et al. (IEEE ICDCS 2021).
- **Algorithm:** At each round, a subset of validating clients evaluates the candidate global model's per-class misclassification rate relative to recent rounds and votes accept/reject.
- **Required Data & Hyperparameters:** Validation window size, anomaly threshold on per-class error delta, quorum vote fraction.
- **Assumptions & Known Deviations:** Original BaFFLe is designed for backdoor detection via binary accept/reject of the global round. Under colluding RSUs ($f \ge 0.3$), malicious validators can manipulate votes; we evaluate both honest-majority and Byzantine-validator variants.

## 5. Global Reputation FL
- **Original Paper:** Representative of EMA/Bayesian reputation schemes (e.g., `paper 5.pdf` Saminathan et al. 2026; `paper 4.pdf` VANET trust).
- **Algorithm:** Maintains $R_i^t = \lambda R_i^{t-1} + (1-\lambda) u_i^t$ where $u_i^t$ is the global validation score on $D_{\text{ref}}^t$, and weights clients by $w_i^t = \frac{R_i^t}{\sum_j R_j^t}$ **without** an instantaneous per-round veto.
- **Required Data & Hyperparameters:** Memory factor $\lambda \in \{0.5, 0.8, 0.9\}$, initial $R_i^0 = 0.5$.
- **Assumptions & Known Deviations:** Abstracted baseline specifically designed to test the Negative Result (H2) under identical $D_{\text{ref}}$ conditions.

## 6. LFighter (Output-Layer Gradient Clustering)
- **Original Paper:** Ma, Zhao & Tian (Scientific Reports 2025, `paper1.pdf`).
- **Algorithm:** Extracts weight gradients (excluding biases) from the output-layer neurons corresponding to each class, applies clustering with average pairwise cosine similarity to separate benign and malicious client groups, and filters out the malicious cluster.
- **Required Data & Hyperparameters:** No $D_{\text{ref}}$ required; clustering threshold / density metric per `paper1.pdf`.
- **Assumptions & Known Deviations:** Original paper uses a single multi-class linear output layer (`Softmax`); we adapt it to extract gradients from our concatenated one-vs-rest heads $\{h_c\}_{c=1}^C$ (explicitly noted deviation).

## 7. Proposed Class-Conditioned RSU Trust Framework
- **Specification:** Full Modules A–E (`Week3_Algorithm_Specification.md`) with factor-32 $n_{\min}$, retention-mode switch, zero-memory per-round $\alpha(i,c)$, norm-clipped $\phi$, anchored $\theta^{\text{best}}$ rollback, and sliding-window $D_{\text{ref}}$ refresh.

