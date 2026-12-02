# Week 10 — Phase 6: Hybrid Aggregation Architecture

## 1. Integrated Pipeline ([week10_fl.py](file:///E:/final/Week10/src/federated/week10_fl.py))
The Week 10 architecture integrates:
1. **Temporal Backbone:** `GRU` (`W=5`, `hidden_dim=128`, `10` rounds) producing shared representation $z_i = f_\theta(X_i)$.
2. **Primary Classification Head:** 20-class softmax head $p_i = \operatorname{softmax}(W_s z_i + b_s)$ trained with class-balanced CE weights (Cui et al., $\beta=0.999$, bounded $[0.5, 3.0]$).
3. **Class-Conditioned Trust Heads:** 19 OvR binary heads $h_{i,c} = \sigma(W_c z_i + b_c)$.
4. **Non-IID Local Optimization:** `FedProx` ($\mu=0.01$) stabilizing recurrent and projection layers against non-IID client drift.

## 2. Three-Level Aggregation Decomposition
- **A. Backbone Aggregation:** `fltrust` root-guided cosine-ReLU + norm-normalized aggregation over `D_ref` (resisting `S7_POISONEDFL` `-4.0x` backbone scaling) vs. `fedavg` baseline.
- **B. Softmax-Head Aggregation:** Row-wise class-conditioned gating (`gate_softmax_rows=True`) applies $\alpha_{i,c}$ to rows $c \in \{1,\dots,19\}$ of `softmax_head`, aligning classification-head protection with OvR trust-head protection.
- **C. OvR Trust-Head Aggregation:** Five-regime / three-outcome `adaptive_3state` trust $\alpha_{i,c}$ modulated by sender-capped effective class support $\sqrt{\max(1, N_{\text{eff}}(i,c))}$ (`m_cap=10`).
