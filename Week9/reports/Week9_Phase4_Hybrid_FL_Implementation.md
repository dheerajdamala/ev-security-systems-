# Week 9 — Phase 4: Hybrid Federated Learning Implementation

## 1. Hybrid Architecture ([hybrid_temporal_model.py](file:///E:/final/Week9/src/models/hybrid_temporal_model.py))
- **Temporal Backbone $f_\theta(X_i) \to z_i \in \mathbb{R}^{128}$:** Supports `mlp` (flattened `W=5` x `12`), `cnn` (1D Conv `kernel_size=3` + `AdaptiveAvgPool1d`), and `gru` (`nn.GRU` final hidden state).
- **20-Class Softmax Head:** $p_i = \operatorname{softmax}(W_s z_i + b_s)$ trained with multiclass cross-entropy $L_{\text{softmax}}$ (with optional $\sqrt{N/N_c}$-clipped class weights).
- **19 Class-Conditioned OvR Trust Heads:** $h_c(z_i) = \sigma(W_c z_i + b_c)$ for $c \in \{1,\dots,19\}$, trained with $L_{\text{OvR}} = \frac{1}{19} \sum_{c=1}^{19} \operatorname{BCEWithLogits}(h_c(z_i), \mathbb{I}[y_i = c])$ (`pos_weight` capped at `5.0`).
- **Combined Local Objective:**
  $$L_i = L_{\text{softmax}} + \lambda L_{\text{OvR}}$$
  with optional gradient detachment (`detach_ovr_backbone=True`) to isolate whether joint optimization perturbs the shared representation $z_i$.

## 2. Federated Aggregation Modes ([hybrid_fl.py](file:///E:/final/Week9/src/federated/hybrid_fl.py))
1. `fedavg_full`: Standard FedAvg over backbone, softmax head, and OvR heads.
2. `fedavg_sm_only`: Standard FedAvg over backbone + softmax head ($\lambda = 0$).
3. `fltrust_temporal`: FLTrust root-guided cosine-ReLU + norm-normalized aggregation over `D_ref`.
4. `hybrid_ungated`: Split aggregation (`coord_median` on backbone/softmax, uniform active on OvR heads).
5. `hybrid_hard_w7` / `hybrid_soft_w8` / `hybrid_tri_state`: Split aggregation (`coord_median` or `fltrust` on backbone/softmax) with class-conditioned trust matrix $\alpha_{i,c}$ applied to OvR heads $c \in \{1,\dots,19\}$ and (when `gate_softmax_rows=True`) to the corresponding rows of `softmax_head`.

## 3. Backbone Drift & Security Instrumentation
Every round logs to `outputs/logs/<run_id>/metrics.jsonl`:
- **Backbone drift:** `mean_client_bb_norm`, `global_bb_norm`, `cancellation_ratio` ($\frac{\text{mean}\|\Delta_i^\phi\|}{\|\Delta_{\text{agg}}^\phi\|}$), `mean_client_cosine`.
- **Security:** `tgt_mal_w_ovr`, `tgt_mal_w_sm`, `mean_mal_w_ovr`, `honest_acceptance_rate`, `malicious_acceptance_rate`, `far`, `frr`, and `tri_positive` / `tri_negative` / `tri_insufficient`.
- **Checkpointing:** Atomic `.tmp` $\to$ `.pt` writes to `outputs/checkpoints/<run_id>.pt`.

