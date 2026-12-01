# Week 5 — Baseline Implementation & Reproducibility Validation

**Date:** 30 November 2026  
**Environment:** `E:\final\Week5\`  
**Stage A Functional Check:** All 7 methods executed cleanly for 2 rounds under identical model (`OvRV2XModel`), data splits, and client participation (`K=10, C=5`).

---

## 1. Baseline Validation Summary

| Method | Original Paper | Required Inputs | Key Assumptions | Known Deviations (Explicitly Disclosed) | Stage A Status |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **FedAvg** | McMahan et al. (AISTATS 2017) | Local client deltas | Honest majority / no Byzantine clients | Uniform $1/K$ averaging over equal-sized RSU splits. | **Verified** |
| **FLTrust** | Cao et al. (NDSS 2021, `paper 2.pdf`) | Clean root dataset $D_0$ | $D_0$ representative of task distribution | Uses $D_{\text{ref}}$ pool as root dataset $D_0$ (same sample budget). | **Verified** |
| **FLShield** | Kabir et al. (IEEE S&P 2024) | Per-class validation sets | Honest majority of validators | Uses server-side $D_{\text{ref}}$ for LIPC instead of client-side validators; filters bottom 30% globally. | **Verified** |
| **BaFFLe** | Andreina et al. (ICDCS 2021) | Per-class validation feedback | Honest validator majority | Uses server-side $D_{\text{ref}}$ for per-class error-rate delta check (`window=3, error_tol=0.15`). | **Verified** |
| **GlobalRep** | EMA Reputation (`paper 4.pdf`, `paper 5.pdf`) | Per-round global validation score | No instantaneous per-round veto | Implements $R_i^t = \lambda R_i^{t-1} + (1-\lambda)u_i^t$ ($\lambda = 0.8$) specifically to test the Negative Result. | **Verified** |
| **LFighter** | Ma et al. (Sci. Rep. 2025, `paper1.pdf`) | Output-layer weight gradients | Benign cluster larger or denser | Extracts concatenated one-vs-rest head weight deltas (excluding biases) instead of single Softmax layer. | **Verified** |
| **Class-Conditioned RSU Trust (Ours)** | Proposed | $D_{\text{ref}}^{\text{phys}}$ + one-vs-rest heads $\{h_c\}$ | $\epsilon_c < \gamma_c / 4$, clipped $\phi$, anchored $\theta^{\text{best}}$ | Uses `smoke_override` (`min_support_floor=20`) when $n_c < n_{\min,\text{strict}}$; logged per round. | **Verified** |

