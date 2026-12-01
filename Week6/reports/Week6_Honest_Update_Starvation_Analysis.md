# Week 6 — Honest Head Starvation Investigation

**Diagnostic Source:** `E:\final\Week6\src\experiments\audit_week5.py` on `NONE_class_conditioned_s42..s44`.

---

## 1. Observed Failure Trajectory
- **Seed 42:** Froze at Round 1 (`acc = 0.2663, worst_rec = 0.0000`) and triggered `rollback = True` on **every** round `R2–R8`.
- **Seed 44:** Learned through Round 3 (`acc = 0.6790`), degraded at Round 4 (`0.2873`), and froze via `rollback = True` for `R5–R8`.
- **Seed 43:** Avoided rollback and reached `acc = 0.8023, f1 = 0.7454, worst_rec = 0.4168`.

## 2. Root Causes Identified from Per-Client Diagnostics (Round 1, Seed 42)
1. **Discrete Recall Cliff vs. Hoeffding Penalty $\eta_c$ (Cause B + E):**  
   On Class 2 (`n_c = 200, eta_c = 0.245, r_curr = 0.580`), honest clients 0 and 3 achieved **positive** recall gains (`+0.115` and `+0.180`), yet `0.180 - 0.245 = -0.065 <= 0`, zeroing `alpha` for **all 10 honest clients** (`alpha_sum = 0.00`).
2. **Non-IID Backbone Drift During Head Evaluation (Cause G):**  
   On Class 1 (`r_curr = 1.000`) and Class 3 (`r_curr = 0.906`), `evaluate_and_estimate_trust` evaluated `cand_i = theta^t + (d_phi_i, d_heads_i)`. Because `d_phi_i` was trained on non-IID local data ($\alpha_{\text{Dir}} = 0.5$), `d_phi_i` shifted the shared representation, causing `raw_s` to drop to `-0.98` and `-0.886` for all 10 honest clients. Meanwhile, `uniform_clipped` still updated $\phi$ while heads `{1, 2, 3}` were frozen, triggering permanent anchored rollback.

