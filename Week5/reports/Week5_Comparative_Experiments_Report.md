# Week 5 — Controlled Comparative Experiments & Hypothesis Evaluation

**Date:** 30 November 2026  
**Raw Data:** `E:\final\Week5\outputs\logs\stage_c\stage_c_raw_results.csv`  
**Summary Table:** `E:\final\Week5\outputs\logs\stage_c\stage_c_summary.csv`  
**Configuration:** `K=10` RSUs, `C=5` misbehavior classes (+ class 0 normal), `T=8` rounds, `malicious_fraction=0.4`, `seeds=[42, 43, 44]` (105 total runs).

---

## 1. Stage C Results Summary (Mean ± Std over 3 Seeds)

| Scenario | Baseline | Overall Acc | Macro-F1 | Worst-Class Recall | ASR | Mal. Accept Rate | Trust Est. Error | Agg Time (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NONE** | `fedavg` | `0.860 ± 0.063` | `0.814 ± 0.085` | `0.209 ± 0.362` | `0.173` | `0.000` | `0.000` | `1.92` |
| **NONE** | `fltrust` | `0.462 ± 0.031` | `0.127 ± 0.021` | `0.000 ± 0.000` | `1.000` | `0.000` | `0.000` | `11.76` |
| **NONE** | `flshield` | `0.850 ± 0.055` | `0.805 ± 0.076` | `0.170 ± 0.272` | `0.146` | `0.000` | `0.600` | `33.57` |
| **NONE** | `baffle` | `0.859 ± 0.064` | `0.809 ± 0.087` | `0.182 ± 0.316` | `0.164` | `0.000` | `0.000` | `5.82` |
| **NONE** | `global_rep` | `0.864 ± 0.060` | `0.817 ± 0.080` | `0.183 ± 0.318` | `0.130` | `0.000` | `0.063` | `22.25` |
| **NONE** | `lfighter` | `0.882 ± 0.044` | `0.793 ± 0.118` | `0.217 ± 0.375` | `0.329` | `0.000` | `0.800` | `13.75` |
| **NONE** | `class_conditioned` | `0.452 ± 0.304` | `0.413 ± 0.289` | `0.139 ± 0.241` | `0.573` | `0.000` | `0.751` | `72.25` |
| **S2_BLINDING** | `flshield` | `0.847 ± 0.053` | `0.803 ± 0.068` | `0.188 ± 0.278` | `0.159` | `0.429` | `0.857` | `31.59` |
| **S2_BLINDING** | `global_rep` | `0.848 ± 0.046` | `0.795 ± 0.054` | `0.116 ± 0.200` | `0.169` | `0.397` | `0.795` | `18.23` |
| **S2_BLINDING** | `lfighter` | `0.841 ± 0.034` | `0.754 ± 0.045` | `0.022 ± 0.038` | `0.225` | `0.310` | `0.619` | `12.73` |
| **S2_BLINDING** | `class_conditioned` | `0.269 ± 0.083` | `0.279 ± 0.086` | `0.009 ± 0.013` | `0.679` | `0.046` | `0.959` | `63.26` |
| **S3_TF_REPUTATION** | `flshield` | `0.849 ± 0.047` | `0.810 ± 0.060` | `0.188 ± 0.169` | `0.169` | `0.190` | `0.762` | `52.66` |
| **S3_TF_REPUTATION** | `global_rep` | `0.848 ± 0.054` | `0.797 ± 0.067` | `0.147 ± 0.254` | `0.223` | `0.200` | `0.780` | `23.10` |
| **S3_TF_REPUTATION** | `lfighter` | `0.852 ± 0.022` | `0.800 ± 0.024` | `0.144 ± 0.151` | `0.290` | `0.000` | `0.500` | `14.93` |
| **S3_TF_REPUTATION** | `class_conditioned` | `0.282 ± 0.013` | `0.279 ± 0.036` | `0.000 ± 0.000` | `0.845` | `0.034` | `0.937` | `47.18` |
| **S6_COMBINED** | `flshield` | `0.864 ± 0.078` | `0.833 ± 0.097` | `0.348 ± 0.452` | `0.168` | `0.238` | `0.857` | `38.78` |
| **S6_COMBINED** | `lfighter` | `0.852 ± 0.022` | `0.800 ± 0.024` | `0.144 ± 0.151` | `0.290` | `0.000` | `0.500` | `20.34` |
| **S6_COMBINED** | `class_conditioned` | `0.692 ± 0.027` | `0.515 ± 0.010` | `0.000 ± 0.000` | `0.865` | `0.000` | `1.000` | `67.88` |
| **S7_POISONEDFL** | `lfighter` | `0.835 ± 0.020` | `0.768 ± 0.017` | `0.030 ± 0.046` | `0.258` | `0.000` | `0.000` | `15.21` |
| **S7_POISONEDFL** | `class_conditioned` | `0.495 ± 0.345` | `0.434 ± 0.349` | `0.074 ± 0.064` | `0.539` | `0.057` | `0.781` | `74.55` |

---

## 2. Diagnostic Analysis of Negative / Unexpected Results

1. **Why `class_conditioned` underperformed on accuracy & worst-class recall (`0.452` on `NONE`):**
   - With $n_c \approx 325$, the Hoeffding penalty $\eta_c = \sqrt{2\ln(20/0.05)/325} \approx 0.192$ is subtracted from the discrete per-round recall gain $s_{ic} \in [-1, 1]$. Most honest clients produce per-round recall gains $< 0.192$, causing $\hat{s}(i,c) \le 0$ (honest head starvation) and frequent anchored rollbacks.
   - **Positive Security Signal:** `class_conditioned` achieved the **lowest malicious acceptance rate** (`0.046` on `S2`, `0.034` on `S3`, `0.000` on `S6`) compared to `fedavg/flshield/baffle/global_rep` (`0.19–0.43`), confirming that per-head gating blocks malicious updates—but at the cost of also rejecting honest updates when $\eta_c$ is too conservative.
2. **Why `fltrust` collapsed (`worst_rec = 0.000`, `acc = 0.462`):**
   - `RSUPhysicalEvidenceManager.d_ref` stores only misbehavior classes `1..C` (omitting normal class `0`), so `FLTrust`'s server root gradient $g_0$ lacked class-`0` supervision.

---

## 3. Honest Evaluation of Hypotheses H1–H5

| Hypothesis | Week 5 Verdict | Evidence |
| :--- | :---: | :--- |
| **H1** (Global vs. class-conditioned under multi-class blinding) | **Inconclusive / Contradicted (as currently parameterized)** | `class_conditioned` blocked malicious weight (`0.046` vs `0.397` for `global_rep`), but hard subtraction of $\eta_c \approx 0.192$ starved honest heads, resulting in lower worst-class recall (`0.009` vs `0.116`). |
| **H2** (Trust farming defeats reputation without refresh) | **Partially Supported (Weight Leakage Confirmed)** | `global_rep` accepted `0.200` malicious weight on `S3_TF_REPUTATION` (`trust_err = 0.780`), whereas `class_conditioned` (`0.034`) and `lfighter` (`0.000`) suppressed spenders; however, `poison_scale=2.0` was not strong enough to collapse `global_rep`'s overall accuracy in 8 rounds. |
| **H3** (RSU physical evidence resistance) | **Inconclusive** | `S6_COMBINED` showed `class_conditioned` maintained `mal_acc = 0.000`, but honest head starvation prevented clean accuracy recovery. |
| **H4** (Evidence-quality gating under label noise) | **Inconclusive** | Requires replacing discrete recall subtraction $\eta_c$ with smoother soft-margin/loss-based scoring or larger $n_c$ so honest heads train on `NONE` first. |
| **H5** (Benefits under imbalanced V2X attacks) | **Inconclusive** | Needs real VeReMi-Extension long-tail data and calibrated $\hat{s}(i,c)$ (where `NONE` converges to $\ge 0.85$ accuracy). |

---

## 4. Week 6 Actionable Recommendations
1. **Fix `class_conditioned` Honest Starvation:** Evaluate **soft-margin / BCE-loss gain** $s_{\text{loss}}(i,c)$ or **no-harm retention threshold** ($s_{ic} \ge -\eta_c$ when $\alpha$ is normalized by softmax/ReLU) instead of subtracting $\eta_c \approx 0.192$ from discrete recall gain, and verify `NONE` reaches $\ge 0.85$ accuracy before re-testing H1–H5.
2. **Fix `FLTrust` Root Set:** Include class-`0` normal samples in `FLTrust`'s $D_0$ so `FLTrust` is a fair, non-handicapped baseline.
3. **Mount Real VeReMi-Extension CSVs** for final journal-grade evaluation.

