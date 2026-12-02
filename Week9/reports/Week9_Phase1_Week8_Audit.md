# Week 9 — Phase 1: Forensic Audit of Week 8

## 1. Scope & Verified Artifacts
Independently audited Week 8 deliverables in `E:\final\Week8\` (`README.md`, `Week8_Progress_Report.md`, `Week8_Phase2`–`Phase8`, `Week8_Hypothesis_Reassessment.md`, `Week8_Reproducibility_Audit.md`, and source modules `veremi_pipeline.py`, `trust_framework.py`, `phase5_model_recovery.py`, `run_week8_pareto_and_stats.py`) without modifying Weeks 4–8.

## 2. Verified Week 8 Findings
1. **Dataset & Preprocessing (`veremi_pipeline.py`, `phase5_model_recovery.py`):**
   - `real_veremi_15k.csv.gz` uses sender-disjoint `Train` / `D_ref` / `Test` splits enforced by `assert_no_leakage()`.
   - Kinematic outliers (`dt` max `26,601.03`, `e_pv` max `45,703.65`, `e_va` max `82,465.45`) compressed z-score inputs in Week 7; `log1p + clip` (`e_pv<=500, e_va<=200, dt<=20`) plus `hidden_dim=128` recovered centralized accuracy to `0.4317` (`B_logclip_pw, h128_pw=3.0`).
2. **Temporal `W=5` Windows (`phase5_model_recovery.py` L34–45):**
   - Windows are constructed per-sender after sorting by `["sender", "sendTime"]`, checking `senders[i] == senders[i - w_seq + 1]`, and assigning `ys.append(labels[i])` (the label of the final BSM at time `t` using `[t-4, ..., t]`). No cross-split or future-data leakage occurs.
   - Centrally, `W=5` `TemporalMLP_128` achieved `acc=0.3857`, `macro_f1=0.3233`, `worst_class_recall=0.0323`, and `19/19` nonzero attack classes; `Temporal1DCNN_64` achieved `acc=0.4070`, `macro_f1=0.2958`, `worst_class_recall=0.0316`, `19/19`.
3. **Week 8 Pareto & Statistical Validation (`week8_pareto_summary.csv`, `week8_stats.csv`):**
   - OvR FL accuracy recovered from Week 7's `0.0503–0.0526` to `0.1109–0.1397` (`0.2469` under `S6_COMBINED`), with `soft_dual_0.05` lifting honest acceptance to `0.3733–0.6000` (`NONE`/`S2`/`S3`/`S7`).
   - However, `soft_dual_0.05` leaked target-head malicious weight on `S2_BLINDING` (`0.4994`) and `S3_TF_REPUTATION` (`0.5970`), while trailing `fedavg` (`0.2615–0.3058`) and `fltrust_corr` (`0.2219–0.3267`) on accuracy (`diff_acc = -0.0822` to `-0.2029`; `p_holm >= 0.25` at `n=5` seeds) with `worst_class_recall = 0.0000`.

## 3. Methodological Inconsistencies & Gaps Identified for Week 9
1. **Centralized vs. FL Temporal Mismatch:** Week 8 tested `W=5` temporal windows **only centrally** (`phase5_model_recovery.py`), while all FL experiments (`run_week8_pareto_and_stats.py`) used **single-frame (`W=1`)** `OvRV2XModel`. Week 9 must evaluate `W=5` directly inside Federated Learning.
2. **Hard Freeze on Insufficient Evidence (`trust_framework.py` L239–240):** When `status != "VALID"` or `raw_u.sum() == 0.0`, Week 8 sets `alpha[:, c-1] = 0.0` (freezing head `c`), conflating *negative evidence* with *insufficient evidence* for rare classes.
3. **Negative Evidence Scope (`trust_framework.py` L189):** `x_neg = d_ref[0][0]` only samples Normal (`class 0`) as negatives for OvR head `c`, ignoring competing attack classes `1..19 \ {c}`.
4. **OvR Calibration Overhead:** 20 independent `BCEWithLogitsLoss` heads with `pos_weight` over-predict rare attacks relative to softmax cross-entropy, depressing overall accuracy by ~2x. Separating the **20-class Softmax classification head** from the **19 class-conditioned OvR trust heads** directly addresses this bottleneck.

