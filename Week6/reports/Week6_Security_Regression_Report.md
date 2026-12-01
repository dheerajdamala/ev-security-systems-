# Week 6 — Security Regression Report

**Source Data:** `E:\final\Week6\outputs\metrics\confirmatory_5seed_summary.csv` (`S2_BLINDING`, `S3_TF_REPUTATION`, `S6_COMBINED`, `5 seeds`).

---

## 1. Security Regression Findings (Honest Assessment)

| Scenario | Method | Clean/Honest Acc Weight | Malicious Acc Weight (Mean) | Target-Head Malicious Weight | Worst-Class Recall | Security Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **S2_BLINDING** | `original` | `0.0788` | `0.0412` | `0.0000` | `0.0059` | Blocks attackers, starves honest RSUs |
| **S2_BLINDING** | `candidate_a_ovr` | `0.5040` | **`0.2960`** | **`0.6097`** | **`0.2463`** | **REGRESSION:** Restores worst-class recall, but leaks `0.6097` weight on target heads! |
| **S2_BLINDING** | `global_rep` | `0.5968` | `0.4032` | `0.4032` | `0.2293` | Admits `~40%` malicious weight |
| **S3_TF_REPUTATION** | `original` | `0.1757` | `0.0326` | `0.0000` | `0.0896` | Blocks spenders, starves honest RSUs |
| **S3_TF_REPUTATION** | `candidate_a_ovr` | `0.4728` | **`0.1189`** | **`0.3221`** | `0.1957` | **PARTIAL REGRESSION:** Lower than `global_rep` (`0.1976`), but non-zero target-head leakage (`0.3221`). |
| **S3_TF_REPUTATION** | `lfighter` | `0.7500` | `0.0000` | `0.0000` | `0.1982` | `0.000` leakage on S3 |
| **S6_COMBINED** | `candidate_a_ovr` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | **SAFE FREEZE:** $\epsilon_c = 0.31 \ge \gamma_c/4$ triggers `INSUFFICIENT_EVIDENCE` freeze (`0.000` malicious leakage, `0.000` learning). |

## 2. Why Target-Head Leakage Occurred in `candidate_a_ovr`
In `candidate_a` (`pilot`), one-sided `D_c` evaluation suffered `tgt_mal_w = 1.0000` because inverting non-IID honest updates pushed `h_c` to always predict class $c$. Adding `D_0` negatives in `candidate_a_ovr` reduced `tgt_mal_w` from `1.0000` to `0.6097` (`S2`) and `0.3221` (`S3`), **but did not eliminate it**, because:
1. `candidate_a_ovr` removed the $-\eta_c$ confidence penalty from $\hat{s}(i,c)$ (using $\max(0, s_{\text{loss}})$), allowing borderline noisy/inverted updates with small positive loss reduction on $D_c \cup D_0$ to pass.
2. **Conclusion:** Per Phase 7 integrity rules, `candidate_a_ovr` **cannot** be declared a complete security fix until `s_loss - tau_conf * eta_c` (calibrated Hoeffding margin on continuous OvR loss) is tuned/verified to drive `tgt_mal_w -> 0` while preserving `hon_acc >= 0.80`.

