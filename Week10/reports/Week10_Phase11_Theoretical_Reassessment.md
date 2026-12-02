# Week 10 — Phase 11: Theoretical Reassessment

## 1. Theoretical Analysis of Week 10 Mechanisms

### Proposition W10-1 (Separation of Insufficient Evidence from Negative Evidence)
- **Definitions:** Let $\tau_{\text{hard}} > \tau_{\text{soft}} > 0$ be strong and weak negative thresholds, and $w_{\text{insuff}}, w_{\text{weak\_pos}} > 0$ be bounded non-zero weights.
- **Statement:** Under `adaptive_3state`, any active client $i$ with $\min(z_{\text{pos}}, z_{\text{neg}}) \ge -\tau_{\text{soft}}$ receives strictly positive unnormalized weight $w_{i,c} \ge w_{\text{insuff}} > 0$, even when $n_c < n_{\min}$ or when another client $j$ achieves a higher Empirical Bernstein margin.
- **Limitations:** Guarantees non-zero honest participation under mild non-IID shifts, but cannot bound Byzantine influence if an attacker crafts updates with $\min(z_{\text{pos}}, z_{\text{neg}}) \in [-\tau_{\text{hard}}, -\tau_{\text{soft}})$ (receiving $w_{\text{weak\_neg}} = 0.02$).

### Proposition W10-2 (Sender-Capped Effective Support Bound)
- **Statement:** Given sender-window cap $m_{\text{cap}}$, client $i$'s influence factor $\sqrt{\max(1, N_{\text{eff}}(i, c))}$ is bounded by $\sqrt{m_{\text{cap}} \cdot |S_{i,c}|}$, preventing a single sender with $M \gg m_{\text{cap}}$ correlated BSM frames from dominating class-$c$ aggregation.
- **Limitations:** Assumes sender IDs are not Sybil-spoofed across distinct identities within a single RSU's local partition.

## 2. Reassessment of Hypotheses H1–H5
- **H1 (Class-conditioned > global trust):** **Supported** (`S2` `0.0000` vs `0.2992` `fltrust_gru`; `S3` `0.0000` vs `0.3905`; `S6` `0.0000` vs `0.6246`).
- **H2 (Confidence-calibrated gating controls target-head weight):** **Supported on `S2`/`S3`/`S6` (`0.0000`), Partially supported on `S7` (`0.1000` across 10 seeds)**.
- **H3 (Preserves honest learning):** **Supported** (`hon_acc = 0.6684–0.7246`, `hon_tgt_w = 0.60–0.80` vs Week 9's `0.02–0.04` / `0.00`).
- **H4 (Improves worst-class recall):** **Supported** (`0.0597` on `S2`, `0.0245` on `S7`, `0.0512` on `NONE` vs `0.0000` in Week 9).
- **H5 (Statistically significant utility advantage):** **Partially supported** (`+0.3882, p_holm=0.0059` vs `fedavg_gru` on `S7`; `-0.0345, p_holm=0.0293` on `S2` due to minority-recall trade-off).
