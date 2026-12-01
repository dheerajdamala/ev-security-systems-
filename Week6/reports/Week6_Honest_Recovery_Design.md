# Week 6 — Honest-Update Recovery Design (Candidates A, B, C)

---

## Candidate A: Decoupled Head Evaluation + Bounded Soft-Loss Confidence Gating *(Selected)*
- **Mechanism:** (1) Isolate head-$c$ evaluation from local $\Delta_i^\phi$ drift (`(phi^t, h_c^t + Delta_{i,c})`); (2) Score updates via bounded normalized BCE loss reduction $s_{\text{loss}}(i,c) \in [-1, 1]$ with confidence-aware gating: reject strictly harmful updates ($s_{\text{loss}}(i,c) < -\eta_c$), and weight non-rejected updates by $\max(0, s_{\text{loss}}(i,c))$ (or $\max(0, s_{\text{loss}}(i,c) - \tau_{\text{conf}}\eta_c)$).
- **Compatibility & Security:** Zero-memory per-round gating (preserves Negative Result against `TF-reputation`), preserves Proposition 2's Hoeffding structure without lowering $\eta_c$ artificially on discrete recall.

## Candidate B: Temporal Evidence Accumulation *(Rejected as Primary)*
- **Mechanism:** Average $s(i,c)$ over a $W_{\text{temp}}$-round sliding window to shrink $\eta_c$ by $1/\sqrt{W_{\text{temp}}}$.
- **Security Flaw:** Introduces historical memory into trust weights, directly violating the Negative Result's zero-memory requirement and enabling `TF-reputation` spenders to inject poisoned updates for $W_{\text{temp}}-1$ rounds before detection.

## Candidate C: Support-Aware Retention Fallback
- **Mechanism:** When all active honest clients fail strict $\hat{s}(i,c) > 0$ on a valid head, fall back to coordinate-wise median of $\{\Delta_{i,c}\}$ instead of freezing at $0$.
- **Security Analysis:** Safe under $f < 1/2$ honest majority, but less targeted than Candidate A's loss-based separation under coordinated `S2_BLINDING` at $f = 0.4$. Selected as an optional fallback only when `INSUFFICIENT_EVIDENCE` occurs; **Candidate A** is selected as the primary mechanism.

