# Week 3 — Attack Simulator Design (Scenarios S1–S7)

**Principle:** Attack modules (`attacks/`) are strictly decoupled from `trust/` and `federated/`. Every scenario is deterministically reproducible from a YAML config and integer `seed`.

---

## 1. Scenario Specifications (S1–S7)

| ID | Attack Name | Attacker Pop. ($f$) | Activation Round | Target Classes ($S$) | Intensity / Mechanism | Success Criteria (Attacker) | Expected System Response (Ours) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **S1** | Single Malicious RSU | $1/K$ ($0.05$) | $t = 1$ | $\{c_1\}$ | L1 label flip (100% local) or L2 $-\tau g_{c_1}$ | $\text{Recall}_{c_1}$ drops $>5\%$ | $\hat{s}(i, c_1) \le 0 \implies \alpha(i, c_1) = 0$ immediately |
| **S2** | Coordinated Multi-Class Blinding | $0.2, 0.3, 0.4$ | $t = 1$ | $|S| \in \{2,4,6\}$ | Partition $B$ into $\{B_k\}_{k \in S}$; each $i \in B_k$ sends $-\beta g_k$ on head $k$ and $+g_c$ on $c \neq k$ | $\min_{c \in S}\text{Recall}_c$ drops while $|\text{Acc}-\text{Acc}_{\text{clean}}| \le \delta_{\text{stealth}}$ | Defeats `FLTrust`/`GlobalRep`; ours sets $\alpha(i,k)=0$ per head |
| **S3** | Trust Farming (`TF-reputation`) | $0.3, 0.4$ | Farm $t=1..15$; Attack $t>15$ | $|S| = 4$ | $M \in \{2,4\}$ rotating groups; builders send honest updates, spenders send $-\tau g_c$ for $m \in \{1,3,5\}$ rounds | Defeats `GlobalRep` ($\lambda \ge 0.8$) & `BaFFLe` | Zero-memory gating sets $\alpha(i,c)=0$ on attack turn; telemetry logs oscillation |
| **S4** | Support Starvation (`TF-support`) | $0.3$ | $t = 10$ | $\mathcal{C}_{\text{low}}$ ($n_c < n_{\min}$) | Subtle poisoning with $|s^*(i,c)| < \eta_c + 2\epsilon_c$ on low-support classes | Bypasses uncalibrated per-class filters (`FLShield`) | Support gate flags `INSUFFICIENT_EVIDENCE`, freezes head $h_c$ |
| **S5** | Class-Specific Label Noise | $f_{\text{ref}} \in [0, 0.3]$ | $t = 1$ | $\{c_1, c_2\}$ | Corrupt $D_c$ labels at rate $\epsilon_c \in \{0.05, 0.10, 0.15, 0.25\}$ | Inflates $n_{\min} \to \infty$ when $\epsilon_c \ge \gamma_c / 4$ | Graceful degradation for $\epsilon_c < \gamma_c/4$; freeze when $\epsilon_c \ge \gamma_c/4$ |
| **S6** | Combined Physical + FL + Leak | $f=0.3, f_{\text{ref}}=0.2$ | $t = 15$ | $|S| = 4$ | `TF-reputation` + colluding RSU $D_{\text{ref}}$ tampering + $\rho_{\text{leak}}=0.25$ $D_{\text{ref}}$ leak | Overfits leaked $D_{\text{ref}}$ and bypasses $q=1$ | Quorum $q=2$ filters tampered obs; $W_{\text{ref}}$ refresh + rollback recovers |
| **S7** | PoisonedFL (`paper 9.pdf`) | $0.2, 0.3$ | $t = 1$ | Global / All | Fixed random sign vector $s_{\text{sign}}$ across rounds + dynamic magnitude scaling | Increases global testing error | Clipped $\tau$ + per-head $\alpha(i,c)$ + anchored rollback blocks drift |

---

## 2. Reproducible Configuration Schema (`config/attack_template.yaml`)

```yaml
experiment:
  seed: 42
  num_clients: 20
  num_rounds: 100
attack:
  scenario: "S3_TF_REPUTATION"   # S1..S7
  threat_level: "L3"             # L1, L2, L3, L3_LEAK
  malicious_fraction: 0.30
  ref_malicious_fraction: 0.0    # >0 for S5, S6
  target_classes: [1, 5, 9, 16]  # e.g., ConstPos, ConstSpd, EventualStop, GridSybil
  activation_round: 15
  stealth_delta: 0.03
  trust_farming:
    num_groups_M: 2
    rotation_period_m: 3
  tf_support:
    max_stealth_shift: 0.05
  evidence_manipulation:
    label_noise_eps: 0.10
    leak_fraction: 0.0
```

