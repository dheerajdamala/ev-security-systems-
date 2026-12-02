# Week 11 — Phase 6: Trust Calibration & Failure Analysis

## 1. Calibration Definition & Results
`trust_ece` is defined as $\frac{1}{|P|}\sum_{i \in P} |\operatorname{clip}(\bar{\alpha}_i \cdot |P|, 0, 1) - \mathbb{I}[i \text{ honest}]|$, where $\bar{\alpha}_i$ is client $i$'s mean trust weight across the 19 attack heads.
From [phase4_stress_raw.csv](file:///E:/final/Week11/outputs/metrics/phase4_stress_raw.csv):
- `ctrl_honest_0.0` (0% attackers): `trust_ece = 0.1585`, `hon_acc = 0.7158`.
- `S2_mal0.2` (20%): `trust_ece = 0.3320`.
- `S2_mal0.4` (40%): `trust_ece = 0.3685`.
- `S2_mal0.6` (60%): `trust_ece = 0.5195`.
- `ctrl_attack_1.0` (100%): `trust_ece = 0.8715` (because non-target heads `2..19` of malicious clients behave honestly and still receive positive normalized trust!).

## 2. Identified Failure Conditions
1. **Role-splitting (`S2_role_split_5`):** Single-attacker-per-class poisoning can slip through `w_weak_neg` / EMA averaging when honest updates on that class also have low validation margin (`tgt_mal_sm = 1.0000`).
2. **High-client Dirichlet fragmentation (`K=8, dir=0.5`):** Too few senders per client destabilizes both `FLTrust` and per-class trust (`acc=0.18–0.36`, `tgt_mal=0.3625` at `part=1.0`).
3. **Intermittent / noisy `D_ref` (`S2_intermittent`, `S6_combined_0.2`):** Preserves `tgt_mal_sm = 0.0000`, but suppresses `hon_tgt_w` to `0.0000` (head freeze on target class).
