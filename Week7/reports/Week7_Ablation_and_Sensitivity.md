# Week 7 — Phase 7: Ablation and Sensitivity Analysis

**Source:** `E:\final\Week7\outputs\metrics\real_veremi_ablation.csv` (3 seeds `42..44` per setting on `real_veremi_15k.csv.gz`).

| Ablation | Scenario | Overall Acc | Macro-F1 | Honest Accept | Malicious Accept | Target-Head Mal. Weight |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `tau_conf_0.0` | `S2_BLINDING` | **`0.0687`** | **`0.0356`** | `0.1228` | `0.0526` | `0.0000` |
| `tau_conf_0.1` | `S2_BLINDING` | `0.0528` | `0.0265` | `0.1439` | `0.0666` | `0.0000` |
| `tau_conf_0.5` | `S2_BLINDING` | `0.0512` | `0.0263` | `0.0000` | `0.0000` | `0.0000` |
| `quorum_q1` | `S6_COMBINED` | `0.0538` | `0.0269` | `0.0000` | `0.0000` | `0.0000` |
| `quorum_q2` | `S6_COMBINED` | `0.0538` | `0.0269` | `0.0000` | `0.0000` | `0.0000` |
| `refresh_W2` | `S3_TF_REPUTATION` | `0.0501` | `0.0257` | `0.0911` | `0.0668` | `0.0000` |
| `refresh_W999` | `S3_TF_REPUTATION` | `0.0621` | `0.0281` | `0.1195` | `0.0384` | `0.0000` |

**Key Takeaways:**
1. **`tau_conf` sensitivity:** `tau_conf = 0.5` completely freezes honest updates (`hon = 0.0000`); `tau_conf = 0.0–0.1` preserves `tgt_mal = 0.0000` while admitting `12–14%` honest weight.
2. **`quorum_q1` vs `quorum_q2`:** Identical on `S6_COMBINED` because `eps_c = 0.31 >= gamma_c / 4` triggers the support-aware safety freeze before quorum differences manifest.
